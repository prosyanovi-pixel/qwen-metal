#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <chrono>

static const char* SRC = R"MSL(
#include <metal_stdlib>
using namespace metal;

kernel void gemv4(device const half4* W   [[buffer(0)]],
                  device const half4* x4  [[buffer(1)]],
                  device float*       y   [[buffer(2)]],
                  constant uint&      N4  [[buffer(3)]],
                  uint row   [[threadgroup_position_in_grid]],
                  uint lid   [[thread_position_in_threadgroup]],
                  uint tgsz  [[threads_per_threadgroup]]) {
  float acc = 0.0f;
  for (uint c = lid; c < N4; c += tgsz) {
    half4 w  = W[row * N4 + c];
    half4 xv = x4[c];
    acc += float(w.x)*float(xv.x) + float(w.y)*float(xv.y)
         + float(w.z)*float(xv.z) + float(w.w)*float(xv.w);
  }
  threadgroup float s[256];
  s[lid] = acc;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint stride = tgsz/2; stride > 0; stride >>= 1) {
    if (lid < stride) s[lid] += s[lid+stride];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (lid == 0) y[row] = s[0];
}
)MSL";

int main() {
  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) { printf("NO_DEVICE\n"); return 2; }
    printf("DEVICE %s\n", [[dev name] UTF8String]);

    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:SRC] options:nil error:&err];
    if (!lib) { printf("COMPILE_FAIL %s\n", [[err localizedDescription] UTF8String]); return 3; }
    id<MTLFunction> fn = [lib newFunctionWithName:@"gemv4"];
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) { printf("PSO_FAIL %s\n", [[err localizedDescription] UTF8String]); return 4; }
    id<MTLCommandQueue> q = [dev newCommandQueue];

    const int N = 4096, N4 = N/4;
    const size_t wbytes = (size_t)N * N * 2;

    _Float16* W = (_Float16*)malloc(wbytes);
    _Float16* X = (_Float16*)malloc((size_t)N * 2);
    for (int i = 0; i < N*N; i++) W[i] = (_Float16)(((i % 13) - 6) * 0.01f);
    for (int i = 0; i < N; i++)   X[i] = (_Float16)(((i % 7)  - 3) * 0.02f);

    id<MTLBuffer> bW = [dev newBufferWithBytes:W length:wbytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> bX = [dev newBufferWithBytes:X length:(size_t)N*2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bY = [dev newBufferWithLength:(size_t)N*sizeof(float) options:MTLResourceStorageModeShared];
    uint32_t n4 = N4;
    id<MTLBuffer> bN = [dev newBufferWithBytes:&n4 length:sizeof(n4) options:MTLResourceStorageModeShared];

    auto run = [&]() {
      id<MTLCommandBuffer> cb = [q commandBuffer];
      id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
      [e setComputePipelineState:pso];
      [e setBuffer:bW offset:0 atIndex:0];
      [e setBuffer:bX offset:0 atIndex:1];
      [e setBuffer:bY offset:0 atIndex:2];
      [e setBuffer:bN offset:0 atIndex:3];
      [e dispatchThreadgroups:MTLSizeMake(N,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
      [e endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
    };
    for (int i = 0; i < 3; i++) run();

    float* Y = (float*)[bY contents];
    double maxerr = 0.0;
    for (int r = 0; r < N; r += 311) {
      double acc = 0.0;
      for (int c = 0; c < N; c++) acc += (double)W[(size_t)r*N+c] * (double)X[c];
      double e = fabs(acc - (double)Y[r]);
      if (e > maxerr) maxerr = e;
    }
    printf("CORRECT max_abs_err=%.5f\n", maxerr);

    const int iters = 20;
    auto t0 = std::chrono::high_resolution_clock::now();
    for (int i = 0; i < iters; i++) run();
    auto t1 = std::chrono::high_resolution_clock::now();
    double dt = std::chrono::duration<double>(t1 - t0).count() / iters;
    double gb = (double)wbytes / 1e9;
    printf("GEMV N=%d: %.3f ms  %.1f GB/s  (weights %.2f GB)\n", N, dt*1000, gb/dt, gb);

    double bps = gb/dt; // GB/s
    printf("EST 1.5B fp16 (3.0GB weights) -> %.1f tok/s (weights only ceiling)\n", bps/3.0 > 0 ? 3.0/(3.0/bps) : 0.0);
    printf("EST 0.5B fp16 (1.0GB weights) -> %.1f tok/s\n", bps/1.0);

    free(W); free(X);
    return 0;
  }
}
