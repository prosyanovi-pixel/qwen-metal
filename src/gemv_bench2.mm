#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <chrono>

static id<MTLCommandQueue> gQueue;

static id<MTLBuffer> uploadPrivate(id<MTLDevice> dev, const void* data, size_t bytes) {
  id<MTLBuffer> s = [dev newBufferWithBytes:data length:bytes options:MTLResourceStorageModeShared];
  id<MTLBuffer> p = [dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
  id<MTLCommandBuffer> cb = [gQueue commandBuffer];
  id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
  [b copyFromBuffer:s sourceOffset:0 toBuffer:p destinationOffset:0 size:bytes];
  [b endEncoding];
  [cb commit];
  [cb waitUntilCompleted];
  return p;
}

static const char* SRC = R"MSL(
#include <metal_stdlib>
using namespace metal;

kernel void gemv_simd(device const half4* W   [[buffer(0)]],
                      device const half4* x4  [[buffer(1)]],
                      device float*       y   [[buffer(2)]],
                      constant uint&      N4  [[buffer(3)]],
                      constant uint&      RP  [[buffer(4)]],
                      uint tg  [[threadgroup_position_in_grid]],
                      uint lid [[thread_position_in_threadgroup]]) {
  uint lane = lid & 31u;
  uint row  = tg * RP + (lid >> 5);
  float acc = 0.0f;
  for (uint c = lane; c < N4; c += 32u) {
    half4 w  = W[row * N4 + c];
    half4 xv = x4[c];
    acc += float(w.x)*float(xv.x) + float(w.y)*float(xv.y)
         + float(w.z)*float(xv.z) + float(w.w)*float(xv.w);
  }
  acc = simd_sum(acc);
  if (lane == 0u) y[row] = acc;
}
)MSL";

int main() {
  @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    gQueue = [dev newCommandQueue];
    printf("DEVICE %s\n", [[dev name] UTF8String]);
    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:SRC] options:nil error:&err];
    if (!lib) { printf("COMPILE_FAIL %s\n", [[err localizedDescription] UTF8String]); return 3; }
    id<MTLFunction> fn = [lib newFunctionWithName:@"gemv_simd"];
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) { printf("PSO_FAIL %s\n", [[err localizedDescription] UTF8String]); return 4; }

    const int N = 4096, N4 = N/4;
    const size_t wbytes = (size_t)N * N * 2;
    _Float16* W = (_Float16*)malloc(wbytes);
    _Float16* X = (_Float16*)malloc((size_t)N * 2);
    for (int i = 0; i < N*N; i++) W[i] = (_Float16)(((i % 13) - 6) * 0.01f);
    for (int i = 0; i < N; i++)   X[i] = (_Float16)(((i % 7)  - 3) * 0.02f);

    id<MTLBuffer> bW = uploadPrivate(dev, W, wbytes);
    id<MTLBuffer> bX = uploadPrivate(dev, X, (size_t)N*2);
    id<MTLBuffer> bY = [dev newBufferWithLength:(size_t)N*sizeof(float) options:MTLResourceStorageModePrivate];
    id<MTLBuffer> bYshared = [dev newBufferWithLength:(size_t)N*sizeof(float) options:MTLResourceStorageModeShared];
    uint32_t n4 = N4;
    id<MTLBuffer> bN = [dev newBufferWithBytes:&n4 length:sizeof(n4) options:MTLResourceStorageModeShared];

    auto bench = [&](uint32_t RP, int iters, bool verify) {
      id<MTLBuffer> bRP = [dev newBufferWithBytes:&RP length:sizeof(RP) options:MTLResourceStorageModeShared];
      auto run = [&]() {
        id<MTLCommandBuffer> cb = [gQueue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:pso];
        [e setBuffer:bW offset:0 atIndex:0];
        [e setBuffer:bX offset:0 atIndex:1];
        [e setBuffer:bY offset:0 atIndex:2];
        [e setBuffer:bN offset:0 atIndex:3];
        [e setBuffer:bRP offset:0 atIndex:4];
        [e dispatchThreadgroups:MTLSizeMake(N/RP,1,1) threadsPerThreadgroup:MTLSizeMake(32*RP,1,1)];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
      };
      for (int i = 0; i < 3; i++) run();
      auto t0 = std::chrono::high_resolution_clock::now();
      for (int i = 0; i < iters; i++) run();
      auto t1 = std::chrono::high_resolution_clock::now();
      double dt = std::chrono::duration<double>(t1 - t0).count() / iters;
      double gb = (double)wbytes / 1e9;
      printf("GEMV RP=%2u: %.4f ms  %.1f GB/s\n", RP, dt*1000, gb/dt);
      if (verify) {
        id<MTLCommandBuffer> cb = [gQueue commandBuffer];
        id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
        [b copyFromBuffer:bY sourceOffset:0 toBuffer:bYshared destinationOffset:0 size:(size_t)N*sizeof(float)];
        [b endEncoding]; [cb commit]; [cb waitUntilCompleted];
        float* Y = (float*)[bYshared contents];
        double maxerr = 0.0;
        for (int r = 0; r < N; r += 311) {
          double acc = 0.0;
          for (int c = 0; c < N; c++) acc += (double)W[(size_t)r*N+c] * (double)X[c];
          double e = fabs(acc - (double)Y[r]); if (e > maxerr) maxerr = e;
        }
        printf("CORRECT max_abs_err=%.5f\n", maxerr);
      }
      return gb/dt;
    };

    double best = 0.0;
    for (uint32_t RP : {4u, 8u, 16u, 32u}) {
      double bps = bench(RP, 30, RP == 8u);
      if (bps > best) best = bps;
    }
    printf("BEST_BW %.1f GB/s\n", best);
    printf("EST 1.5B fp16 (3.0GB) -> %.1f tok/s ceiling\n", best/3.0);
    free(W); free(X);
    return 0;
  }
}
