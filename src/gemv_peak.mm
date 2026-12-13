#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <chrono>

static id<MTLCommandQueue> gQ;
static id<MTLBuffer> up(id<MTLDevice> dev, const void* d, size_t n) {
  id<MTLBuffer> s=[dev newBufferWithBytes:d length:n options:MTLResourceStorageModeShared];
  id<MTLBuffer> p=[dev newBufferWithLength:n options:MTLResourceStorageModePrivate];
  id<MTLCommandBuffer> cb=[gQ commandBuffer]; id<MTLBlitCommandEncoder> b=[cb blitCommandEncoder];
  [b copyFromBuffer:s sourceOffset:0 toBuffer:p destinationOffset:0 size:n]; [b endEncoding];
  [cb commit]; [cb waitUntilCompleted]; return p;
}
static const char* SRC = R"MSL(
#include <metal_stdlib>
using namespace metal;
kernel void gemv_simd(device const half4* W [[buffer(0)]], device const half4* x4 [[buffer(1)]],
                      device float* y [[buffer(2)]], constant uint& N4 [[buffer(3)]], constant uint& RP [[buffer(4)]],
                      uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]]) {
  uint lane = lid & 31u; uint row = tg*RP + (lid>>5); float acc=0.0f;
  for (uint c=lane; c<N4; c+=32u){ half4 w=W[row*N4+c]; half4 xv=x4[c];
    acc += float(w.x)*float(xv.x)+float(w.y)*float(xv.y)+float(w.z)*float(xv.z)+float(w.w)*float(xv.w); }
  acc = simd_sum(acc); if(lane==0u) y[row]=acc;
}
)MSL";

int main(){ @autoreleasepool {
  id<MTLDevice> dev=MTLCreateSystemDefaultDevice(); gQ=[dev newCommandQueue];
  NSError* err=nil;
  id<MTLLibrary> lib=[dev newLibraryWithSource:[NSString stringWithUTF8String:SRC] options:nil error:&err];
  id<MTLFunction> fn=[lib newFunctionWithName:@"gemv_simd"];
  id<MTLComputePipelineState> pso=[dev newComputePipelineStateWithFunction:fn error:&err];
  printf("DEVICE %s\n",[[dev name] UTF8String]);
  for (int N : {2048,4096,8192,16384}) {
    int N4=N/4; size_t wb=(size_t)N*N*2;
    _Float16* W=(_Float16*)malloc(wb); _Float16* X=(_Float16*)malloc((size_t)N*2);
    for(size_t i=0;i<(size_t)N*N;i++) W[i]=(_Float16)(((i%13)-6)*0.01f);
    for(int i=0;i<N;i++) X[i]=(_Float16)(((i%7)-3)*0.02f);
    id<MTLBuffer> bW=up(dev,W,wb); id<MTLBuffer> bX=up(dev,X,(size_t)N*2);
    id<MTLBuffer> bY=[dev newBufferWithLength:(size_t)N*sizeof(float) options:MTLResourceStorageModePrivate];
    uint32_t n4=N4, RP=32;
    id<MTLBuffer> bN=[dev newBufferWithBytes:&n4 length:4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> bRP=[dev newBufferWithBytes:&RP length:4 options:MTLResourceStorageModeShared];
    auto run=[&](){ id<MTLCommandBuffer> cb=[gQ commandBuffer]; id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder];
      [e setComputePipelineState:pso]; [e setBuffer:bW offset:0 atIndex:0]; [e setBuffer:bX offset:0 atIndex:1];
      [e setBuffer:bY offset:0 atIndex:2]; [e setBuffer:bN offset:0 atIndex:3]; [e setBuffer:bRP offset:0 atIndex:4];
      [e dispatchThreadgroups:MTLSizeMake(N/RP,1,1) threadsPerThreadgroup:MTLSizeMake(32*RP,1,1)];
      [e endEncoding]; [cb commit]; [cb waitUntilCompleted]; };
    for(int i=0;i<3;i++) run();
    auto t0=std::chrono::high_resolution_clock::now();
    for(int i=0;i<20;i++) run();
    auto t1=std::chrono::high_resolution_clock::now();
    double dt=std::chrono::duration<double>(t1-t0).count()/20; double gb=wb/1e9;
    printf("N=%5d  %.3f ms  %.1f GB/s\n", N, dt*1000, gb/dt);
    free(W); free(X);
  }
  return 0;
}}
