#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>

int main(){ @autoreleasepool {
  id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
  printf("name: %s\n", [[dev name] UTF8String]);
  printf("recommendedMaxWorkingSetSize: %.3f GB\n", dev.recommendedMaxWorkingSetSize/1e9);
  printf("currentAllocatedSize:        %.3f GB\n", dev.currentAllocatedSize/1e9);
  printf("maxBufferLength:             %.3f GB\n", (double)dev.maxBufferLength/1e9);
  printf("hasUnifiedMemory: %d\n", (int)dev.hasUnifiedMemory);
  double sizes[] = {1.6, 2.0, 3.087, 3.3};
  for (int i=0;i<4;i++){
    size_t n=(size_t)(sizes[i]*1e9);
    id<MTLBuffer> b=[dev newBufferWithLength:n options:MTLResourceStorageModePrivate];
    printf("alloc %.3f GB private -> %s\n", sizes[i], b? "OK":"FAIL");
    if(b){ printf("   currentAllocatedSize now %.3f GB\n", dev.currentAllocatedSize/1e9); }
  }
  return 0;
}}
