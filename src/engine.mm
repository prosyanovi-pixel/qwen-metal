// Minimal Qwen2.5-Coder-1.5B inference engine on Metal (AMD Radeon Pro 5300).
// Supports fp16 and int8 (per-row symmetric) weights.
// Usage: ./engine <tok> [<tok>...] [--gen N --temp T --topk K --topp P --ctx C --man f --bin f]
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cmath>
#include <chrono>
#include <iostream>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>
#include <sstream>
#include <algorithm>

static const char* MSL = R"MSL(
#include <metal_stdlib>
using namespace metal;
#define NOB 0xFFFFFFFFFFFFFFFFull

kernel void embed(device const half* W [[buffer(0)]], device half* X [[buffer(1)]],
                  constant ulong& off [[buffer(2)]], constant uint& N [[buffer(3)]],
                  constant uint& tok [[buffer(4)]], uint i [[thread_position_in_grid]]) {
  if (i < N) X[i] = W[(off>>1) + (ulong)tok*N + i];
}
kernel void embed_i8(device const char* W [[buffer(0)]], device half* X [[buffer(1)]],
                     constant ulong& off [[buffer(2)]], constant ulong& so [[buffer(3)]],
                     constant uint& N [[buffer(4)]], constant uint& tok [[buffer(5)]],
                     uint i [[thread_position_in_grid]]) {
  if (i < N) { float sc = ((device const float*)((device const char*)W + so))[tok];
    X[i] = half(float(W[off + (ulong)tok*N + i]) * sc); }
}

kernel void embed_i4(device const uchar* W [[buffer(0)]], device half* X [[buffer(1)]],
                     constant ulong& off [[buffer(2)]], constant ulong& so [[buffer(3)]],
                     constant uint& N [[buffer(4)]], constant uint& tok [[buffer(5)]],
                     constant uint& G [[buffer(6)]], uint i [[thread_position_in_grid]]) {
  if (i < N) {
    device const uchar* Wr = W + off + (ulong)tok*(N/2);
    device const float* SC = (device const float*)((device const uchar*)W + so);
    float sc = SC[(ulong)tok*(N/G) + (i/G)];
    uchar b = Wr[i>>1];
    int q = (i&1)? (b>>4) : (b&0xF);
    if(q>=8) q-=16;
    X[i] = half(float(q)*sc);
  }
}

kernel void rmsnorm(device const half* X [[buffer(0)]], device const half* W [[buffer(1)]],
                    device half* Y [[buffer(2)]], constant ulong& wo [[buffer(3)]],
                    constant uint& N [[buffer(4)]], constant float& eps [[buffer(5)]],
                    uint lid [[thread_position_in_threadgroup]]) {
  threadgroup float red[8];
  float ss = 0.0f;
  for (uint i=lid;i<N;i+=256u){ float v=float(X[i]); ss += v*v; }
  uint lane = lid & 31u, warp = lid >> 5u;
  float t = simd_sum(ss);
  if (lane==0u) red[warp]=t;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (warp==0u){ float u=(lane<8u)?red[lane]:0.0f; u=simd_sum(u); if(lane==0u) red[0]=u; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float scale = rsqrt(red[0]/float(N) + eps);
  device const half* Wp = W + (wo>>1);
  for (uint i=lid;i<N;i+=256u){ Y[i] = half(float(X[i])*scale*float(Wp[i])); }
}

kernel void gemv(device const half* W [[buffer(0)]], device const half* X [[buffer(1)]],
                 device half* Y [[buffer(2)]], constant ulong& wo [[buffer(3)]],
                 constant uint& N4 [[buffer(4)]], constant uint& RP [[buffer(5)]],
                 constant ulong& bo [[buffer(6)]],
                 uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]]) {
  uint lane = lid & 31u;
  uint row = tg*RP + (lid>>5u);
  device const half4* Wp = (device const half4*)(W + (wo>>1));
  device const half4* X4 = (device const half4*)X;
  float acc=0.0f;
  for (uint c=lane;c<N4;c+=32u){ half4 w=Wp[row*N4+c]; half4 xv=X4[c];
    acc += float(w.x)*float(xv.x)+float(w.y)*float(xv.y)+float(w.z)*float(xv.z)+float(w.w)*float(xv.w); }
  acc = simd_sum(acc);
  if (lane==0u){ float bv=0.0f;
    if(bo!=ulong(NOB)){ device const half* B=(device const half*)W+(bo>>1); bv=float(B[row]); }
    Y[row]=half(acc+bv); }
}

kernel void gemv_i8(device const char* W [[buffer(0)]], device const half* X [[buffer(1)]],
                    device half* Y [[buffer(2)]], constant ulong& wo [[buffer(3)]],
                    constant ulong& so [[buffer(4)]], constant uint& N4 [[buffer(5)]],
                    constant uint& RP [[buffer(6)]], constant ulong& bo [[buffer(7)]],
                    uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]]) {
  uint lane = lid & 31u;
  uint row = tg*RP + (lid>>5u);
  device const char4* Wp = (device const char4*)(W + wo);
  device const half4* X4 = (device const half4*)X;
  float acc=0.0f;
  for (uint c=lane;c<N4;c+=32u){ char4 w=Wp[row*N4+c]; half4 xv=X4[c];
    acc += float(w.x)*float(xv.x)+float(w.y)*float(xv.y)+float(w.z)*float(xv.z)+float(w.w)*float(xv.w); }
  acc = simd_sum(acc);
  if (lane==0u){ float sc=((device const float*)((device const char*)W+so))[row];
    float bv=0.0f; if(bo!=ulong(NOB)){ device const half* B=(device const half*)W+(bo>>1); bv=float(B[row]); }
    Y[row]=half(acc*sc+bv); }
}

kernel void gemv_i4(device const uchar* W [[buffer(0)]], device const half* X [[buffer(1)]],
                    device half* Y [[buffer(2)]], constant ulong& wo [[buffer(3)]],
                    constant ulong& so [[buffer(4)]], constant uint& C [[buffer(5)]],
                    constant uint& RP [[buffer(6)]], constant ulong& bo [[buffer(7)]],
                    constant uint& G [[buffer(8)]],
                    uint tg [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]]) {
  uint lane = lid & 31u;
  uint row = tg*RP + (lid>>5u);
  uint ng = C/G;
  device const uchar* Wr = W + wo + (ulong)row*(C/2);
  device const float* SC = (device const float*)((device const uchar*)W + so) + (ulong)row*ng;
  float acc=0.0f;
  for(uint base=0; base<C; base+=256u){
    uint c0=base + 8u*lane;
    float sc=SC[c0 / G];
    half4 a=*(device const half4*)(X + c0);
    half4 b=*(device const half4*)(X + c0 + 4u);
    device const uchar* wr = Wr + (c0>>1);
    uchar w0=wr[0], w1=wr[1], w2=wr[2], w3=wr[3];
    int q0=w0 & 0xF; if(q0>=8) q0-=16;
    int q1=(w0>>4)&0xF; if(q1>=8) q1-=16;
    int q2=w1 & 0xF; if(q2>=8) q2-=16;
    int q3=(w1>>4)&0xF; if(q3>=8) q3-=16;
    int q4=w2 & 0xF; if(q4>=8) q4-=16;
    int q5=(w2>>4)&0xF; if(q5>=8) q5-=16;
    int q6=w3 & 0xF; if(q6>=8) q6-=16;
    int q7=(w3>>4)&0xF; if(q7>=8) q7-=16;
    acc += (float(q0)*float(a.x) + float(q1)*float(a.y) + float(q2)*float(a.z) + float(q3)*float(a.w)
          + float(q4)*float(b.x) + float(q5)*float(b.y) + float(q6)*float(b.z) + float(q7)*float(b.w)) * sc;
  }
  acc = simd_sum(acc);
  if(lane==0u){ float bv=0.0f;
    if(bo!=ulong(NOB)){ device const half* B=(device const half*)W+(bo>>1); bv=float(B[row]); }
    Y[row]=half(acc+bv); }
}

kernel void rope(device half* Q [[buffer(0)]], constant float* CS [[buffer(1)]],
                 constant uint& nHeads [[buffer(2)]], constant uint& hd [[buffer(3)]],
                 uint gid [[thread_position_in_grid]]) {
  uint hd2 = hd>>1; uint h = gid / hd2, d = gid % hd2;
  if (h >= nHeads) return;
  uint base = h*hd;
  float x1=float(Q[base+d]), x2=float(Q[base+d+hd2]);
  float c=CS[d], s=CS[hd2+d];
  Q[base+d]      = half(x1*c - x2*s);
  Q[base+d+hd2]  = half(x2*c + x1*s);
}

kernel void kv_store(device const half* K [[buffer(0)]], device const half* V [[buffer(1)]],
                     device half* KC [[buffer(2)]], device half* VC [[buffer(3)]],
                     constant ulong& ko [[buffer(4)]], constant ulong& vo [[buffer(5)]],
                     constant uint& pos [[buffer(6)]], constant uint& N [[buffer(7)]],
                     uint i [[thread_position_in_grid]]) {
  if(i<N){ ulong o=(ulong)pos*N+i; KC[(ko>>1)+o]=K[i]; VC[(vo>>1)+o]=V[i]; }
}

kernel void attention(device const half* Q [[buffer(0)]], device const half* KC [[buffer(1)]],
                      device const half* VC [[buffer(2)]], device half* OUT [[buffer(3)]],
                      constant uint& nHeads [[buffer(4)]], constant uint& nKv [[buffer(5)]],
                      constant uint& hd [[buffer(6)]], constant uint& pos [[buffer(7)]],
                      constant float& scale [[buffer(8)]], constant ulong& ko [[buffer(9)]],
                      constant ulong& vo [[buffer(10)]],
                      uint hg [[threadgroup_position_in_grid]], uint lane [[thread_position_in_threadgroup]]) {
  uint group = nHeads / nKv; uint kvh = hg / group; uint qb = hg*hd; uint rowN = nKv*hd;
  device const half* Kbase = KC + (ko>>1) + (ulong)kvh*hd;
  device const half* Vbase = VC + (vo>>1) + (ulong)kvh*hd;
  float m=-INFINITY, l=0.0f;
  float a0=0,a1=0,a2=0,a3=0;
  for(uint t=0;t<=pos;t++){
    device const half* kk = Kbase + (ulong)t*rowN;
    float s = float(Q[qb+lane])*float(kk[lane])
            + float(Q[qb+lane+32u])*float(kk[lane+32u])
            + float(Q[qb+lane+64u])*float(kk[lane+64u])
            + float(Q[qb+lane+96u])*float(kk[lane+96u]);
    s = simd_sum(s)*scale;
    float mn = max(m,s); float eo = exp(m-mn), en = exp(s-mn);
    l = l*eo + en;
    device const half* vv = Vbase + (ulong)t*rowN;
    a0=a0*eo+en*float(vv[lane]); a1=a1*eo+en*float(vv[lane+32u]);
    a2=a2*eo+en*float(vv[lane+64u]); a3=a3*eo+en*float(vv[lane+96u]);
    m=mn;
  }
  float inv=1.0f/l;
  OUT[qb+lane]=half(a0*inv); OUT[qb+lane+32u]=half(a1*inv);
  OUT[qb+lane+64u]=half(a2*inv); OUT[qb+lane+96u]=half(a3*inv);
}

kernel void attention_split(device const half* Q [[buffer(0)]], device const half* KC [[buffer(1)]],
                            device const half* VC [[buffer(2)]], device float* PART [[buffer(3)]],
                            device float* PML [[buffer(4)]],
                            constant uint& nHeads [[buffer(5)]], constant uint& nKv [[buffer(6)]],
                            constant uint& hd [[buffer(7)]], constant uint& pos [[buffer(8)]],
                            constant float& scale [[buffer(9)]], constant ulong& ko [[buffer(10)]],
                            constant ulong& vo [[buffer(11)]], constant uint& S [[buffer(12)]],
                            constant uint& chunk [[buffer(13)]],
                            uint gid [[threadgroup_position_in_grid]], uint lane [[thread_position_in_threadgroup]]) {
  uint hg = gid / S; uint sp = gid % S;
  uint group = nHeads / nKv; uint kvh = hg / group; uint qb = hg*hd; uint rowN = nKv*hd;
  device const half* Kbase = KC + (ko>>1) + (ulong)kvh*hd;
  device const half* Vbase = VC + (vo>>1) + (ulong)kvh*hd;
  uint t0 = sp*chunk; uint t1 = min(pos+1u, t0+chunk);
  float m=-INFINITY, l=0.0f;
  float a0=0,a1=0,a2=0,a3=0;
  for(uint t=t0;t<t1;t++){
    device const half* kk = Kbase + (ulong)t*rowN;
    float s = float(Q[qb+lane])*float(kk[lane])
            + float(Q[qb+lane+32u])*float(kk[lane+32u])
            + float(Q[qb+lane+64u])*float(kk[lane+64u])
            + float(Q[qb+lane+96u])*float(kk[lane+96u]);
    s = simd_sum(s)*scale;
    float mn = max(m,s); float eo = exp(m-mn), en = exp(s-mn);
    l = l*eo + en;
    device const half* vv = Vbase + (ulong)t*rowN;
    a0=a0*eo+en*float(vv[lane]); a1=a1*eo+en*float(vv[lane+32u]);
    a2=a2*eo+en*float(vv[lane+64u]); a3=a3*eo+en*float(vv[lane+96u]);
    m=mn;
  }
  device float* P = PART + (ulong)(hg*S+sp)*hd;
  P[lane]=a0; P[lane+32u]=a1; P[lane+64u]=a2; P[lane+96u]=a3;
  if(lane==0u){ PML[(hg*S+sp)*2u]=m; PML[(hg*S+sp)*2u+1u]=l; }
}

kernel void attention_combine(device const float* PART [[buffer(0)]], device const float* PML [[buffer(1)]],
                              device half* OUT [[buffer(2)]], constant uint& hd [[buffer(3)]],
                              constant uint& S [[buffer(4)]],
                              uint hg [[threadgroup_position_in_grid]], uint lane [[thread_position_in_threadgroup]]) {
  float m=-INFINITY, l=0.0f;
  float a0=0,a1=0,a2=0,a3=0;
  for(uint sp=0; sp<S; sp++){
    float ls = PML[(hg*S+sp)*2u+1u];
    if(!(ls > 0.0f)) continue;
    float ms = PML[(hg*S+sp)*2u];
    float mn = max(m, ms);
    float eo = exp(m-mn), en = exp(ms-mn);
    device const float* P = PART + (ulong)(hg*S+sp)*hd;
    a0=a0*eo+en*P[lane]; a1=a1*eo+en*P[lane+32u];
    a2=a2*eo+en*P[lane+64u]; a3=a3*eo+en*P[lane+96u];
    l=l*eo+ls*en; m=mn;
  }
  float inv = l>0.0f ? 1.0f/l : 0.0f;
  uint qb=hg*hd;
  OUT[qb+lane]=half(a0*inv); OUT[qb+lane+32u]=half(a1*inv);
  OUT[qb+lane+64u]=half(a2*inv); OUT[qb+lane+96u]=half(a3*inv);
}

kernel void silu_mul(device half* G [[buffer(0)]], device const half* U [[buffer(1)]],
                     constant uint& N [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  if(i<N){ float g=float(G[i]); G[i]=half((g/(1.0f+exp(-g)))*float(U[i])); }
}
kernel void vadd(device half* X [[buffer(0)]], device const half* Y [[buffer(1)]],
                 constant uint& N [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  if(i<N) X[i]=half(float(X[i])+float(Y[i]));
}

// ---------------- batched prefill ----------------
kernel void embed_batch_i8(device const char* W [[buffer(0)]], device half* X [[buffer(1)]],
                           constant ulong& off [[buffer(2)]], constant ulong& so [[buffer(3)]],
                           constant uint& N [[buffer(4)]], constant uint& P [[buffer(5)]],
                           constant uint* toks [[buffer(6)]], uint i [[thread_position_in_grid]]) {
  if(i < P*N){ uint t=i/N, d=i%N; uint tok=toks[t];
    float sc=((device const float*)((device const char*)W+so))[tok];
    X[i]=half(float(W[off+(ulong)tok*N+d])*sc); }
}

kernel void embed_batch_i4(device const uchar* W [[buffer(0)]], device half* X [[buffer(1)]],
                           constant ulong& off [[buffer(2)]], constant ulong& so [[buffer(3)]],
                           constant uint& N [[buffer(4)]], constant uint& P [[buffer(5)]],
                           constant uint* toks [[buffer(6)]], constant uint& G [[buffer(7)]],
                           uint i [[thread_position_in_grid]]) {
  if(i < P*N){ uint t=i/N, d=i%N; uint tok=toks[t];
    device const uchar* Wr = W + off + (ulong)tok*(N/2);
    device const float* SC = (device const float*)((device const uchar*)W+so);
    float sc = SC[(ulong)tok*(N/G) + (d/G)];
    uchar b=Wr[d>>1]; int q=(d&1)?(b>>4):(b&0xF); if(q>=8) q-=16;
    X[i]=half(float(q)*sc); }
}

kernel void rmsnorm_batch(device const half* X [[buffer(0)]], device const half* W [[buffer(1)]],
                          device half* Y [[buffer(2)]], constant ulong& wo [[buffer(3)]],
                          constant uint& N [[buffer(4)]], constant float& eps [[buffer(5)]],
                          uint gid [[threadgroup_position_in_grid]], uint lid [[thread_position_in_threadgroup]]) {
  threadgroup float red[8];
  device const half* xr = X + (ulong)gid*N;
  float ss=0.0f; for(uint i=lid;i<N;i+=256u){ float v=float(xr[i]); ss+=v*v; }
  uint lane=lid&31u, warp=lid>>5u;
  float t=simd_sum(ss); if(lane==0u) red[warp]=t;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if(warp==0u){ float u=(lane<8u)?red[lane]:0.0f; u=simd_sum(u); if(lane==0u) red[0]=u; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float sc=rsqrt(red[0]/float(N)+eps); device const half* Wp=W+(wo>>1);
  device half* yr=Y+(ulong)gid*N;
  for(uint i=lid;i<N;i+=256u) yr[i]=half(float(xr[i])*sc*float(Wp[i]));
}

kernel void gemm_i8(device const char* W [[buffer(0)]], device const half* X [[buffer(1)]],
                    device half* Y [[buffer(2)]], constant ulong& wo [[buffer(3)]],
                    constant ulong& so [[buffer(4)]], constant ulong& bo [[buffer(5)]],
                    constant uint& P [[buffer(6)]], constant uint& R [[buffer(7)]], constant uint& C [[buffer(8)]],
                    uint2 tgid [[threadgroup_position_in_grid]], uint2 tid [[thread_position_in_threadgroup]]) {
  const uint TP=32, TR=32, KK=32;
  uint t0=tgid.x*TP, r0=tgid.y*TR, tx=tid.x, ty=tid.y;
  threadgroup float Xs[32][32];
  threadgroup float Ws[32][32];
  device const char* Wp = W + wo;
  float a00=0,a01=0,a10=0,a11=0;
  uint lin=tid.x + tid.y*16u;
  for(uint c0=0;c0<C;c0+=KK){
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint s=lin; s<TP*KK; s+=256u){ uint i=s/KK, k=s%KK;
      Xs[i][k] = (t0+i<P && c0+k<C)? float(X[(ulong)(t0+i)*C + c0+k]) : 0.0f; }
    for(uint s=lin; s<TR*KK; s+=256u){ uint i=s/KK, k=s%KK;
      Ws[i][k] = (r0+i<R && c0+k<C)? float(Wp[(ulong)(r0+i)*C + c0+k]) : 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint k=0;k<KK;k++){
      float xa=Xs[2u*tx][k], xb=Xs[2u*tx+1u][k];
      float wa=Ws[2u*ty][k], wb=Ws[2u*ty+1u][k];
      a00+=xa*wa; a01+=xa*wb; a10+=xb*wa; a11+=xb*wb;
    }
  }
  uint tA=t0+2u*tx, tB=tA+1u, rA=r0+2u*ty, rB=rA+1u;
  float scA=((device const float*)((device const char*)W+so))[min(rA,R-1u)];
  float scB=((device const float*)((device const char*)W+so))[min(rB,R-1u)];
  float bA=0,bB=0;
  if(bo!=ulong(NOB)){ device const half* B=(device const half*)W+(bo>>1); bA=float(B[min(rA,R-1u)]); bB=float(B[min(rB,R-1u)]); }
  if(tA<P && rA<R) Y[(ulong)tA*R+rA]=half(a00*scA+bA);
  if(tA<P && rB<R) Y[(ulong)tA*R+rB]=half(a01*scB+bB);
  if(tB<P && rA<R) Y[(ulong)tB*R+rA]=half(a10*scA+bA);
  if(tB<P && rB<R) Y[(ulong)tB*R+rB]=half(a11*scB+bB);
}

kernel void gemm_i8_4(device const char* W [[buffer(0)]], device const half* X [[buffer(1)]],
                      device half* Y [[buffer(2)]], constant ulong& wo [[buffer(3)]],
                      constant ulong& so [[buffer(4)]], constant ulong& bo [[buffer(5)]],
                      constant uint& P [[buffer(6)]], constant uint& R [[buffer(7)]], constant uint& C [[buffer(8)]],
                      uint2 tgid [[threadgroup_position_in_grid]], uint2 tid [[thread_position_in_threadgroup]]) {
  const uint TP=32, TR=32, KK=32, NT=64;
  uint t0=tgid.x*TP, r0=tgid.y*TR, tx=tid.x, ty=tid.y;
  threadgroup float Xs[32][32];
  threadgroup float Ws[32][32];
  device const char* Wp = W + wo;
  float a00=0,a01=0,a02=0,a03=0,a10=0,a11=0,a12=0,a13=0;
  float a20=0,a21=0,a22=0,a23=0,a30=0,a31=0,a32=0,a33=0;
  uint lin=tid.x + tid.y*8u;
  for(uint c0=0;c0<C;c0+=KK){
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint s=lin; s<TP*KK; s+=NT){ uint i=s/KK, k=s%KK;
      Xs[i][k] = (t0+i<P && c0+k<C)? float(X[(ulong)(t0+i)*C + c0+k]) : 0.0f; }
    for(uint s=lin; s<TR*KK; s+=NT){ uint i=s/KK, k=s%KK;
      Ws[i][k] = (r0+i<R && c0+k<C)? float(Wp[(ulong)(r0+i)*C + c0+k]) : 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint k=0;k<KK;k++){
      float x0=Xs[4u*tx+0u][k], x1=Xs[4u*tx+1u][k], x2=Xs[4u*tx+2u][k], x3=Xs[4u*tx+3u][k];
      float w0=Ws[4u*ty+0u][k], w1=Ws[4u*ty+1u][k], w2=Ws[4u*ty+2u][k], w3=Ws[4u*ty+3u][k];
      a00+=x0*w0; a01+=x0*w1; a02+=x0*w2; a03+=x0*w3;
      a10+=x1*w0; a11+=x1*w1; a12+=x1*w2; a13+=x1*w3;
      a20+=x2*w0; a21+=x2*w1; a22+=x2*w2; a23+=x2*w3;
      a30+=x3*w0; a31+=x3*w1; a32+=x3*w2; a33+=x3*w3;
    }
  }
  uint tA=t0+4u*tx, rA=r0+4u*ty;
  uint r0i=min(rA+0u,R-1u), r1i=min(rA+1u,R-1u), r2i=min(rA+2u,R-1u), r3i=min(rA+3u,R-1u);
  device const float* SC=(device const float*)((device const char*)W+so);
  float s0=SC[r0i], s1=SC[r1i], s2=SC[r2i], s3=SC[r3i];
  float b0=0,b1=0,b2=0,b3=0;
  if(bo!=ulong(NOB)){ device const half* B=(device const half*)W+(bo>>1);
    b0=float(B[r0i]); b1=float(B[r1i]); b2=float(B[r2i]); b3=float(B[r3i]); }
  if(tA+0u<P){
    if(rA+0u<R) Y[(ulong)(tA+0u)*R+rA+0u]=half(a00*s0+b0);
    if(rA+1u<R) Y[(ulong)(tA+0u)*R+rA+1u]=half(a01*s1+b1);
    if(rA+2u<R) Y[(ulong)(tA+0u)*R+rA+2u]=half(a02*s2+b2);
    if(rA+3u<R) Y[(ulong)(tA+0u)*R+rA+3u]=half(a03*s3+b3);
  }
  if(tA+1u<P){
    if(rA+0u<R) Y[(ulong)(tA+1u)*R+rA+0u]=half(a10*s0+b0);
    if(rA+1u<R) Y[(ulong)(tA+1u)*R+rA+1u]=half(a11*s1+b1);
    if(rA+2u<R) Y[(ulong)(tA+1u)*R+rA+2u]=half(a12*s2+b2);
    if(rA+3u<R) Y[(ulong)(tA+1u)*R+rA+3u]=half(a13*s3+b3);
  }
  if(tA+2u<P){
    if(rA+0u<R) Y[(ulong)(tA+2u)*R+rA+0u]=half(a20*s0+b0);
    if(rA+1u<R) Y[(ulong)(tA+2u)*R+rA+1u]=half(a21*s1+b1);
    if(rA+2u<R) Y[(ulong)(tA+2u)*R+rA+2u]=half(a22*s2+b2);
    if(rA+3u<R) Y[(ulong)(tA+2u)*R+rA+3u]=half(a23*s3+b3);
  }
  if(tA+3u<P){
    if(rA+0u<R) Y[(ulong)(tA+3u)*R+rA+0u]=half(a30*s0+b0);
    if(rA+1u<R) Y[(ulong)(tA+3u)*R+rA+1u]=half(a31*s1+b1);
    if(rA+2u<R) Y[(ulong)(tA+3u)*R+rA+2u]=half(a32*s2+b2);
    if(rA+3u<R) Y[(ulong)(tA+3u)*R+rA+3u]=half(a33*s3+b3);
  }
}

kernel void gemm_i4(device const uchar* W [[buffer(0)]], device const half* X [[buffer(1)]],
                    device half* Y [[buffer(2)]], constant ulong& wo [[buffer(3)]],
                    constant ulong& so [[buffer(4)]], constant ulong& bo [[buffer(5)]],
                    constant uint& P [[buffer(6)]], constant uint& R [[buffer(7)]], constant uint& C [[buffer(8)]],
                    constant uint& G [[buffer(9)]],
                    uint2 tgid [[threadgroup_position_in_grid]], uint2 tid [[thread_position_in_threadgroup]]) {
  const uint TP=32, TR=32, KK=32;
  uint t0=tgid.x*TP, r0=tgid.y*TR, tx=tid.x, ty=tid.y;
  threadgroup float Xs[32][32];
  threadgroup float Ws[32][32];
  device const uchar* Wp = W + wo;
  device const float* SC = (device const float*)((device const uchar*)W + so);
  uint ng = C/G;
  float a00=0,a01=0,a10=0,a11=0;
  uint lin=tid.x + tid.y*16u;
  for(uint c0=0;c0<C;c0+=KK){
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint s=lin; s<TP*KK; s+=256u){ uint i=s/KK, k=s%KK;
      Xs[i][k] = (t0+i<P && c0+k<C)? float(X[(ulong)(t0+i)*C + c0+k]) : 0.0f; }
    for(uint s=lin; s<TR*KK; s+=256u){ uint i=s/KK, k=s%KK;
      if(r0+i<R && c0+k<C){ uint col=c0+k;
        uchar b=Wp[(ulong)(r0+i)*(C/2) + (col>>1)];
        int q=(col&1)? (b>>4):(b&0xF); if(q>=8) q-=16;
        Ws[i][k]=float(q)*SC[(ulong)(r0+i)*ng + (col/G)];
      } else Ws[i][k]=0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint k=0;k<KK;k++){
      float xa=Xs[2u*tx][k], xb=Xs[2u*tx+1u][k];
      float wa=Ws[2u*ty][k], wb=Ws[2u*ty+1u][k];
      a00+=xa*wa; a01+=xa*wb; a10+=xb*wa; a11+=xb*wb;
    }
  }
  uint tA=t0+2u*tx, tB=tA+1u, rA=r0+2u*ty, rB=rA+1u;
  float bA=0,bB=0;
  if(bo!=ulong(NOB)){ device const half* B=(device const half*)W+(bo>>1); bA=float(B[min(rA,R-1u)]); bB=float(B[min(rB,R-1u)]); }
  if(tA<P && rA<R) Y[(ulong)tA*R+rA]=half(a00+bA);
  if(tA<P && rB<R) Y[(ulong)tA*R+rB]=half(a01+bB);
  if(tB<P && rA<R) Y[(ulong)tB*R+rA]=half(a10+bA);
  if(tB<P && rB<R) Y[(ulong)tB*R+rB]=half(a11+bB);
}

kernel void gemm_i4_4(device const uchar* W [[buffer(0)]], device const half* X [[buffer(1)]],
                      device half* Y [[buffer(2)]], constant ulong& wo [[buffer(3)]],
                      constant ulong& so [[buffer(4)]], constant ulong& bo [[buffer(5)]],
                      constant uint& P [[buffer(6)]], constant uint& R [[buffer(7)]], constant uint& C [[buffer(8)]],
                      constant uint& G [[buffer(9)]],
                      uint2 tgid [[threadgroup_position_in_grid]], uint2 tid [[thread_position_in_threadgroup]]) {
  const uint TP=32, TR=32, KK=32, NT=64;
  uint t0=tgid.x*TP, r0=tgid.y*TR, tx=tid.x, ty=tid.y;
  threadgroup float Xs[32][32];
  threadgroup float Ws[32][32];
  device const uchar* Wp = W + wo;
  device const float* SC = (device const float*)((device const uchar*)W + so);
  uint ng = C/G;
  float a00=0,a01=0,a02=0,a03=0,a10=0,a11=0,a12=0,a13=0;
  float a20=0,a21=0,a22=0,a23=0,a30=0,a31=0,a32=0,a33=0;
  uint lin=tid.x + tid.y*8u;
  for(uint c0=0;c0<C;c0+=KK){
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint s=lin; s<TP*KK; s+=NT){ uint i=s/KK, k=s%KK;
      Xs[i][k] = (t0+i<P && c0+k<C)? float(X[(ulong)(t0+i)*C + c0+k]) : 0.0f; }
    for(uint s=lin; s<TR*KK; s+=NT){ uint i=s/KK, k=s%KK;
      if(r0+i<R && c0+k<C){ uint col=c0+k;
        uchar b=Wp[(ulong)(r0+i)*(C/2) + (col>>1)];
        int q=(col&1)? (b>>4):(b&0xF); if(q>=8) q-=16;
        Ws[i][k]=float(q)*SC[(ulong)(r0+i)*ng + (col/G)];
      } else Ws[i][k]=0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint k=0;k<KK;k++){
      float x0=Xs[4u*tx+0u][k], x1=Xs[4u*tx+1u][k], x2=Xs[4u*tx+2u][k], x3=Xs[4u*tx+3u][k];
      float w0=Ws[4u*ty+0u][k], w1=Ws[4u*ty+1u][k], w2=Ws[4u*ty+2u][k], w3=Ws[4u*ty+3u][k];
      a00+=x0*w0; a01+=x0*w1; a02+=x0*w2; a03+=x0*w3;
      a10+=x1*w0; a11+=x1*w1; a12+=x1*w2; a13+=x1*w3;
      a20+=x2*w0; a21+=x2*w1; a22+=x2*w2; a23+=x2*w3;
      a30+=x3*w0; a31+=x3*w1; a32+=x3*w2; a33+=x3*w3;
    }
  }
  uint tA=t0+4u*tx, rA=r0+4u*ty;
  uint r0i=min(rA+0u,R-1u), r1i=min(rA+1u,R-1u), r2i=min(rA+2u,R-1u), r3i=min(rA+3u,R-1u);
  float b0=0,b1=0,b2=0,b3=0;
  if(bo!=ulong(NOB)){ device const half* B=(device const half*)W+(bo>>1);
    b0=float(B[r0i]); b1=float(B[r1i]); b2=float(B[r2i]); b3=float(B[r3i]); }
  if(tA+0u<P){
    if(rA+0u<R) Y[(ulong)(tA+0u)*R+rA+0u]=half(a00+b0);
    if(rA+1u<R) Y[(ulong)(tA+0u)*R+rA+1u]=half(a01+b1);
    if(rA+2u<R) Y[(ulong)(tA+0u)*R+rA+2u]=half(a02+b2);
    if(rA+3u<R) Y[(ulong)(tA+0u)*R+rA+3u]=half(a03+b3);
  }
  if(tA+1u<P){
    if(rA+0u<R) Y[(ulong)(tA+1u)*R+rA+0u]=half(a10+b0);
    if(rA+1u<R) Y[(ulong)(tA+1u)*R+rA+1u]=half(a11+b1);
    if(rA+2u<R) Y[(ulong)(tA+1u)*R+rA+2u]=half(a12+b2);
    if(rA+3u<R) Y[(ulong)(tA+1u)*R+rA+3u]=half(a13+b3);
  }
  if(tA+2u<P){
    if(rA+0u<R) Y[(ulong)(tA+2u)*R+rA+0u]=half(a20+b0);
    if(rA+1u<R) Y[(ulong)(tA+2u)*R+rA+1u]=half(a21+b1);
    if(rA+2u<R) Y[(ulong)(tA+2u)*R+rA+2u]=half(a22+b2);
    if(rA+3u<R) Y[(ulong)(tA+2u)*R+rA+3u]=half(a23+b3);
  }
  if(tA+3u<P){
    if(rA+0u<R) Y[(ulong)(tA+3u)*R+rA+0u]=half(a30+b0);
    if(rA+1u<R) Y[(ulong)(tA+3u)*R+rA+1u]=half(a31+b1);
    if(rA+2u<R) Y[(ulong)(tA+3u)*R+rA+2u]=half(a32+b2);
    if(rA+3u<R) Y[(ulong)(tA+3u)*R+rA+3u]=half(a33+b3);
  }
}

kernel void rope_batch(device half* Q [[buffer(0)]], constant float* invf [[buffer(1)]],
                       constant uint& nHeads [[buffer(2)]], constant uint& hd [[buffer(3)]],
                       constant uint& p0 [[buffer(4)]], uint gid [[thread_position_in_grid]]) {
  uint hd2=hd>>1; uint perH=nHeads*hd2;
  uint i=gid/perH, rem=gid%perH, h=rem/hd2, d=rem%hd2;
  uint pos=p0+i, base=i*(nHeads*hd)+h*hd;
  float a=pos*invf[d]; float c=cos(a), s=sin(a);
  float x1=float(Q[base+d]), x2=float(Q[base+d+hd2]);
  Q[base+d]=half(x1*c-x2*s); Q[base+d+hd2]=half(x2*c+x1*s);
}

kernel void kv_store_batch(device const half* K [[buffer(0)]], device const half* V [[buffer(1)]],
                           device half* KC [[buffer(2)]], device half* VC [[buffer(3)]],
                           constant ulong& ko [[buffer(4)]], constant ulong& vo [[buffer(5)]],
                           constant uint& p0 [[buffer(6)]], constant uint& N [[buffer(7)]],
                           constant uint& P [[buffer(8)]], uint i [[thread_position_in_grid]]) {
  if(i<P*N){ uint t=i/N, d=i%N; ulong o=(ulong)(p0+t)*N+d;
    KC[(ko>>1)+o]=K[i]; VC[(vo>>1)+o]=V[i]; }
}

kernel void attention_batch(device const half* Q [[buffer(0)]], device const half* KC [[buffer(1)]],
                            device const half* VC [[buffer(2)]], device half* OUT [[buffer(3)]],
                            constant uint& nHeads [[buffer(4)]], constant uint& nKv [[buffer(5)]],
                            constant uint& hd [[buffer(6)]], constant uint& p0 [[buffer(7)]],
                            constant float& scale [[buffer(8)]], constant ulong& ko [[buffer(9)]],
                            constant ulong& vo [[buffer(10)]],
                            uint hg [[threadgroup_position_in_grid]], uint lane [[thread_position_in_threadgroup]]) {
  uint i = hg / nHeads; uint h = hg % nHeads;
  uint group = nHeads/nKv; uint kvh = h/group; uint pos=p0+i;
  uint qb = i*(nHeads*hd) + h*hd; uint rowN = nKv*hd;
  device const half* Kbase = KC + (ko>>1) + (ulong)kvh*hd;
  device const half* Vbase = VC + (vo>>1) + (ulong)kvh*hd;
  float m=-INFINITY, l=0.0f; float a0=0,a1=0,a2=0,a3=0;
  for(uint t=0;t<=pos;t++){
    device const half* kk=Kbase+(ulong)t*rowN;
    float s=float(Q[qb+lane])*float(kk[lane]) + float(Q[qb+lane+32u])*float(kk[lane+32u])
          + float(Q[qb+lane+64u])*float(kk[lane+64u]) + float(Q[qb+lane+96u])*float(kk[lane+96u]);
    s=simd_sum(s)*scale; float mn=max(m,s); float eo=exp(m-mn), en=exp(s-mn); l=l*eo+en;
    device const half* vv=Vbase+(ulong)t*rowN;
    a0=a0*eo+en*float(vv[lane]); a1=a1*eo+en*float(vv[lane+32u]);
    a2=a2*eo+en*float(vv[lane+64u]); a3=a3*eo+en*float(vv[lane+96u]);
    m=mn;
  }
  float inv=1.0f/l;
  OUT[qb+lane]=half(a0*inv); OUT[qb+lane+32u]=half(a1*inv);
  OUT[qb+lane+64u]=half(a2*inv); OUT[qb+lane+96u]=half(a3*inv);
}

kernel void kv_store_i8(device const half* K [[buffer(0)]], device const half* V [[buffer(1)]],
                        device char* KC [[buffer(2)]], device char* VC [[buffer(3)]],
                        device float* KCS [[buffer(4)]], device float* VCS [[buffer(5)]],
                        constant ulong& ko [[buffer(6)]], constant ulong& vo [[buffer(7)]],
                        constant ulong& kso [[buffer(8)]], constant ulong& vso [[buffer(9)]],
                        constant uint& pos [[buffer(10)]], constant uint& nKv [[buffer(11)]],
                        constant uint& hd [[buffer(12)]],
                        uint kvh [[threadgroup_position_in_grid]], uint lane [[thread_position_in_threadgroup]]) {
  uint off = kvh * hd;
  float k0=float(K[off+lane]), k1=float(K[off+lane+32u]), k2=float(K[off+lane+64u]), k3=float(K[off+lane+96u]);
  float km = simd_max(max(max(fabs(k0),fabs(k1)), max(fabs(k2),fabs(k3))));
  float ks = (km == 0.0f) ? 1.0f : (km / 127.0f); float iks = 1.0f / ks;
  ulong dst = (ulong)pos * (nKv * hd) + off;
  KC[ko + dst + lane] = char(clamp(rint(k0*iks), -127.0f, 127.0f));
  KC[ko + dst + lane + 32u] = char(clamp(rint(k1*iks), -127.0f, 127.0f));
  KC[ko + dst + lane + 64u] = char(clamp(rint(k2*iks), -127.0f, 127.0f));
  KC[ko + dst + lane + 96u] = char(clamp(rint(k3*iks), -127.0f, 127.0f));
  float v0=float(V[off+lane]), v1=float(V[off+lane+32u]), v2=float(V[off+lane+64u]), v3=float(V[off+lane+96u]);
  float vm = simd_max(max(max(fabs(v0),fabs(v1)), max(fabs(v2),fabs(v3))));
  float vs = (vm == 0.0f) ? 1.0f : (vm / 127.0f); float ivs = 1.0f / vs;
  VC[vo + dst + lane] = char(clamp(rint(v0*ivs), -127.0f, 127.0f));
  VC[vo + dst + lane + 32u] = char(clamp(rint(v1*ivs), -127.0f, 127.0f));
  VC[vo + dst + lane + 64u] = char(clamp(rint(v2*ivs), -127.0f, 127.0f));
  VC[vo + dst + lane + 96u] = char(clamp(rint(v3*ivs), -127.0f, 127.0f));
  if(lane==0u){ KCS[kso + (ulong)pos*nKv + kvh] = ks; VCS[vso + (ulong)pos*nKv + kvh] = vs; }
}

kernel void kv_store_batch_i8(device const half* K [[buffer(0)]], device const half* V [[buffer(1)]],
                              device char* KC [[buffer(2)]], device char* VC [[buffer(3)]],
                              device float* KCS [[buffer(4)]], device float* VCS [[buffer(5)]],
                              constant ulong& ko [[buffer(6)]], constant ulong& vo [[buffer(7)]],
                              constant ulong& kso [[buffer(8)]], constant ulong& vso [[buffer(9)]],
                              constant uint& p0 [[buffer(10)]], constant uint& nKv [[buffer(11)]],
                              constant uint& hd [[buffer(12)]],
                              uint gid [[threadgroup_position_in_grid]], uint lane [[thread_position_in_threadgroup]]) {
  uint t = gid / nKv; uint kvh = gid % nKv;
  uint off = gid * hd;
  float k0=float(K[off+lane]), k1=float(K[off+lane+32u]), k2=float(K[off+lane+64u]), k3=float(K[off+lane+96u]);
  float km = simd_max(max(max(fabs(k0),fabs(k1)), max(fabs(k2),fabs(k3))));
  float ks = (km == 0.0f) ? 1.0f : (km / 127.0f); float iks = 1.0f / ks;
  ulong dst = (ulong)(p0 + t) * (nKv * hd) + kvh * hd;
  KC[ko + dst + lane] = char(clamp(rint(k0*iks), -127.0f, 127.0f));
  KC[ko + dst + lane + 32u] = char(clamp(rint(k1*iks), -127.0f, 127.0f));
  KC[ko + dst + lane + 64u] = char(clamp(rint(k2*iks), -127.0f, 127.0f));
  KC[ko + dst + lane + 96u] = char(clamp(rint(k3*iks), -127.0f, 127.0f));
  float v0=float(V[off+lane]), v1=float(V[off+lane+32u]), v2=float(V[off+lane+64u]), v3=float(V[off+lane+96u]);
  float vm = simd_max(max(max(fabs(v0),fabs(v1)), max(fabs(v2),fabs(v3))));
  float vs = (vm == 0.0f) ? 1.0f : (vm / 127.0f); float ivs = 1.0f / vs;
  VC[vo + dst + lane] = char(clamp(rint(v0*ivs), -127.0f, 127.0f));
  VC[vo + dst + lane + 32u] = char(clamp(rint(v1*ivs), -127.0f, 127.0f));
  VC[vo + dst + lane + 64u] = char(clamp(rint(v2*ivs), -127.0f, 127.0f));
  VC[vo + dst + lane + 96u] = char(clamp(rint(v3*ivs), -127.0f, 127.0f));
  if(lane==0u){ KCS[kso + (ulong)(p0+t)*nKv + kvh] = ks; VCS[vso + (ulong)(p0+t)*nKv + kvh] = vs; }
}

kernel void attention_split_i8(device const half* Q [[buffer(0)]], device const char* KC [[buffer(1)]],
                               device const char* VC [[buffer(2)]], device const float* KCS [[buffer(3)]],
                               device const float* VCS [[buffer(4)]], device float* PART [[buffer(5)]],
                               device float* PML [[buffer(6)]],
                               constant uint& nHeads [[buffer(7)]], constant uint& nKv [[buffer(8)]],
                               constant uint& hd [[buffer(9)]], constant uint& pos [[buffer(10)]],
                               constant float& scale [[buffer(11)]], constant ulong& ko [[buffer(12)]],
                               constant ulong& vo [[buffer(13)]], constant ulong& kso [[buffer(14)]],
                               constant ulong& vso [[buffer(15)]], constant uint& S [[buffer(16)]],
                               constant uint& chunk [[buffer(17)]],
                               uint gid [[threadgroup_position_in_grid]], uint lane [[thread_position_in_threadgroup]]) {
  uint hg = gid / S; uint sp = gid % S;
  uint group = nHeads / nKv; uint kvh = hg / group; uint qb = hg*hd; uint rowN = nKv*hd;
  device const char* Kbase = KC + ko + (ulong)kvh*hd;
  device const char* Vbase = VC + vo + (ulong)kvh*hd;
  uint t0 = sp*chunk; uint t1 = min(pos+1u, t0+chunk);
  float m=-INFINITY, l=0.0f; float a0=0,a1=0,a2=0,a3=0;
  for(uint t=t0;t<t1;t++){
    device const char* kk = Kbase + (ulong)t*rowN;
    float ks = KCS[kso + (ulong)t*nKv + kvh];
    float s = (float(Q[qb+lane])*float(kk[lane]) + float(Q[qb+lane+32u])*float(kk[lane+32u])
             + float(Q[qb+lane+64u])*float(kk[lane+64u]) + float(Q[qb+lane+96u])*float(kk[lane+96u])) * ks;
    s = simd_sum(s)*scale;
    float mn = max(m,s); float eo = exp(m-mn), en = exp(s-mn); l = l*eo + en;
    device const char* vv = Vbase + (ulong)t*rowN;
    float vs = VCS[vso + (ulong)t*nKv + kvh] * en;
    a0=a0*eo+vs*float(vv[lane]); a1=a1*eo+vs*float(vv[lane+32u]);
    a2=a2*eo+vs*float(vv[lane+64u]); a3=a3*eo+vs*float(vv[lane+96u]);
    m=mn;
  }
  device float* P = PART + (ulong)(hg*S+sp)*hd;
  P[lane]=a0; P[lane+32u]=a1; P[lane+64u]=a2; P[lane+96u]=a3;
  if(lane==0u){ PML[(hg*S+sp)*2u]=m; PML[(hg*S+sp)*2u+1u]=l; }
}

kernel void attention_batch_i8(device const half* Q [[buffer(0)]], device const char* KC [[buffer(1)]],
                               device const char* VC [[buffer(2)]], device const float* KCS [[buffer(3)]],
                               device const float* VCS [[buffer(4)]], device half* OUT [[buffer(5)]],
                               constant uint& nHeads [[buffer(6)]], constant uint& nKv [[buffer(7)]],
                               constant uint& hd [[buffer(8)]], constant uint& p0 [[buffer(9)]],
                               constant float& scale [[buffer(10)]], constant ulong& ko [[buffer(11)]],
                               constant ulong& vo [[buffer(12)]], constant ulong& kso [[buffer(13)]],
                               constant ulong& vso [[buffer(14)]],
                               uint hg [[threadgroup_position_in_grid]], uint lane [[thread_position_in_threadgroup]]) {
  uint i = hg / nHeads; uint h = hg % nHeads;
  uint group = nHeads/nKv; uint kvh = h/group; uint pos=p0+i;
  uint qb = i*(nHeads*hd) + h*hd; uint rowN = nKv*hd;
  device const char* Kbase = KC + ko + (ulong)kvh*hd;
  device const char* Vbase = VC + vo + (ulong)kvh*hd;
  float m=-INFINITY, l=0.0f; float a0=0,a1=0,a2=0,a3=0;
  for(uint t=0;t<=pos;t++){
    device const char* kk=Kbase+(ulong)t*rowN;
    float ks = KCS[kso + (ulong)t*nKv + kvh];
    float s=(float(Q[qb+lane])*float(kk[lane]) + float(Q[qb+lane+32u])*float(kk[lane+32u])
           + float(Q[qb+lane+64u])*float(kk[lane+64u]) + float(Q[qb+lane+96u])*float(kk[lane+96u])) * ks;
    s=simd_sum(s)*scale; float mn=max(m,s); float eo=exp(m-mn), en=exp(s-mn); l=l*eo+en;
    device const char* vv=Vbase+(ulong)t*rowN;
    float vs = VCS[vso + (ulong)t*nKv + kvh] * en;
    a0=a0*eo+vs*float(vv[lane]); a1=a1*eo+vs*float(vv[lane+32u]);
    a2=a2*eo+vs*float(vv[lane+64u]); a3=a3*eo+vs*float(vv[lane+96u]);
    m=mn;
  }
  float inv=1.0f/l;
  OUT[qb+lane]=half(a0*inv); OUT[qb+lane+32u]=half(a1*inv);
  OUT[qb+lane+64u]=half(a2*inv); OUT[qb+lane+96u]=half(a3*inv);
}
)MSL";

static int HID = 1536, NL = 28, NH = 12, NKV = 2, HD = 128, INTER = 8960, VOCAB = 151936;
static const int MAXP = 512;
static const int KMAX = 8;     // максимум токенов в VERIFY (speculative)
static const uint SMAX = 16;   // максимум сплитов внимания по KV
static int SPLITS = 16;        // фактический максимум (--splits N; 1 ≈ старое поведение)
static int GEMM4 = 1;          // --gemm4 (по умолчанию) / --gemm2 для отката
static int KV_I8 = 0;          // --kv-int8 (квантизация KV-кэша в int8)
static int GROUP = 64;         // группа int4 (из config: group)
static float EPS = 1e-6f, THETA = 1e6f;
static const uint64_t NOBIAS = 0xFFFFFFFFFFFFFFFFull;

struct TInfo { uint64_t off; size_t nbytes; std::vector<int> shape; std::string dtype; };
static std::map<std::string,TInfo> g_man;
static uint64_t offOf(const std::string& n){ auto it=g_man.find(n); if(it==g_man.end()){ fprintf(stderr,"missing %s\n",n.c_str()); exit(1);} return it->second.off; }
static std::string dtypeOf(const std::string& n){ auto it=g_man.find(n); return it==g_man.end()? std::string():it->second.dtype; }

static uint32_t sample_logits(const _Float16* lg, int V, float temp, int topk, float topp, bool greedy){
  if(greedy || temp<=0.0f){ int bi=0; float bv=-1e30f; for(int i=0;i<V;i++){ float v=(float)lg[i]; if(v>bv){bv=v;bi=i;} } return bi; }
  std::vector<int> idx(V); for(int i=0;i<V;i++) idx[i]=i;
  int K = topk>0? std::min(topk,V): std::min(V,200);
  std::partial_sort(idx.begin(), idx.begin()+K, idx.end(), [&](int a,int b){ return (float)lg[a]>(float)lg[b]; });
  std::vector<float> p(K); float mx=(float)lg[idx[0]]; float sum=0;
  for(int i=0;i<K;i++){ float e=expf(((float)lg[idx[i]]-mx)/temp); p[i]=e; sum+=e; }
  for(int i=0;i<K;i++) p[i]/=sum;
  if(topp>0 && topp<1.0f){ float c=0; int cut=K; for(int i=0;i<K;i++){ c+=p[i]; if(c>=topp){cut=i+1;break;} }
    float s2=0; for(int i=0;i<cut;i++) s2+=p[i]; for(int i=0;i<cut;i++) p[i]/=s2; K=cut; }
  float r=(float)rand()/RAND_MAX, c=0;
  for(int i=0;i<K;i++){ c+=p[i]; if(r<=c) return idx[i]; }
  return idx[K-1];
}

int main(int argc, const char** argv){
  @autoreleasepool {
    setvbuf(stdout,NULL,_IONBF,0);
    std::vector<uint> prompt;
    int gen=0, ctx=2048; float temp=0.0f; int topk=0; float topp=1.0f; bool repl=false, bpre=false;
    std::string manName="manifest.json", binName="model_fp16.bin", cfgName="";
    for(int i=1;i<argc;i++){
      std::string a=argv[i];
      if(a=="--gen") gen=atoi(argv[++i]);
      else if(a=="--ctx") ctx=atoi(argv[++i]);
      else if(a=="--temp") temp=atof(argv[++i]);
      else if(a=="--topk") topk=atoi(argv[++i]);
      else if(a=="--topp") topp=atof(argv[++i]);
      else if(a=="--man") manName=argv[++i];
      else if(a=="--bin") binName=argv[++i];
      else if(a=="--cfg") cfgName=argv[++i];
      else if(a=="--splits") SPLITS=atoi(argv[++i]);
      else if(a=="--gemm4") GEMM4=1;
      else if(a=="--gemm2") GEMM4=0;
      else if(a=="--kv-int8") KV_I8=1;
      else if(a=="--repl") repl=true;
      else if(a=="--batchprefill") bpre=true;
      else prompt.push_back((uint)atoi(argv[i]));
    }
    if(prompt.empty()) prompt.push_back(9707);

    NSString* dir=[[[NSProcessInfo processInfo] environment][@"ENG_DIR"] stringByExpandingTildeInPath];
    if(!dir) dir=@".";
    NSString* manPath=[dir stringByAppendingPathComponent:[NSString stringWithUTF8String:manName.c_str()]];
    NSString* binPath=[dir stringByAppendingPathComponent:[NSString stringWithUTF8String:binName.c_str()]];
    NSData* manData=[NSData dataWithContentsOfFile:manPath];
    if(!manData){ fprintf(stderr,"no manifest %s\n",[manPath UTF8String]); return 1; }
    NSArray* arr=[NSJSONSerialization JSONObjectWithData:manData options:0 error:nil];
    for(NSDictionary* d in arr){
      TInfo t; t.off=[d[@"offset"] unsignedLongLongValue]; t.nbytes=[d[@"nbytes"] unsignedLongValue];
      for(NSNumber* s in d[@"shape"]) t.shape.push_back([s intValue]);
      t.dtype=std::string([d[@"dtype"] UTF8String]); g_man[[d[@"name"] UTF8String]]=t;
    }
    if(!cfgName.empty()){
      NSString* cp=[dir stringByAppendingPathComponent:[NSString stringWithUTF8String:cfgName.c_str()]];
      NSData* cd=[NSData dataWithContentsOfFile:cp];
      if(!cd){ fprintf(stderr,"no cfg %s\n",[cp UTF8String]); return 1; }
      NSDictionary* c=[NSJSONSerialization JSONObjectWithData:cd options:0 error:nil];
      auto gi=[&](NSString* k,int def){ id v=c[k]; return v? [v intValue]:def; };
      HID=gi(@"hidden",HID); NL=gi(@"layers",NL); NH=gi(@"heads",NH); NKV=gi(@"kv",NKV);
      HD=gi(@"head_dim",HD); INTER=gi(@"inter",INTER); VOCAB=gi(@"vocab",VOCAB);
      id e=c[@"eps"]; if(e) EPS=[e floatValue];
      id th=c[@"theta"]; if(th) THETA=[th floatValue];
      GROUP=gi(@"group",GROUP);
      printf("CONFIG hidden=%d layers=%d heads=%d kv=%d hd=%d inter=%d vocab=%d group=%d\n",HID,NL,NH,NKV,HD,INTER,VOCAB,GROUP);
    }
    if(HD!=128){ fprintf(stderr,"only head_dim=128 supported (got %d)\n",HD); return 1; }
    id<MTLDevice> dev=MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> q=[dev newCommandQueue];
    printf("DEVICE %s ctx=%d\n",[[dev name] UTF8String],ctx);

    auto t0=std::chrono::high_resolution_clock::now();
    int fd=open([binPath fileSystemRepresentation],O_RDONLY); if(fd<0){fprintf(stderr,"no bin %s\n",[binPath UTF8String]);return 1;}
    struct stat st; fstat(fd,&st); size_t fsz=st.st_size, ps=sysconf(_SC_PAGESIZE), mlen=(fsz+ps-1)/ps*ps;
    void* mp=mmap(NULL,mlen,PROT_READ,MAP_PRIVATE,fd,0);
    id<MTLBuffer> sharedW=[dev newBufferWithBytesNoCopy:mp length:mlen options:MTLResourceStorageModeShared deallocator:nil];
    id<MTLBuffer> W=[dev newBufferWithLength:mlen options:MTLResourceStorageModePrivate];
    { id<MTLCommandBuffer> cb=[q commandBuffer]; id<MTLBlitCommandEncoder> b=[cb blitCommandEncoder];
      [b copyFromBuffer:sharedW sourceOffset:0 toBuffer:W destinationOffset:0 size:mlen]; [b endEncoding]; [cb commit]; [cb waitUntilCompleted]; }
    auto t1=std::chrono::high_resolution_clock::now();
    printf("weights loaded %.3f GB in %.2f s\n", mlen/1e9, std::chrono::duration<double>(t1-t0).count());

    NSError* err=nil;
    id<MTLLibrary> lib=[dev newLibraryWithSource:[NSString stringWithUTF8String:MSL] options:nil error:&err];
    if(!lib){ fprintf(stderr,"MSL: %s\n",[[err description] UTF8String]); return 1; }
    auto P=[&](NSString* n)->id<MTLComputePipelineState>{ NSError* e2=nil; id<MTLFunction> f=[lib newFunctionWithName:n];
      id<MTLComputePipelineState> ps=[dev newComputePipelineStateWithFunction:f error:&e2];
      if(!ps) fprintf(stderr,"pso %s: %s\n",[n UTF8String],[[e2 description] UTF8String]); return ps; };
    id<MTLComputePipelineState> pEmbed=P(@"embed"), pEmbedI8=P(@"embed_i8"), pRms=P(@"rmsnorm"),
      pGemv=P(@"gemv"), pGemvI8=P(@"gemv_i8"), pRope=P(@"rope"), pKv=P(@"kv_store"),
      pAttn=P(@"attention"), pSilu=P(@"silu_mul"), pAdd=P(@"vadd"),
      pEmbedB=P(@"embed_batch_i8"), pRmsB=P(@"rmsnorm_batch"), pGemm=P(@"gemm_i8"),
      pRopeB=P(@"rope_batch"), pKvB=P(@"kv_store_batch"), pAttnB=P(@"attention_batch"),
      pEmbedI4=P(@"embed_i4"), pGemvI4=P(@"gemv_i4"), pEmbedBI4=P(@"embed_batch_i4"), pGemmI4=P(@"gemm_i4"),
      pAttnS=P(@"attention_split"), pAttnC=P(@"attention_combine"), pGemm4=P(@"gemm_i8_4"), pGemmI4x4=P(@"gemm_i4_4"),
      pKvI8=P(@"kv_store_i8"), pKvBI8=P(@"kv_store_batch_i8"), pAttnSI8=P(@"attention_split_i8"), pAttnBI8=P(@"attention_batch_i8");

    auto mk=[&](size_t bytes){ id<MTLBuffer> b=[dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate]; if(!b){fprintf(stderr,"alloc %zu\n",bytes);exit(1);} return b; };
    auto hb=[&](int n){ return mk((size_t)n*2); };
    id<MTLBuffer> x=hb(HID), xb=hb(HID), qb=hb(NH*HD), kb=hb(NKV*HD), vb=hb(NKV*HD),
                  attn=hb(NH*HD), tmp=hb(HID), gate=hb(INTER), up=hb(INTER);
    id<MTLBuffer> attnP=mk((size_t)NH*SMAX*HD*4), attnML=mk((size_t)NH*SMAX*2*4);
    size_t kvbytes=(size_t)NL*ctx*NKV*HD*(KV_I8?1:2);
    id<MTLBuffer> KC=mk(kvbytes), VC=mk(kvbytes);
    size_t kvsbytes=KV_I8 ? (size_t)NL*ctx*NKV*sizeof(float) : 4;
    id<MTLBuffer> KCS=mk(kvsbytes), VCS=mk(kvsbytes);
    id<MTLBuffer> logits=[dev newBufferWithLength:(size_t)VOCAB*2 options:MTLResourceStorageModeShared];
    id<MTLBuffer> logitsK=[dev newBufferWithLength:(size_t)KMAX*VOCAB*2 options:MTLResourceStorageModeShared];
    // batched prefill buffers
    id<MTLBuffer> Xp=mk((size_t)MAXP*HID*2), XBp=mk((size_t)MAXP*HID*2), Qp=mk((size_t)MAXP*NH*HD*2),
                  Kp=mk((size_t)MAXP*NKV*HD*2), Vp=mk((size_t)MAXP*NKV*HD*2),
                  ATTp=mk((size_t)MAXP*NH*HD*2), TMPp=mk((size_t)MAXP*HID*2),
                  GATEp=mk((size_t)MAXP*INTER*2), UPp=mk((size_t)MAXP*INTER*2);

    std::string embedName="model.embed_tokens.weight", finalName="model.norm.weight";
    std::string logitsName = (g_man.find("lm_head.weight")!=g_man.end())? "lm_head.weight" : embedName;
    if(logitsName!="model.embed_tokens.weight") printf("using lm_head for logits\n");
    float invf[64]; for(int d=0;d<64;d++) invf[d]=expf(-logf(THETA)*(2.0f*d)/HD);
    float scale=1.0f/sqrtf((float)HD);
    const uint RP=8;

    auto linear=[&](id<MTLComputeCommandEncoder> e, const std::string& name, id<MTLBuffer> X, id<MTLBuffer> Y,
                    uint rows, uint cols, const std::string& bias,
                    NSUInteger xoff=0, NSUInteger yoff=0){
      uint64_t wo=offOf(name); std::string dt=dtypeOf(name);
      uint64_t bo=NOBIAS; if(!bias.empty()){ auto it=g_man.find(bias); if(it!=g_man.end()) bo=it->second.off; }
      uint n4=cols/4; uint rp=RP;
      if(dt=="int8"){
        uint64_t so=offOf(name+".scale");
        [e setComputePipelineState:pGemvI8];
        [e setBuffer:W offset:0 atIndex:0]; [e setBuffer:X offset:xoff atIndex:1]; [e setBuffer:Y offset:yoff atIndex:2];
        uint64_t w=wo,s=so,b=bo;
        [e setBytes:&w length:8 atIndex:3]; [e setBytes:&s length:8 atIndex:4];
        [e setBytes:&n4 length:4 atIndex:5]; [e setBytes:&rp length:4 atIndex:6]; [e setBytes:&b length:8 atIndex:7];
      } else if(dt=="int4"){
        uint64_t so=offOf(name+".scale");
        [e setComputePipelineState:pGemvI4];
        [e setBuffer:W offset:0 atIndex:0]; [e setBuffer:X offset:xoff atIndex:1]; [e setBuffer:Y offset:yoff atIndex:2];
        uint64_t w=wo,s=so,b=bo; uint C=cols; uint G=(uint)GROUP;
        [e setBytes:&w length:8 atIndex:3]; [e setBytes:&s length:8 atIndex:4];
        [e setBytes:&C length:4 atIndex:5]; [e setBytes:&rp length:4 atIndex:6]; [e setBytes:&b length:8 atIndex:7];
        [e setBytes:&G length:4 atIndex:8];
      } else {
        [e setComputePipelineState:pGemv];
        [e setBuffer:W offset:0 atIndex:0]; [e setBuffer:X offset:xoff atIndex:1]; [e setBuffer:Y offset:yoff atIndex:2];
        uint64_t w=wo,b=bo;
        [e setBytes:&w length:8 atIndex:3]; [e setBytes:&n4 length:4 atIndex:4];
        [e setBytes:&rp length:4 atIndex:5]; [e setBytes:&b length:8 atIndex:6];
      }
      [e dispatchThreadgroups:MTLSizeMake(rows/rp,1,1) threadsPerThreadgroup:MTLSizeMake(32*rp,1,1)];
    };

    auto forward=[&](uint token, uint pos, bool wantLogits){
      float cs[128]; for(int d=0;d<64;d++){ float a=pos*invf[d]; cs[d]=cosf(a); cs[64+d]=sinf(a); }
      id<MTLCommandBuffer> cb=[q commandBuffer]; id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder];
      { std::string dt=dtypeOf(embedName);
        if(dt=="int8"){ uint64_t o=offOf(embedName), so=offOf(embedName+".scale"); uint N=HID, tok=token;
          [e setComputePipelineState:pEmbedI8]; [e setBuffer:W offset:0 atIndex:0]; [e setBuffer:x offset:0 atIndex:1];
          [e setBytes:&o length:8 atIndex:2]; [e setBytes:&so length:8 atIndex:3]; [e setBytes:&N length:4 atIndex:4]; [e setBytes:&tok length:4 atIndex:5];
          [e dispatchThreads:MTLSizeMake(HID,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        } else if(dt=="int4"){ uint64_t o=offOf(embedName), so=offOf(embedName+".scale"); uint N=HID, tok=token, G=(uint)GROUP;
          [e setComputePipelineState:pEmbedI4]; [e setBuffer:W offset:0 atIndex:0]; [e setBuffer:x offset:0 atIndex:1];
          [e setBytes:&o length:8 atIndex:2]; [e setBytes:&so length:8 atIndex:3]; [e setBytes:&N length:4 atIndex:4]; [e setBytes:&tok length:4 atIndex:5]; [e setBytes:&G length:4 atIndex:6];
          [e dispatchThreads:MTLSizeMake(HID,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        } else { uint64_t o=offOf(embedName); uint N=HID, tok=token;
          [e setComputePipelineState:pEmbed]; [e setBuffer:W offset:0 atIndex:0]; [e setBuffer:x offset:0 atIndex:1];
          [e setBytes:&o length:8 atIndex:2]; [e setBytes:&N length:4 atIndex:3]; [e setBytes:&tok length:4 atIndex:4];
          [e dispatchThreads:MTLSizeMake(HID,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; } }
      for(int l=0;l<NL;l++){
        std::string p="model.layers."+std::to_string(l)+".";
        // rmsnorm
        { uint64_t o=offOf(p+"input_layernorm.weight"); uint N=HID; float eps=EPS;
          [e setComputePipelineState:pRms]; [e setBuffer:x offset:0 atIndex:0]; [e setBuffer:W offset:0 atIndex:1];
          [e setBuffer:xb offset:0 atIndex:2]; [e setBytes:&o length:8 atIndex:3]; [e setBytes:&N length:4 atIndex:4]; [e setBytes:&eps length:4 atIndex:5];
          [e dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; }
        linear(e,p+"self_attn.q_proj.weight", xb,qb,NH*HD,HID, p+"self_attn.q_proj.bias");
        linear(e,p+"self_attn.k_proj.weight", xb,kb,NKV*HD,HID, p+"self_attn.k_proj.bias");
        linear(e,p+"self_attn.v_proj.weight", xb,vb,NKV*HD,HID, p+"self_attn.v_proj.bias");
        if(g_man.find(p+"self_attn.q_norm.weight")!=g_man.end()){
          uint64_t qo=offOf(p+"self_attn.q_norm.weight"), ko=offOf(p+"self_attn.k_norm.weight"); uint N=HD; float eps=EPS;
          [e setComputePipelineState:pRmsB]; [e setBuffer:qb offset:0 atIndex:0]; [e setBuffer:W offset:0 atIndex:1]; [e setBuffer:qb offset:0 atIndex:2];
          [e setBytes:&qo length:8 atIndex:3]; [e setBytes:&N length:4 atIndex:4]; [e setBytes:&eps length:4 atIndex:5];
          [e dispatchThreadgroups:MTLSizeMake(NH,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
          [e setComputePipelineState:pRmsB]; [e setBuffer:kb offset:0 atIndex:0]; [e setBuffer:W offset:0 atIndex:1]; [e setBuffer:kb offset:0 atIndex:2];
          [e setBytes:&ko length:8 atIndex:3]; [e setBytes:&N length:4 atIndex:4]; [e setBytes:&eps length:4 atIndex:5];
          [e dispatchThreadgroups:MTLSizeMake(NKV,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        }
        { uint nh=NH, hd=HD; [e setComputePipelineState:pRope]; [e setBuffer:qb offset:0 atIndex:0];
          [e setBytes:cs length:sizeof(cs) atIndex:1]; [e setBytes:&nh length:4 atIndex:2]; [e setBytes:&hd length:4 atIndex:3];
          [e dispatchThreads:MTLSizeMake(NH*(HD/2),1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; }
        { uint nh=NKV, hd=HD; [e setComputePipelineState:pRope]; [e setBuffer:kb offset:0 atIndex:0];
          [e setBytes:cs length:sizeof(cs) atIndex:1]; [e setBytes:&nh length:4 atIndex:2]; [e setBytes:&hd length:4 atIndex:3];
          [e dispatchThreads:MTLSizeMake(NKV*(HD/2),1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; }
        if(KV_I8){
          uint64_t ko=(uint64_t)l*ctx*NKV*HD, vo=(uint64_t)l*ctx*NKV*HD;
          uint64_t kso=(uint64_t)l*ctx*NKV, vso=(uint64_t)l*ctx*NKV;
          uint pp=pos, nkv=NKV, hd=HD;
          [e setComputePipelineState:pKvI8]; [e setBuffer:kb offset:0 atIndex:0]; [e setBuffer:vb offset:0 atIndex:1];
          [e setBuffer:KC offset:0 atIndex:2]; [e setBuffer:VC offset:0 atIndex:3];
          [e setBuffer:KCS offset:0 atIndex:4]; [e setBuffer:VCS offset:0 atIndex:5];
          [e setBytes:&ko length:8 atIndex:6]; [e setBytes:&vo length:8 atIndex:7];
          [e setBytes:&kso length:8 atIndex:8]; [e setBytes:&vso length:8 atIndex:9];
          [e setBytes:&pp length:4 atIndex:10]; [e setBytes:&nkv length:4 atIndex:11]; [e setBytes:&hd length:4 atIndex:12];
          [e dispatchThreadgroups:MTLSizeMake(NKV,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
          uint nh=NH; float sc=scale;
          uint S = (pp+1u + 255u)/256u; if(S<1u)S=1u; if(S>(uint)SPLITS)S=(uint)SPLITS; uint chunk=(pp+1u + S - 1u)/S;
          [e setComputePipelineState:pAttnSI8]; [e setBuffer:qb offset:0 atIndex:0]; [e setBuffer:KC offset:0 atIndex:1];
          [e setBuffer:VC offset:0 atIndex:2]; [e setBuffer:KCS offset:0 atIndex:3]; [e setBuffer:VCS offset:0 atIndex:4];
          [e setBuffer:attnP offset:0 atIndex:5]; [e setBuffer:attnML offset:0 atIndex:6];
          [e setBytes:&nh length:4 atIndex:7]; [e setBytes:&nkv length:4 atIndex:8]; [e setBytes:&hd length:4 atIndex:9];
          [e setBytes:&pp length:4 atIndex:10]; [e setBytes:&sc length:4 atIndex:11];
          [e setBytes:&ko length:8 atIndex:12]; [e setBytes:&vo length:8 atIndex:13];
          [e setBytes:&kso length:8 atIndex:14]; [e setBytes:&vso length:8 atIndex:15];
          [e setBytes:&S length:4 atIndex:16]; [e setBytes:&chunk length:4 atIndex:17];
          [e dispatchThreadgroups:MTLSizeMake(NH*S,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
          [e setComputePipelineState:pAttnC]; [e setBuffer:attnP offset:0 atIndex:0]; [e setBuffer:attnML offset:0 atIndex:1];
          [e setBuffer:attn offset:0 atIndex:2]; [e setBytes:&hd length:4 atIndex:3]; [e setBytes:&S length:4 atIndex:4];
          [e dispatchThreadgroups:MTLSizeMake(NH,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        } else {
          { uint64_t ko=(uint64_t)l*ctx*NKV*HD*2, vo=(uint64_t)l*ctx*NKV*HD*2, N=NKV*HD; uint pp=pos;
            [e setComputePipelineState:pKv]; [e setBuffer:kb offset:0 atIndex:0]; [e setBuffer:vb offset:0 atIndex:1];
            [e setBuffer:KC offset:0 atIndex:2]; [e setBuffer:VC offset:0 atIndex:3];
            [e setBytes:&ko length:8 atIndex:4]; [e setBytes:&vo length:8 atIndex:5]; [e setBytes:&pp length:4 atIndex:6]; [e setBytes:&N length:4 atIndex:7];
            [e dispatchThreads:MTLSizeMake(N,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; }
          { uint64_t ko=(uint64_t)l*ctx*NKV*HD*2, vo=(uint64_t)l*ctx*NKV*HD*2; uint nh=NH,nkv=NKV,hd=HD,pp=pos; float sc=scale;
            uint S = (pp+1u + 255u)/256u; if(S<1u)S=1u; if(S>(uint)SPLITS)S=(uint)SPLITS; uint chunk=(pp+1u + S - 1u)/S;
            [e setComputePipelineState:pAttnS]; [e setBuffer:qb offset:0 atIndex:0]; [e setBuffer:KC offset:0 atIndex:1];
            [e setBuffer:VC offset:0 atIndex:2]; [e setBuffer:attnP offset:0 atIndex:3]; [e setBuffer:attnML offset:0 atIndex:4];
            [e setBytes:&nh length:4 atIndex:5]; [e setBytes:&nkv length:4 atIndex:6]; [e setBytes:&hd length:4 atIndex:7];
            [e setBytes:&pp length:4 atIndex:8]; [e setBytes:&sc length:4 atIndex:9]; [e setBytes:&ko length:8 atIndex:10]; [e setBytes:&vo length:8 atIndex:11];
            [e setBytes:&S length:4 atIndex:12]; [e setBytes:&chunk length:4 atIndex:13];
            [e dispatchThreadgroups:MTLSizeMake(NH*S,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            [e setComputePipelineState:pAttnC]; [e setBuffer:attnP offset:0 atIndex:0]; [e setBuffer:attnML offset:0 atIndex:1];
            [e setBuffer:attn offset:0 atIndex:2]; [e setBytes:&hd length:4 atIndex:3]; [e setBytes:&S length:4 atIndex:4];
            [e dispatchThreadgroups:MTLSizeMake(NH,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)]; }
        }
        linear(e,p+"self_attn.o_proj.weight", attn,tmp,HID,NH*HD, "");
        { uint N=HID; [e setComputePipelineState:pAdd]; [e setBuffer:x offset:0 atIndex:0]; [e setBuffer:tmp offset:0 atIndex:1];
          [e setBytes:&N length:4 atIndex:2]; [e dispatchThreads:MTLSizeMake(HID,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; }
        { uint64_t o=offOf(p+"post_attention_layernorm.weight"); uint N=HID; float eps=EPS;
          [e setComputePipelineState:pRms]; [e setBuffer:x offset:0 atIndex:0]; [e setBuffer:W offset:0 atIndex:1];
          [e setBuffer:xb offset:0 atIndex:2]; [e setBytes:&o length:8 atIndex:3]; [e setBytes:&N length:4 atIndex:4]; [e setBytes:&eps length:4 atIndex:5];
          [e dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; }
        linear(e,p+"mlp.gate_proj.weight", xb,gate,INTER,HID, "");
        linear(e,p+"mlp.up_proj.weight", xb,up,INTER,HID, "");
        { uint N=INTER; [e setComputePipelineState:pSilu]; [e setBuffer:gate offset:0 atIndex:0]; [e setBuffer:up offset:0 atIndex:1];
          [e setBytes:&N length:4 atIndex:2]; [e dispatchThreads:MTLSizeMake(INTER,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; }
        linear(e,p+"mlp.down_proj.weight", gate,tmp,HID,INTER, "");
        { uint N=HID; [e setComputePipelineState:pAdd]; [e setBuffer:x offset:0 atIndex:0]; [e setBuffer:tmp offset:0 atIndex:1];
          [e setBytes:&N length:4 atIndex:2]; [e dispatchThreads:MTLSizeMake(HID,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; }
      }
      { uint64_t o=offOf(finalName); uint N=HID; float eps=EPS;
        [e setComputePipelineState:pRms]; [e setBuffer:x offset:0 atIndex:0]; [e setBuffer:W offset:0 atIndex:1];
        [e setBuffer:xb offset:0 atIndex:2]; [e setBytes:&o length:8 atIndex:3]; [e setBytes:&N length:4 atIndex:4]; [e setBytes:&eps length:4 atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; }
      if(wantLogits) linear(e,logitsName, xb,logits,VOCAB,HID, "");
      [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
    };

    auto prefillBatch=[&](const std::vector<uint>& toks, uint p0, bool verify=false)->bool{
      std::string edt=dtypeOf(embedName);
      if(edt!="int8" && edt!="int4") return false;
      uint P=(uint)toks.size(); if(P==0 || P>(uint)MAXP) return false;
      id<MTLCommandBuffer> cb=[q commandBuffer]; id<MTLComputeCommandEncoder> e=[cb computeCommandEncoder];
      if(edt=="int4"){ uint64_t o=offOf(embedName), so=offOf(embedName+".scale"); uint N=HID, Pn=P, G=(uint)GROUP;
        [e setComputePipelineState:pEmbedBI4]; [e setBuffer:W offset:0 atIndex:0]; [e setBuffer:Xp offset:0 atIndex:1];
        [e setBytes:&o length:8 atIndex:2]; [e setBytes:&so length:8 atIndex:3];
        [e setBytes:&N length:4 atIndex:4]; [e setBytes:&Pn length:4 atIndex:5]; [e setBytes:toks.data() length:(NSUInteger)P*4 atIndex:6]; [e setBytes:&G length:4 atIndex:7];
        [e dispatchThreads:MTLSizeMake((NSUInteger)P*HID,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; }
      else { uint64_t o=offOf(embedName), so=offOf(embedName+".scale"); uint N=HID, Pn=P;
        [e setComputePipelineState:pEmbedB]; [e setBuffer:W offset:0 atIndex:0]; [e setBuffer:Xp offset:0 atIndex:1];
        [e setBytes:&o length:8 atIndex:2]; [e setBytes:&so length:8 atIndex:3];
        [e setBytes:&N length:4 atIndex:4]; [e setBytes:&Pn length:4 atIndex:5]; [e setBytes:toks.data() length:(NSUInteger)P*4 atIndex:6];
        [e dispatchThreads:MTLSizeMake((NSUInteger)P*HID,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; }
      auto gemm=[&](const std::string& name, id<MTLBuffer> X, id<MTLBuffer> Y, uint R, uint C, const std::string& bias){
        uint64_t wo=offOf(name), so=offOf(name+".scale"); uint64_t bo=NOBIAS;
        if(!bias.empty()){ auto it=g_man.find(bias); if(it!=g_man.end()) bo=it->second.off; }
        uint Pn=P; std::string gdt=dtypeOf(name);
        bool use4 = (GEMM4 != 0);
        if(gdt=="int4"){
          uint G=(uint)GROUP;
          [e setComputePipelineState:(use4 ? pGemmI4x4 : pGemmI4)]; [e setBuffer:W offset:0 atIndex:0]; [e setBuffer:X offset:0 atIndex:1]; [e setBuffer:Y offset:0 atIndex:2];
          [e setBytes:&wo length:8 atIndex:3]; [e setBytes:&so length:8 atIndex:4]; [e setBytes:&bo length:8 atIndex:5];
          [e setBytes:&Pn length:4 atIndex:6]; [e setBytes:&R length:4 atIndex:7]; [e setBytes:&C length:4 atIndex:8]; [e setBytes:&G length:4 atIndex:9];
        } else {
          [e setComputePipelineState:(use4 ? pGemm4 : pGemm)]; [e setBuffer:W offset:0 atIndex:0]; [e setBuffer:X offset:0 atIndex:1]; [e setBuffer:Y offset:0 atIndex:2];
          [e setBytes:&wo length:8 atIndex:3]; [e setBytes:&so length:8 atIndex:4]; [e setBytes:&bo length:8 atIndex:5];
          [e setBytes:&Pn length:4 atIndex:6]; [e setBytes:&R length:4 atIndex:7]; [e setBytes:&C length:4 atIndex:8];
        }
        uint tpx = use4 ? 8u : 16u;
        [e dispatchThreadgroups:MTLSizeMake((P+31)/32,(R+31)/32,1) threadsPerThreadgroup:MTLSizeMake(tpx,tpx,1)];
      };
      for(int l=0;l<NL;l++){
        std::string pp="model.layers."+std::to_string(l)+".";
        { uint64_t o=offOf(pp+"input_layernorm.weight"); uint N=HID; float eps=EPS;
          [e setComputePipelineState:pRmsB]; [e setBuffer:Xp offset:0 atIndex:0]; [e setBuffer:W offset:0 atIndex:1]; [e setBuffer:XBp offset:0 atIndex:2];
          [e setBytes:&o length:8 atIndex:3]; [e setBytes:&N length:4 atIndex:4]; [e setBytes:&eps length:4 atIndex:5];
          [e dispatchThreadgroups:MTLSizeMake(P,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; }
        gemm(pp+"self_attn.q_proj.weight", XBp, Qp, NH*HD, HID, pp+"self_attn.q_proj.bias");
        gemm(pp+"self_attn.k_proj.weight", XBp, Kp, NKV*HD, HID, pp+"self_attn.k_proj.bias");
        gemm(pp+"self_attn.v_proj.weight", XBp, Vp, NKV*HD, HID, pp+"self_attn.v_proj.bias");
        if(g_man.find(pp+"self_attn.q_norm.weight")!=g_man.end()){
          uint64_t qo=offOf(pp+"self_attn.q_norm.weight"), ko=offOf(pp+"self_attn.k_norm.weight"); uint N=HD; float eps=EPS;
          [e setComputePipelineState:pRmsB]; [e setBuffer:Qp offset:0 atIndex:0]; [e setBuffer:W offset:0 atIndex:1]; [e setBuffer:Qp offset:0 atIndex:2];
          [e setBytes:&qo length:8 atIndex:3]; [e setBytes:&N length:4 atIndex:4]; [e setBytes:&eps length:4 atIndex:5];
          [e dispatchThreadgroups:MTLSizeMake((NSUInteger)P*NH,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
          [e setComputePipelineState:pRmsB]; [e setBuffer:Kp offset:0 atIndex:0]; [e setBuffer:W offset:0 atIndex:1]; [e setBuffer:Kp offset:0 atIndex:2];
          [e setBytes:&ko length:8 atIndex:3]; [e setBytes:&N length:4 atIndex:4]; [e setBytes:&eps length:4 atIndex:5];
          [e dispatchThreadgroups:MTLSizeMake((NSUInteger)P*NKV,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)];
        }
        { uint nh=NH, hd=HD, q0=p0;
          [e setComputePipelineState:pRopeB]; [e setBuffer:Qp offset:0 atIndex:0]; [e setBytes:invf length:sizeof(invf) atIndex:1];
          [e setBytes:&nh length:4 atIndex:2]; [e setBytes:&hd length:4 atIndex:3]; [e setBytes:&q0 length:4 atIndex:4];
          [e dispatchThreads:MTLSizeMake((NSUInteger)P*NH*(HD/2),1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; }
        { uint nh=NKV, hd=HD, q0=p0;
          [e setComputePipelineState:pRopeB]; [e setBuffer:Kp offset:0 atIndex:0]; [e setBytes:invf length:sizeof(invf) atIndex:1];
          [e setBytes:&nh length:4 atIndex:2]; [e setBytes:&hd length:4 atIndex:3]; [e setBytes:&q0 length:4 atIndex:4];
          [e dispatchThreads:MTLSizeMake((NSUInteger)P*NKV*(HD/2),1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; }
        if(KV_I8){
          uint64_t ko=(uint64_t)l*ctx*NKV*HD, vo=(uint64_t)l*ctx*NKV*HD;
          uint64_t kso=(uint64_t)l*ctx*NKV, vso=(uint64_t)l*ctx*NKV;
          uint q0=p0, nkv=NKV, hd=HD, nh=NH; float sc=scale;
          [e setComputePipelineState:pKvBI8]; [e setBuffer:Kp offset:0 atIndex:0]; [e setBuffer:Vp offset:0 atIndex:1];
          [e setBuffer:KC offset:0 atIndex:2]; [e setBuffer:VC offset:0 atIndex:3];
          [e setBuffer:KCS offset:0 atIndex:4]; [e setBuffer:VCS offset:0 atIndex:5];
          [e setBytes:&ko length:8 atIndex:6]; [e setBytes:&vo length:8 atIndex:7];
          [e setBytes:&kso length:8 atIndex:8]; [e setBytes:&vso length:8 atIndex:9];
          [e setBytes:&q0 length:4 atIndex:10]; [e setBytes:&nkv length:4 atIndex:11]; [e setBytes:&hd length:4 atIndex:12];
          [e dispatchThreadgroups:MTLSizeMake((NSUInteger)P*NKV,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
          [e setComputePipelineState:pAttnBI8]; [e setBuffer:Qp offset:0 atIndex:0]; [e setBuffer:KC offset:0 atIndex:1];
          [e setBuffer:VC offset:0 atIndex:2]; [e setBuffer:KCS offset:0 atIndex:3]; [e setBuffer:VCS offset:0 atIndex:4];
          [e setBuffer:ATTp offset:0 atIndex:5];
          [e setBytes:&nh length:4 atIndex:6]; [e setBytes:&nkv length:4 atIndex:7]; [e setBytes:&hd length:4 atIndex:8];
          [e setBytes:&q0 length:4 atIndex:9]; [e setBytes:&sc length:4 atIndex:10];
          [e setBytes:&ko length:8 atIndex:11]; [e setBytes:&vo length:8 atIndex:12];
          [e setBytes:&kso length:8 atIndex:13]; [e setBytes:&vso length:8 atIndex:14];
          [e dispatchThreadgroups:MTLSizeMake((NSUInteger)P*NH,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        } else {
          { uint64_t ko=(uint64_t)l*ctx*NKV*HD*2, vo=(uint64_t)l*ctx*NKV*HD*2; uint q0=p0, N=NKV*HD, Pn=P;
            [e setComputePipelineState:pKvB]; [e setBuffer:Kp offset:0 atIndex:0]; [e setBuffer:Vp offset:0 atIndex:1];
            [e setBuffer:KC offset:0 atIndex:2]; [e setBuffer:VC offset:0 atIndex:3];
            [e setBytes:&ko length:8 atIndex:4]; [e setBytes:&vo length:8 atIndex:5]; [e setBytes:&q0 length:4 atIndex:6];
            [e setBytes:&N length:4 atIndex:7]; [e setBytes:&Pn length:4 atIndex:8];
            [e dispatchThreads:MTLSizeMake((NSUInteger)P*N,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; }
          { uint64_t ko=(uint64_t)l*ctx*NKV*HD*2, vo=(uint64_t)l*ctx*NKV*HD*2; uint nh=NH,nkv=NKV,hd=HD,q0=p0; float sc=scale;
            [e setComputePipelineState:pAttnB]; [e setBuffer:Qp offset:0 atIndex:0]; [e setBuffer:KC offset:0 atIndex:1];
            [e setBuffer:VC offset:0 atIndex:2]; [e setBuffer:ATTp offset:0 atIndex:3];
            [e setBytes:&nh length:4 atIndex:4]; [e setBytes:&nkv length:4 atIndex:5]; [e setBytes:&hd length:4 atIndex:6];
            [e setBytes:&q0 length:4 atIndex:7]; [e setBytes:&sc length:4 atIndex:8]; [e setBytes:&ko length:8 atIndex:9]; [e setBytes:&vo length:8 atIndex:10];
            [e dispatchThreadgroups:MTLSizeMake((NSUInteger)P*NH,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)]; }
        }
        gemm(pp+"self_attn.o_proj.weight", ATTp, TMPp, HID, NH*HD, "");
        { uint N=P*HID; [e setComputePipelineState:pAdd]; [e setBuffer:Xp offset:0 atIndex:0]; [e setBuffer:TMPp offset:0 atIndex:1];
          [e setBytes:&N length:4 atIndex:2]; [e dispatchThreads:MTLSizeMake((NSUInteger)N,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; }
        { uint64_t o=offOf(pp+"post_attention_layernorm.weight"); uint N=HID; float eps=EPS;
          [e setComputePipelineState:pRmsB]; [e setBuffer:Xp offset:0 atIndex:0]; [e setBuffer:W offset:0 atIndex:1]; [e setBuffer:XBp offset:0 atIndex:2];
          [e setBytes:&o length:8 atIndex:3]; [e setBytes:&N length:4 atIndex:4]; [e setBytes:&eps length:4 atIndex:5];
          [e dispatchThreadgroups:MTLSizeMake(P,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; }
        gemm(pp+"mlp.gate_proj.weight", XBp, GATEp, INTER, HID, "");
        gemm(pp+"mlp.up_proj.weight", XBp, UPp, INTER, HID, "");
        { uint N=P*INTER; [e setComputePipelineState:pSilu]; [e setBuffer:GATEp offset:0 atIndex:0]; [e setBuffer:UPp offset:0 atIndex:1];
          [e setBytes:&N length:4 atIndex:2]; [e dispatchThreads:MTLSizeMake((NSUInteger)N,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; }
        gemm(pp+"mlp.down_proj.weight", GATEp, TMPp, HID, INTER, "");
        { uint N=P*HID; [e setComputePipelineState:pAdd]; [e setBuffer:Xp offset:0 atIndex:0]; [e setBuffer:TMPp offset:0 atIndex:1];
          [e setBytes:&N length:4 atIndex:2]; [e dispatchThreads:MTLSizeMake((NSUInteger)N,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; }
      }
      { uint64_t o=offOf(finalName); uint N=HID; float eps=EPS;
        [e setComputePipelineState:pRmsB]; [e setBuffer:Xp offset:0 atIndex:0]; [e setBuffer:W offset:0 atIndex:1]; [e setBuffer:XBp offset:0 atIndex:2];
        [e setBytes:&o length:8 atIndex:3]; [e setBytes:&N length:4 atIndex:4]; [e setBytes:&eps length:4 atIndex:5];
        [e dispatchThreadgroups:MTLSizeMake(P,1,1) threadsPerThreadgroup:MTLSizeMake(256,1,1)]; }
      if(verify){
        for(uint i=0;i<P;i++)
          linear(e, logitsName, XBp, logitsK, VOCAB, HID, "",
                 (NSUInteger)((size_t)i*HID*2), (NSUInteger)((size_t)i*VOCAB*2));
      } else {
        linear(e, logitsName, XBp, logits, VOCAB, HID, "",
               (NSUInteger)((size_t)(P-1)*HID*2), 0);
      }
      [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
      return true;
    };

    if(repl){
      printf("READY\n");
      std::string line; uint rpos=0;
      while(std::getline(std::cin,line)){
        std::istringstream ss(line); std::string cmd; ss>>cmd;
        if(cmd=="ADD"){
          std::vector<uint> ts; uint x; while(ss>>x) ts.push_back(x);
          for(size_t i=0;i<ts.size();i++){ if(rpos>=(uint)ctx){ printf("ERR ctx\n"); break; } forward(ts[i],rpos, i==ts.size()-1); rpos++; }
          printf("OK %u\n", rpos);
        } else if(cmd=="PREFILL"){
          std::vector<uint> ts; uint x; while(ss>>x) ts.push_back(x);
          size_t idx=0;
          while(idx<ts.size() && rpos<(uint)ctx){
            size_t take=std::min<size_t>(MAXP, ts.size()-idx);
            std::vector<uint> chunk(ts.begin()+idx, ts.begin()+idx+take);
            bool lastChunk=(idx+take>=ts.size());
            if(prefillBatch(chunk,rpos)){ rpos+=(uint)take; }
            else { for(size_t i=0;i<chunk.size();i++){ if(rpos>=(uint)ctx) break; forward(chunk[i],rpos, lastChunk && (i+1==chunk.size())); rpos++; } }
            idx+=take;
          }
          printf("OK %u\n", rpos);
        } else if(cmd=="VERIFY"){
          std::vector<uint> ts; uint x; while(ss>>x) ts.push_back(x);
          if(ts.empty() || ts.size()>(size_t)KMAX){ printf("ERR size\n"); }
          else {
            uint P=(uint)ts.size();
            if(rpos+P>(uint)ctx){ printf("ERR ctx\n"); }
            else {
              bool ok=prefillBatch(ts,rpos,true);
              if(ok){
                rpos+=P; _Float16* lk=(_Float16*)[logitsK contents];
                for(uint i=0;i<P;i++){ int bi=0; float bv=-1e30f; _Float16* row=lk+(size_t)i*VOCAB;
                  for(int j=0;j<VOCAB;j++){ float v=(float)row[j]; if(v>bv){bv=v;bi=j;} } printf("ARGMAX %u %d\n",i,bi); }
              } else {
                for(uint i=0;i<P;i++){ if(rpos>=(uint)ctx){ printf("ERR ctx\n"); break; }
                  forward(ts[i],rpos,true); rpos++; _Float16* lg=(_Float16*)[logits contents];
                  int bi=0; float bv=-1e30f; for(int j=0;j<VOCAB;j++){ float v=(float)lg[j]; if(v>bv){bv=v;bi=j;} }
                  printf("ARGMAX %u %d\n",i,bi); }
              }
              printf("OK %u\n", rpos);
            }
          }
        } else if(cmd=="CAND"){
          int n=0; float T=0.0f; int k=0; float pp=1.0f; ss>>n>>T>>k>>pp;
          if(n<1)n=1; if(n>VOCAB)n=VOCAB;
          _Float16* lg=(_Float16*)[logits contents];
          std::vector<int> idx(VOCAB); for(int i=0;i<VOCAB;i++) idx[i]=i;
          std::partial_sort(idx.begin(), idx.begin()+n, idx.end(), [&](int a,int b){ return (float)lg[a]>(float)lg[b]; });
          printf("CAND");
          for(int i=0;i<n;i++) printf(" %d %.6f", idx[i], (double)(float)lg[idx[i]]);
          printf("\nENDC\n");
        } else if(cmd=="PUSH"){
          uint t=0; ss>>t;
          if(rpos>=(uint)ctx){ printf("ERR ctx\n"); }
          else { forward(t,rpos,true); rpos++; printf("OK %u\n", rpos); }
        } else if(cmd=="GEN"){
          int n=0,k=0; float T=0.0f,pp=1.0f; ss>>n>>T>>k>>pp;
          for(int g=0;g<n;g++){
            uint tok=sample_logits((_Float16*)[logits contents],VOCAB,T,k,pp,T<=0.0f);
            printf("TOK %u\n",tok);
            if(rpos>=(uint)ctx){ printf("ERR ctx\n"); break; }
            forward(tok,rpos,true); rpos++;
            if(tok==151645) break;
          }
          printf("END\n");
        } else if(cmd=="RESET"){ rpos=0; printf("OK 0\n"); }
        else if(cmd=="REWIND"){ uint p=0; ss>>p; if(p<=rpos) rpos=p; printf("OK %u\n", rpos); }
        else if(cmd=="PING"){ printf("PONG\n"); }
        else if(cmd=="QUIT"){ break; }
        else { printf("ERR cmd\n"); }
      }
      return 0;
    }

    auto tp0=std::chrono::high_resolution_clock::now();
    if(bpre){
      size_t idx=0;
      while(idx<prompt.size()){
        size_t take=std::min<size_t>(MAXP, prompt.size()-idx);
        std::vector<uint> chunk(prompt.begin()+idx, prompt.begin()+idx+take);
        if(!prefillBatch(chunk,(uint)idx)){
          for(size_t i=0;i<chunk.size();i++) forward(chunk[i],(uint)(idx+i), idx+i+1==prompt.size());
        }
        idx+=take;
      }
    } else {
      for(size_t i=0;i<prompt.size();i++) forward(prompt[i],(uint)i,i==prompt.size()-1);
    }
    auto tp1=std::chrono::high_resolution_clock::now();
    double pre=std::chrono::duration<double>(tp1-tp0).count();
    printf("prefill %zu tok in %.3f s (%.1f tok/s)\n", prompt.size(), pre, prompt.size()/pre);

    _Float16* lg=(_Float16*)[logits contents];
    std::vector<int> idx(VOCAB); for(int i=0;i<VOCAB;i++) idx[i]=i;
    std::partial_sort(idx.begin(), idx.begin()+10, idx.end(), [&](int a,int b){ return (float)lg[a]>(float)lg[b]; });
    printf("TOP10"); for(int i=0;i<10;i++) printf(" %d:%.5f", idx[i], (double)(float)lg[idx[i]]);
    printf("\nARGMAX %d\n", idx[0]);

    uint pos=(uint)prompt.size();
    uint last=sample_logits(lg,VOCAB,temp,topk,topp,true);
    std::vector<uint> out;
    auto tg0=std::chrono::high_resolution_clock::now();
    for(int g=0; g<gen; g++){
      out.push_back(last);
      if(pos>=(uint)ctx){ fprintf(stderr,"ctx overflow\n"); break; }
      forward(last,pos,true); pos++;
      last=sample_logits(lg,VOCAB,temp,topk,topp,temp<=0.0f);
      if(last==151645){ out.push_back(last); break; }
    }
    auto tg1=std::chrono::high_resolution_clock::now();
    if(gen>0){ double dt=std::chrono::duration<double>(tg1-tg0).count(); printf("gen %d tok in %.3f s (%.2f tok/s)\n",(int)out.size(),dt,out.size()/dt); }
    printf("GEN"); for(uint t:out) printf(" %u",t); printf("\n");
    return 0;
  }
}
