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
