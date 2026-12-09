#include <metal_stdlib>
using namespace metal;

kernel void loop_lora_down(device const bfloat* x [[buffer(0)]], device const float* a [[buffer(1)]], device const float* gate [[buffer(2)]], device float* out [[buffer(3)]], constant uint& K [[buffer(4)]],constant uint& R [[buffer(5)]],constant uint& fp32 [[buffer(6)]],uint2 gid [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    float v=0;
    for(uint k=lane;k<K;k+=32) v+=float(x[ulong(gid.y)*K+k])*a[ulong(gid.x)*K+k];
    v=simd_sum(v);
    if(lane==0){ if(!fp32) v=float(bfloat(v)); v*=gate[gid.x]; out[ulong(gid.y)*R+gid.x]=fp32?v:float(bfloat(v)); }
}

template<typename T> inline void lora_up(device const float* x,device const float* b,device T* y,uint R,uint N,float scale,uint2 gid,uint lane){
    float v=0;
    for(uint k=lane;k<R;k+=32) v+=x[ulong(gid.y)*R+k]*b[ulong(gid.x)*R+k];
    v=simd_sum(v);
    if(lane==0){ulong i=ulong(gid.y)*N+gid.x;y[i]=T(float(y[i])+float(bfloat(v*scale)));}
}
#define LORA_UP(NAME,TYPE) kernel void NAME(device const float* x [[buffer(0)]],device const float* b [[buffer(1)]],device TYPE* y [[buffer(2)]],constant uint& R [[buffer(3)]],constant uint& N [[buffer(4)]],constant float& scale [[buffer(5)]],uint2 gid [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){lora_up(x,b,y,R,N,scale,gid,lane);}
LORA_UP(loop_lora_up_bf16,bfloat)
LORA_UP(loop_lora_up_f32,float)

kernel void loop_matmul(device const float* x [[buffer(0)]],device const float* w [[buffer(1)]],device float* y [[buffer(2)]],constant uint& K [[buffer(3)]],constant uint& N [[buffer(4)]],uint2 gid [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]){
    float v=0;for(uint k=lane;k<K;k+=32)v+=x[ulong(gid.y)*K+k]*w[ulong(gid.x)*K+k];v=simd_sum(v);if(lane==0)y[ulong(gid.y)*N+gid.x]=v;
}

// Larger chunks reuse each 32-wide weight tile across eight token rows.
// Activations and accumulation stay FP32; only the adapter's prescribed
// intermediate/output boundaries round to BF16.
template<typename T> inline float loop_tiled_dot(device const T* x,device const float* w,uint K,uint N,uint M,uint2 group,uint tid,threadgroup float* xs,threadgroup float* ws){
    const uint row=group.y*8+tid/16,col=group.x*16+tid%16;
    float v=0;
    for(uint k0=0;k0<K;k0+=32){
        for(uint i=tid;i<8*32;i+=128){uint r=group.y*8+i/32,k=k0+i%32;xs[i]=(r<M&&k<K)?float(x[ulong(r)*K+k]):0.0f;}
        for(uint i=tid;i<16*32;i+=128){uint n=group.x*16+i/32,k=k0+i%32;ws[i]=(n<N&&k<K)?w[ulong(n)*K+k]:0.0f;}
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(uint k=0;k<32;k++)v+=xs[(tid/16)*32+k]*ws[(tid%16)*32+k];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    return v;
}

kernel void loop_matmul_tiled(device const float* x [[buffer(0)]],device const float* w [[buffer(1)]],device float* y [[buffer(2)]],constant uint& K [[buffer(3)]],constant uint& N [[buffer(4)]],constant uint& M [[buffer(5)]],uint2 group [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]){
    threadgroup float xs[8*32],ws[16*32];float v=loop_tiled_dot(x,w,K,N,M,group,tid,xs,ws);uint row=group.y*8+tid/16,col=group.x*16+tid%16;if(row<M&&col<N)y[ulong(row)*N+col]=v;
}

kernel void loop_lora_down_tiled(device const bfloat* x [[buffer(0)]],device const float* a [[buffer(1)]],device const float* gate [[buffer(2)]],device float* out [[buffer(3)]],constant uint& K [[buffer(4)]],constant uint& R [[buffer(5)]],constant uint& fp32 [[buffer(6)]],constant uint& M [[buffer(7)]],uint2 group [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]){
    threadgroup float xs[8*32],ws[16*32];float v=loop_tiled_dot(x,a,K,R,M,group,tid,xs,ws);uint row=group.y*8+tid/16,col=group.x*16+tid%16;if(row<M&&col<R){if(!fp32)v=float(bfloat(v));v*=gate[col];out[ulong(row)*R+col]=fp32?v:float(bfloat(v));}
}

#define LORA_UP_TILED(NAME,TYPE) kernel void NAME(device const float* x [[buffer(0)]],device const float* b [[buffer(1)]],device TYPE* y [[buffer(2)]],constant uint& R [[buffer(3)]],constant uint& N [[buffer(4)]],constant float& scale [[buffer(5)]],constant uint& M [[buffer(6)]],uint2 group [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]){threadgroup float xs[8*32],ws[16*32];float v=loop_tiled_dot(x,b,R,N,M,group,tid,xs,ws);uint row=group.y*8+tid/16,col=group.x*16+tid%16;if(row<M&&col<N){ulong i=ulong(row)*N+col;y[i]=TYPE(float(y[i])+float(bfloat(v*scale)));}}
LORA_UP_TILED(loop_lora_up_bf16_tiled,bfloat)
LORA_UP_TILED(loop_lora_up_f32_tiled,float)

// Grouped FP32 RMSNorm. Adapter norms store direct gains, not 1+weight.
kernel void loop_norm(device const bfloat* x [[buffer(0)]],device const float* w [[buffer(1)]],device float* y [[buffer(2)]],constant uint& H [[buffer(3)]],constant uint& G [[buffer(4)]],constant uint& stride [[buffer(5)]],constant uint& offset [[buffer(6)]],uint seg [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]){
    threadgroup float partial[256];ulong base=ulong(seg)*H;float v=0;
    for(uint i=tid;i<H;i+=256){float f=float(x[base+i]);v+=f*f;}partial[tid]=v;threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint d=128;d>0;d/=2){if(tid<d)partial[tid]+=partial[tid+d];threadgroup_barrier(mem_flags::mem_threadgroup);}
    float inv=rsqrt(partial[0]/float(H)+1e-6f);ulong dst=ulong(seg/G)*stride+(seg%G)*H+offset;
    for(uint i=tid;i<H;i+=256)y[dst+i]=float(x[base+i])*inv*w[(seg%G)*H+i];
}

kernel void loop_entry_finish(device const bfloat* anchor [[buffer(0)]],device const float* norm_state [[buffer(1)]],device const float* delta [[buffer(2)]],device const float* gs [[buffer(3)]],device const float* gm [[buffer(4)]],device bfloat* out [[buffer(5)]],constant uint& H [[buffer(6)]],constant uint& G [[buffer(7)]],uint seg [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]){
    threadgroup float partial[256];ulong base=ulong(seg)*H;float v=0;
    for(uint i=tid;i<H;i+=256){float f=float(anchor[base+i]);v+=f*f;}partial[tid]=v;threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint d=128;d>0;d/=2){if(tid<d)partial[tid]+=partial[tid+d];threadgroup_barrier(mem_flags::mem_threadgroup);}
    float rms=sqrt(partial[0]/float(H)+1e-6f);uint wide=G*H;ulong nsbase=ulong(seg/G)*2*wide+(seg%G)*H;
    for(uint i=tid;i<H;i+=256){uint j=(seg%G)*H+i;float a=float(anchor[base+i]);out[base+i]=bfloat(a+tanh(gs[j])*(norm_state[nsbase+i]*rms-a)+gm[j]*delta[base+i]);}
}

kernel void loop_mix_finish(device bfloat* x [[buffer(0)]],device const float* delta [[buffer(1)]],device const float* gamma [[buffer(2)]],device const float* dk [[buffer(3)]],constant uint& W [[buffer(4)]],uint2 group [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]){
    uint col=group.x*256+tid;if(col<W){ulong i=ulong(group.y)*W+col;float v=float(x[i]);x[i]=bfloat(v+dk[col]*v+gamma[col]*delta[i]);}
}

kernel void loop_ablate(device bfloat* x [[buffer(0)]],device const float* d [[buffer(1)]],constant uint& H [[buffer(2)]],constant float& strength [[buffer(3)]],uint row [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]){
    threadgroup float partial[256];ulong base=ulong(row)*H;float v=0;
    for(uint i=tid;i<H;i+=256)v+=float(x[base+i])*d[i];partial[tid]=v;threadgroup_barrier(mem_flags::mem_threadgroup);
    for(uint s=128;s>0;s/=2){if(tid<s)partial[tid]+=partial[tid+s];threadgroup_barrier(mem_flags::mem_threadgroup);}
    float c=strength*partial[0];for(uint i=tid;i<H;i+=256)x[base+i]=bfloat(float(x[base+i])-c*d[i]);
}
