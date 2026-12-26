#include <hip/hip_runtime.h>
#define S_BARRIER asm volatile("s_barrier")
#include "src/body.hpp"
template<bool C> struct Fixed {
 void *q_ptr,*k_ptr,*v_ptr,*o_ptr;
 static constexpr bool clean=C;
 static constexpr int h=32,h_h_k_ratio=1,d=64,d_value=64,window_size_left=-1,window_size_right=-1;
 static constexpr int q_head_stride=64,k_head_stride=64,v_head_stride=192,o_head_stride=64;
 static constexpr int q_row_stride=2048,k_row_stride=2048,v_row_stride=6144,o_row_stride=2048;
 static constexpr int actual_seqlen_q=2805,actual_seqlen_k=2805,seqlen_q_rounded=2816,seqlen_k_rounded=2816;
 static constexpr void *alibi_slopes_ptr=nullptr,*s_aux_ptr=nullptr,*p_ptr=nullptr;
 static constexpr int alibi_slopes_batch_stride=0;
 static constexpr float scale_softmax=0.125f,scale_softmax_log2=0.18033688011112042f,softcap=0,rp_dropout=1;
};
template<int M> using T=Flash_fwd_kernel_16x64_prefetch_traits_dim64<64,M,64,4,hytlass::bfloat16_t>;
template<int M,bool C,int Order>
__global__ __launch_bounds__(256) void dense2805(Fixed<C> a){
 constexpr int tiles=(2805+M-1)/M;
 int id=blockIdx.x;
 int b=id/(32*tiles), head=Order==0?id/tiles%32:id%32, tile=Order==0?id%tiles:id/32%tiles;
 int off=b*2805*2048;
 flash::compute_attn_1rowblock_16x64_dim64_prefetch<T<M>,false,false,false,false,false,true,false,false>(a,b,head,tile,off,off,3*off,off,a);
}
extern "C" int h3_dense2805(void*q,void*k,void*v,void*o,hipStream_t stream,int version){
 #define RUN(I,M,C,F) case I: dense2805<M,C,F><<<64*((2805+M-1)/M),256,T<M>::kSmemSize,stream>>>(Fixed<C>{q,k,v,o});break;
 switch(version){
 RUN(0,256,true,0)
 RUN(1,256,true,1)
 RUN(2,128,true,0)
 RUN(3,128,true,1)
 default: return -1;
 }
 return hipGetLastError();
}
