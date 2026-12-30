// Minimal unsigned bit-vector operations used by this Verilator version.
using CData=unsigned char; using SData=unsigned short;
using IData=unsigned int; using QData=unsigned long long;
template<typename T,int N> struct VlUnpacked {
    T v[N];
    __device__ T& operator[](unsigned i) {return v[i];}
    __device__ const T& operator[](unsigned i) const {return v[i];}
};
template<int W> using VlWide=VlUnpacked<IData,W>;
#define VL_IN8(n,h,l) CData n
#define VL_IN16(n,h,l) SData n
#define VL_OUT8(n,h,l) CData n
#define VL_OUT(n,h,l) IData n
#define VL_ZERO_W(n,v) v={}
#define VL_ASSIGN_W(n,d,s) d=s
#define VL_MULS_III(n,a,b) ((IData)(a)*(IData)(b))
#define VL_EXTENDS_II(n,k,x) ((IData)((int)((IData)(x)<<(32-k))>>(32-k)))
#define VL_LTS_III(n,x,y) ((int)(x)<(int)(y))
#define VL_GTS_III(n,x,y) ((int)(x)>(int)(y))
#define VL_SHIFTRS_III(n,a,b,x,y) ((IData)((int)(x)>>(y)))
