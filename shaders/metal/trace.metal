#include <metal_stdlib>
using namespace metal;

// NEUL. Packed affine layers in [input + bias, output] order, RGB padded to 4.
template<int N>
inline void hidden(thread half4 *x, constant half4 *w, thread half4 *y) {
    for (int i=0;i<8;i++) {
        half4 v=w[N*8+i];
        #pragma clang loop unroll(full)
        for(int j=0;j<N;j++) v=fma(x[j/4][j%4],w[j*8+i],v);
        y[i]=max(v,half4(0));
    }
}
inline float3 radiance(constant half4 *w, int material, float4 lighting, float4 response) {
    half4 x[4]={half4(0),half4(0),half4(saturate(lighting)),half4(saturate(response))};
    x[material/4][material%4]=1;
    half4 a[8],b[8];
    hidden<16>(x,w,a);
    hidden<32>(a,w+136,b);
    half4 out=w[432];
    #pragma clang loop unroll(full)
    for(int j=0;j<32;j++) out=fma(b[j/4][j%4],w[400+j],out);
    return saturate(float3(out.xyz));
}

struct Ray { float3 o,d,inv; };
struct Hit { float t; float3 n; int id; };
inline Ray ray(float3 origin,float3 dir) {
    return {origin,dir, copysign(1.0f/max(abs(dir),float3(0.000001f)),dir)};
}
inline float vmax(float3 v){return max(v.x,max(v.y,v.z));}
inline float vmin(float3 v){return min(v.x,min(v.y,v.z));}
inline float vmin4(float4 v){float2 a=min(v.xy,v.zw);return min(a.x,a.y);}
inline float3 face(float3 v) {
    float3 a=abs(v);
    return (a.x>a.y && a.x>a.z)?float3(sign(v.x),0,0):
        (a.y>a.z)?float3(0,sign(v.y),0):float3(0,0,sign(v.z));
}
inline float boxTime(Ray r,float3 center,float3 extent){
    float3 v=(center-r.o)*r.inv, k=extent*abs(r.inv);
    float t=vmax(v-k);
    return (t>0.0004f && t<vmin(v+k))?t:100.f;
}
inline void box(Ray r,thread Hit &h,float3 center,float3 extent,int id) {
    float t=boxTime(r,center,extent);
    if(t<h.t) h={t,face((r.o+t*r.d-center)/extent),id};
}
inline float2 rotate2(float2 v,float a){
    float s=sin(a), c=cos(a);
    return float2(v.x*c-v.y*s,v.x*s+v.y*c);
}
