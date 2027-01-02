// Full-map deferred neural shading. Eight half4s describe a visible surface
// and (on wet flooring) the surface seen by its reflection ray. No shaded
// reference pixel is supplied to the network.
struct MapFeatures { half4 x[8]; };
inline float3 bayBase(Surface s) {
    constexpr float3 base[]={float3(.085f,.115f,.16f),float3(.69f,.72f,.74f),
        float3(.021f,.027f,.041f),float3(.048f,.067f,.105f),float3(.245f,.285f,.34f),
        float3(.37f,.43f,.49f),float3(.015f,.67f,.94f),float3(1,.153f,.019f)};
    return base[s.mat]*s.tint*s.ao;
}
inline half4 rootFeature(float3 value,float scalar) {
    return half4(sqrt(clamp(float4(value,scalar),0.f,9.f)));
}

// One 12x12 contiguous crop per stratum. Targets are linear HDR before
// resolve, upscale, actors, particles and UI. Captures are offline only.
struct MapPair { MapFeatures input; half4 target; };

// NEUM. The affine rows are laid out [input + bias, output / 4] in half4s.
// Keep all per-hit features and intermediate 1x1 convolutions in registers.
template<int N,int M>
inline void mapLayer(thread const half4 *x,constant half4 *w,thread half4 *y) {
    #pragma clang loop unroll(full)
    for(int out=0;out<M;out++) y[out]=w[N*M+out];
    #pragma clang loop unroll(full)
    for(int k=0;k<N;k++) {
        #pragma clang loop unroll(full)
        for(int out=0;out<M;out++)
            y[out]=fma(x[k/4][k%4],w[k*M+out],y[out]);
    }
    for(int out=0;out<M;out++) y[out]=max(y[out],.1h*y[out]);
}

// The same layer as products of matrices, which read the weights in order:
// about twice as fast. It wants them from neu_layer_matrices(). Inputs from
// IN on are zero.
template<int N,int M,int IN=N>
inline void matrixLayer(thread const half4 *x,constant half4 *w,thread half4 *y) {
    constant half4x4 *m=reinterpret_cast<constant half4x4 *>(w);
    #pragma clang loop unroll(full)
    for(int out=0;out<M;out++) {
        half4 sum=w[N*M+out];
        #pragma clang loop unroll(full)
        for(int k=0;k<IN/4;k++)sum+=m[out*(N/4)+k]*x[k];
        y[out]=max(sum,.1h*sum);
    }
}

// Where the second and third layers and the decoder start, in half4s.
constant uint MAP_SECOND=33*4;
constant uint MAP_THIRD=MAP_SECOND+17*4;
constant uint MAP_DECODER=MAP_THIRD+17*2;
struct MapCode { half4 h[2]; };
inline MapCode encodeSurface(MapFeatures f,constant half4 *weights){
    half4 a[4],b[4];
    MapCode code;
    mapLayer<32,4>(f.x,weights,a);
    mapLayer<16,4>(a,weights+MAP_SECOND,b);
    mapLayer<16,2>(b,weights+MAP_THIRD,code.h);
    return code;
}

kernel void mapDecode(device half4 *light,device const MapCode *latent,device const half *depth,
    constant half4 *weights,constant float4 *p,uint i [[thread_position_in_grid]]) {
    if(outsideRaster(i,p))return;
    int2 xy=int2(i%NEU_WORLD_W,i/NEU_WORLD_W);
    constant half4 *w=weights+MAP_DECODER;
    float3 output=float3(w[72].xyz);
    #pragma clang loop unroll(full)
    for(int tap=0;tap<9;tap++) {
        int2 q=clamp(xy+int2(tap%3-1,tap/3-1),int2(0),int2(worldRaster(p))-1);
        MapCode code=latent[q.x+q.y*NEU_WORLD_W];
        #pragma clang loop unroll(full)
        for(int k=0;k<8;k++)
            output=fma(float(code.h[k/4][k%4]),float3(w[tap*8+k].xyz),output);
    }
    output=clamp(output,0.f,3.f);
    light[i]=half4(half3(output*output),depth[i]);
}
