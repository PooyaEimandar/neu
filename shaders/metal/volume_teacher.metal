// Offline only. Distill the Phase 13 HDR response on a local surface patch.

// The surface point of sample i on the sheet in p[15..17].
inline bool teacherPoint(constant float4 *p,uint i,thread float3 &x,thread float3 &n,thread int &id) {
    float4 mapping=p[15], size=p[16], meta=p[17];
    uint w=uint(size.x),h=uint(size.y);
    if(i>=w*h)return false;
    float2 uv=(float2(i%w,i/w)+.5f)/mapping.zw+mapping.xy;
    int face=int(meta.y), axis=face<2?0:(face<4?2:1);
    n=0;
    n[axis]=(face%2)?1.f:-1.f;
    x=axis==0?float3(meta.x,uv.y,uv.x):(axis==2?float3(uv,meta.x):float3(uv.x,meta.x,uv.y));
    id=int(size.w);
    if(id==Pipe){
        float3 tube=pipeProfile(x.x);
        n=float3(normalize(x.xy-tube.xy),0);
        x.xy=tube.xy+n.xy*tube.z;
    }
    if(id==22){
        x.y=deckHeight(x.xz);
        if(abs(x.z)>landingZ)n=normalize(float3(0,1,sign(x.z)*rise/(rampEnd-landingZ)));
    }
    return true;
}

// A field's light at a teacher sample as sampleVolume shades it in the
// ordinary view with no fighter near, at the sample's exact code: the
// original field (NEUVOL01) takes dead lamps through the shadow control, the
// lamp-aware one (NEUVOL02) as inputs of its own, and the light-transfer
// fields (NEUVOL05, NEUVOL06) take each group's share out after the decoder.
// `lamps` is lampsOut under an outage; `loss`, banks and rest transferLoss.
inline half3 checkField(device const uchar4 *codes,constant half4 *field,uint at,float3 x,float3 n,
    uint id,half2 lamps,bool loss,half4 banks,half2 rest,Chart chart,uint sheet,float2 uv,
    constant float4 *p,texture3d<half> probes,texture3d<half> fixtures,texture3d<half> lost) {
    bool ground=id==1 || id==22;
    half4 code=codeAt(codes,codeBook(field),at)*(2.h/255.h)-1.h;
    if(transferField(field)){
        half3 rgb=fieldRadiance(code,0,0,field);
        if(loss)rgb*=transferAt(codes,field,chart,sheet,uv,banks,rest,p).left;
        return anyOutage(p)?rgb*circuitReflection(id,sheet%6,x,p):rgb;
    }
    bool aware=lampField(field);
    float share=!aware && anyOutage(p)?fieldShare(x,n,ground,p,probes,fixtures,lost,0u):1.f;
    half3 rgb=fieldRadiance(code,half4(0,0,saturate((1.f-share)/.68f),0),aware?lamps:0,field);
    if(share<.32f)rgb*=half(share/.32f);
    if(anyOutage(p) && !aware && ground)rgb*=half(1.f-floorBankLoss(x.xz,p));
    return rgb;
}

// What checkField needs at sample i of the sheet in p[15..17], whose index
// rides in p[18].x. Sample centres sit half a sample in from the chart's
// mapping origin.
struct CheckPoint {
    half2 lamps;
    bool loss;
    half4 banks;
    half2 rest;
    Chart chart;
    float2 uv;
};
inline CheckPoint checkPoint(float3 x,float3 n,uint i,constant float4 *p,texture3d<half> probes,
                             texture3d<half> fixtures,texture3d<half> lost) {
    CheckPoint c;
    c.lamps=anyOutage(p)?lampsOut(x,n,p,probes,fixtures,lost):0;
    c.banks=0;
    c.rest=0;
    c.loss=anyOutage(p) && transferLoss(x,n,c.lamps.y,p,c.banks,c.rest);
    c.chart={p[15],p[16],p[17]};
    c.uv=(float2(i%uint(p[16].x),i/uint(p[16].x))+.5f)/p[15].zw+p[15].xy;
    return c;
}

// What two light-transfer fields show at a sample under the lamps of p, each
// through its own path (checkField), then the oracle of such a field: the
// capture's own responses summed by group, which bounds what it can reach.
// Ordinary view, square-root HDR, at the exact codes of each sample. w is that
// of the capture: 0 where nobody sees the sample.
kernel void volumeTransferCheck(device half4 *dst [[buffer(0)]],
    device const uchar4 *codesA [[buffer(1)]],constant half4 *fieldA [[buffer(2)]],
    device const uchar4 *codesB [[buffer(3)]],constant half4 *fieldB [[buffer(4)]],
    device const half4 *captured [[buffer(5)]],constant float4 *p [[buffer(6)]],
    texture3d<half> probes [[texture(1)]],texture3d<half> fixtures [[texture(3)]],
    texture3d<half> lost [[texture(9)]],uint i [[thread_position_in_grid]]) {
    i+=as_type<uint>(p[18].y);  // the first sample of this dispatch
    float3 x,n;
    int id;
    if(!teacherPoint(p,i,x,n,id))return;
    uint at=as_type<uint>(p[16].z)+i;
    half open=captured[10*at].w;
    CheckPoint c=checkPoint(x,n,i,p,probes,fixtures,lost);
    for(uint k=0;k<2;k++){
        half3 rgb=checkField(k==0?codesA:codesB,k==0?fieldA:fieldB,at,x,n,uint(id),c.lamps,
                             c.loss,c.banks,c.rest,c.chart,as_type<uint>(p[18].x),c.uv,p,probes,fixtures,lost);
        dst[3*at+k]=half4(sqrt(rgb),open);
    }
    float3 lit=float3(captured[10*at].rgb);
    lit*=lit;
    float3 oracle=lit;
    if(c.loss){
        float3 lost=0;
        for(uint k=0;k<6;k++){
            float3 dark=float3(captured[10*at+4+k].rgb);
            float w=k<4?float(c.banks[k]):float(c.rest[k-4]);
            lost+=w*(1.f-(dark*dark+1e-3f)/(lit+1e-3f));
        }
        oracle=lit*max(1.f-lost,0.f);
    }
    if(anyOutage(p))oracle*=float(circuitReflection(uint(id),as_type<uint>(p[18].x)%6,x,p));
    dst[3*at+2]=half4(half3(sqrt(oracle)),open);
}
