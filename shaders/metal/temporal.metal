// Recurrent Frontline HDR resolve. The feedback buffer contains world lighting
// and current ray distance only. Never reproject a mesh, particle or HUD pixel.
struct HistorySample {
    half4 features[2];
    half3 color;
    half limit;
};

template<bool persistent=false, bool volume=false>
inline HistorySample historySample(uint i,device const half4 *now,device const half4 *prev,
                                   constant float4 *p,device const uchar *tags=nullptr,
                                   device const uchar *stored=nullptr) {
    constant float4 *old=p+15;
    half4 center=now[i];
    HistorySample h={};
    h.color=center.rgb;
    if((persistent || volume) && !tags[i])return h;
    Ray r=bayRay(i,p);
    float3 fromOld=r.o-float3(old[0].x,1.5f+cameraFloor(old),old[0].y)+float(center.w)*r.d;
    float3 eye=toEyeDir(fromOld,old);
    if(eye.z<=.01f)return h;
    float zoom=1.f-.24f*smoothstep(0.f,1.f,old[9].y);
    float2 uv=float2(NEU_WORLD_CX,NEU_WORLD_CY)+eye.xy*float2(NEU_WORLD_W2,-NEU_WORLD_W2)/(.76f*zoom*eye.z);
    int2 xy=int2(i%NEU_WORLD_W,i/NEU_WORLD_W);
    float motion=length(uv-float2(xy));
    if(motion<.01f){
        if(!persistent)return h;
        uv=float2(xy);
    }
    // After the snap: it can move a pixel of the last row or column onto the
    // edge, where the bilinear taps would leave the buffer.
    if(any(uv<0.f)||any(uv>=float2(NEU_WORLD_LAST_X,NEU_WORLD_LAST_Y)))return h;

    // Compare ray distances in the same camera, before bilinear filtering.
    // A foreground/background mix could itself look like a matching depth.
    float expected=length(fromOld);
    float tolerance=.003f+((persistent || (volume && motion>1.f))?.004f:.008f)*expected;
    int2 q=int2(uv);
    half2 f=half2(fract(uv));
    half3 sum=0;
    half support=0;
    for(int j=0;j<4;j++){
        int2 tap=q+int2(j%2,j/2);
        uint k=tap.x+NEU_WORLD_W*tap.y;
        half4 other=prev[k];
        half w=(j%2?f.x:1.h-f.x)*(j/2?f.y:1.h-f.y);
        w=abs(float(other.w)-expected)<tolerance?w:0.h;
        // Live history never enters a static pixel. Between two static
        // surfaces at a matching depth, keep the tap: the mix across their
        // edge is the antialiasing that slow pans accumulate. Rejecting it
        // stepped every material edge by whole pixels. A remembered view
        // still needs the exact surface.
        if(persistent?stored[k]!=tags[i]:volume && stored[k]==0)w=0.h;
        sum+=other.rgb*w;
        support+=w;
    }
    if(support<.45h)return h;
    half3 a=fetchArena(now,xy+int2(1,0)).rgb;
    half3 b=fetchArena(now,xy-int2(1,0)).rgb;
    half3 c=fetchArena(now,xy+int2(0,1)).rgb;
    half3 d=fetchArena(now,xy-int2(0,1)).rgb;
    half3 lo=min(center.rgb,min(min(a,b),min(c,d)));
    half3 hi=max(center.rgb,max(max(a,b),max(c,d)));
    half3 prior=sum/support;
    h.color=clamp(prior,lo,hi);
    // Exposure-relative differences, local contrast, subpixel phase, motion,
    // and depth support. Use the same feature builder for capture and play.
    constexpr half3 lum=half3(.24h,.64h,.12h);
    half scale=1.h/(.01h+dot(hi,lum));
    half span=dot(hi-lo,lum);
    half3 avg=.25h*(a+b+c+d);
    half residual=dot(abs(center.rgb-h.color),lum);
    half clipped=dot(abs(prior-h.color),lum)*scale;
    h.features[0]=half4(residual*scale,residual/(span+.001h),span*scale,
        dot(abs(center.rgb-avg),lum)*scale);
    h.features[1]=half4(dot(abs(h.color-avg),lum)*scale,
        2.h*dot(f,1.h-f),min(1.h,half(motion)*.03125h),support);
    h.limit=.85h*support*(1.h-smoothstep(.04h,.4h,clipped));
    if(volume){
        // Disocclusion and changing specular highlights defeat surface
        // identity alone. Reduce trust on fast pans and high residuals.
        half speed=smoothstep(1.h,36.h,half(motion));
        h.limit*=mix(1.h,smoothstep(.45h,.85h,support)*(1.h-smoothstep(.08h,.42h,residual*scale)),speed);
    }
    if(persistent){
        // A separate gate sees the strength of current temporal evidence.
        h.features[1].z=half(p[30].y);
        h.limit*=half(p[30].x);
    }
    return h;
}

// NEUT and NEUR share a shape, each with separately trained weights.
inline half historyTrust(thread const HistorySample &h,constant half *weights) {
    constant half4 *w=reinterpret_cast<constant half4 *>(weights);
    half4 hidden[2];
    mapLayer<8,2>(h.features,w,hidden);
    half logit=dot(hidden[0],w[18])+dot(hidden[1],w[19])+weights[80];
    return h.limit/(1.h+exp(clamp(-logit,-12.h,12.h)));
}
kernel void temporalResolve(device half4 *out,device const half4 *now,device const half4 *prev,
                            constant half *weights,constant float4 *p,uint i [[thread_position_in_grid]]) {
    HistorySample h=historySample(i,now,prev,p);
    half4 current=now[i];
    if(h.limit>0.h){
        current.rgb=mix(current.rgb,h.color,historyTrust(h,weights));
    }
    out[i]=current;
}

// Volume tags and HDR rotate together. Zero is deliberately live-only:
// animated displays, contact shadows, reflections, cargo and recent impacts.
kernel void volumeTemporal(device half4 *out,device const half4 *now,device const half4 *prev,
    constant half *weights,device const uchar *tags,device const uchar *stored,
    constant float4 *p,uint i [[thread_position_in_grid]]) {
    HistorySample h=historySample<false,true>(i,now,prev,p,tags,stored);
    half4 current=now[i];
    if(h.limit>0.h)current.rgb=mix(current.rgb,h.color,historyTrust(h,weights));
    out[i]=current;
}
