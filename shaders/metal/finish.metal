// Local edge smoothing and two-scale bloom in the native world buffer.
inline half4 fetchArena(device const half4 *pixels,int2 p) {
    p=clamp(p,int2(0),int2(NEU_WORLD_LAST_X,NEU_WORLD_LAST_Y));
    return pixels[p.x+p.y*NEU_WORLD_W];
}
// Frontline has thin luminous fixtures. Integrate every source texel before
// spreading light so subpixel motion cannot switch the whole glow on and off.
kernel void glowSource(device const half4 *pixels,texture2d<half, access::write> dst [[texture(0)]],
                       uint i [[thread_position_in_grid]]) {
    uint2 q=uint2(i%NEU_WORLD_W4,i/NEU_WORLD_W4);
    uint start=q.x*4+q.y*NEU_GLOW_ROW;
    half3 glow=0;
    for(uint j=0;j<16;j++){
        half3 rgb=pixels[start+j%4+(j/4)*NEU_WORLD_W].rgb;
        half peak=max(rgb.r,max(rgb.g,rgb.b));
        glow+=rgb*smoothstep(.54h,1.8h,peak);
    }
    dst.write(half4(glow*.0625h,1.h),q);
}
kernel void glowSpread(texture2d<half> src [[texture(0)]],texture2d<half,access::write> dst [[texture(1)]],
                       uint i [[thread_position_in_grid]]) {
    constexpr sampler s(coord::pixel,filter::linear,address::clamp_to_edge);
    constexpr float offset[]={-5.32f,-3.36f,-1.42f,0.f,1.42f,3.36f,5.32f};
    constexpr half nearW[]={0.h,.0177h,.3277h,.3092h,.3277h,.0177h,0.h};
    constexpr half farW[]={.069h,.147h,.223h,.122h,.223h,.147h,.069h};
    uint2 q=uint2(i%NEU_WORLD_W4,i/NEU_WORLD_W4);
    half3 glow=0;
    for(int y=0;y<7;y++){
        for(int x=0;x<7;x++){
            half weight=.070h*nearW[x]*nearW[y]+.064h*farW[x]*farW[y];
            glow+=weight*src.sample(s,float2(q)+.5f+float2(offset[x],offset[y]),level(0)).rgb;
        }
    }
    dst.write(half4(glow,1.h),q);
}
// The world has one ray for a pixel, at its middle, so every outline that is not
// upright or level is a stair, and the upscaler after this pass sharpens it. Find
// the ends of the step that a pixel lies on, and mix in what is across the edge by
// the part of the pixel that a straight line between the ends would give it.
// Contrast counts against the light around, as the eye sees it, or edges in the
// dark halls stay as they are.
constant half EDGE=.42h;
inline half brightness(half3 v) {
    return dot(v,half3(.24h,.64h,.12h));
}
inline half3 straightEdge(device const half4 *pixels,int2 p,half3 v,half3 east,half3 west,half3 south,half3 north) {
    half m=brightness(v);
    half4 near=half4(brightness(east),brightness(west),brightness(south),brightness(north));
    half high=max(m,max(max(near.x,near.y),max(near.z,near.w)));
    half low=min(m,min(min(near.x,near.y),min(near.z,near.w)));
    if(high-low<.004h+EDGE*high)return v;
    bool level=abs(near.z+near.w-2.h*m)>=abs(near.x+near.y-2.h*m);
    half2 beside=level?near.zw:near.xy;
    bool next=abs(beside.x-m)>=abs(beside.y-m);
    half other=next?beside.x:beside.y,middle=.5h*(m+other),step=.25h*abs(other-m);
    int2 along=level?int2(1,0):int2(0,1),across=(next?1:-1)*along.yx;
    constexpr int reach[]={1,2,4,7,12};
    half2 ends=0,change=0;
    #pragma clang loop unroll(disable)
    for(int k=0;k<5 && any(ends==0.h);k++){
        int2 to=reach[k]*along;
        half2 off=half2(brightness(fetchArena(pixels,p+to).xyz+fetchArena(pixels,p+to+across).xyz),
                        brightness(fetchArena(pixels,p-to).xyz+fetchArena(pixels,p-to+across).xyz))*.5h-middle;
        change=select(change,off,(ends==0.h)&(abs(off)>=step));
        ends=select(ends,half2(reach[k]),(ends==0.h)&(abs(off)>=step));
    }
    ends=select(ends,half2(14.h),ends==0.h);
    // The nearer end tells which way the line crosses the row of the pixel.
    half off=ends.x<ends.y?change.x:change.y;
    if(off==0.h || (off>0.h)==(m>middle))return v;
    return mix(v,next?(level?south:east):(level?north:west),max(0.h,.5h-min(ends.x,ends.y)/(ends.x+ends.y)));
}

// The shade where things meet: how much nearer what surrounds a pixel is. An
// `inner` pixel is so far from the border that no sample has to be held back.
template<bool inner>
inline float contactShade(device const half4 *pixels,int2 p,float depth) {
    float ambient=0;
    // The eight screen-space directions and rounded sample radii are
    // constant. Preserve the original summation order and edge clamping.
    constexpr int2 directions[]={int2(1,0),int2(1,1),int2(0,1),int2(-1,1),
                                 int2(-1,0),int2(-1,-1),int2(0,-1),int2(1,-1)};
    int at=p.x+p.y*NEU_WORLD_W;
    #pragma clang loop unroll(full)
    for(int k=0;k<8;k++){
        int2 d=directions[k];
        int3 radius=(k&1)?int3(2,6,13):int3(3,9,18);
        float3 around;
        if(inner){
            int3 to=at+radius*(d.x+d.y*NEU_WORLD_W);
            around=float3(pixels[to.x].w,pixels[to.y].w,pixels[to.z].w);
        }else{
            around=float3(fetchArena(pixels,p+d*radius.x).w,fetchArena(pixels,p+d*radius.y).w,
                          fetchArena(pixels,p+d*radius.z).w);
        }
        // Subtract at full precision. Only the normalized falloff needs half.
        half3 delta=half3((float3(depth)-around)/max(.04f,depth));
        half3 blocked=smoothstep(half3(.003h,.01h,.022h),half3(.027h,.043h,.08h),delta);
        ambient+=float(dot(blocked*(1.h-smoothstep(.1h,.38h,delta)),half3(.42h,.33h,.25h)));
    }
    return ambient;
}

kernel void resolveArena(device const half4 *pixels,constant int &frontline,
                         texture2d<half, access::write> scene [[texture(0)]],
                         texture2d<half> spread [[texture(1)]],uint i [[thread_position_in_grid]]) {
    // Neighbours on the screen share a SIMD group, and with it the walk along an edge.
    uint tile=i/32u,lane=i%32u;
    int2 p=int2(tile%(NEU_WORLD_W/16)*16+lane%16,tile/(NEU_WORLD_W/16)*2+lane/16);
    i=uint(p.x+p.y*NEU_WORLD_W);
    half3 v=pixels[i].xyz;
    half3 east=fetchArena(pixels,p+int2(1,0)).xyz,west=fetchArena(pixels,p-int2(1,0)).xyz;
    half3 south=fetchArena(pixels,p+int2(0,1)).xyz,north=fetchArena(pixels,p-int2(0,1)).xyz;
    half3 x=east+west,y=south+north;
    half3 avg=(x+y)*.25h;
    half3 lum=half3(.24h,.64h,.12h);
    v=straightEdge(pixels,p,v,east,west,south,north);
    half weight=smoothstep(.024h,.23h,abs(dot(v-avg,lum)));
    if(frontline==2) {
        // Suppress subpixel flashes before spatial upscaling. Only smooth a
        // narrow ridge along the axis that carries the strongest impulse.
        // Continuous ramps and low-contrast surface grain retain their slope.
        half dx=dot(v-.5h*x,lum),dy=dot(v-.5h*y,lum);
        half peak=max(abs(dx),abs(dy));
        half strength=smoothstep(.022h,.14h,peak/(.12h+dot(avg,lum)));
        half axis=saturate(.5h+.5h*(abs(dx)-abs(dy))/(peak+.001h));
        half3 ridge=mix(avg,.5h*mix(y,x,axis),.35h);
        // Diagonal coverage for alternating one-pixel strips. Keep the
        // original sample on smooth regions and avoid temporal drag.
        half3 diagonal=fetchArena(pixels,p+int2(1,1)).xyz+fetchArena(pixels,p-int2(1,1)).xyz
                      +fetchArena(pixels,p+int2(1,-1)).xyz+fetchArena(pixels,p-int2(1,-1)).xyz;
        half3 coverage=mix(ridge,.25h*diagonal,.25h);
        v=mix(v,coverage,mix(.38h*weight,.61h,strength));
    } else v=mix(v,avg,.38h*weight);
    float depth=pixels[i].w;
    bool inner=all(p>=18) && all(p<int2(NEU_WORLD_W-18,NEU_WORLD_H-18));
    float ambient=inner?contactShade<true>(pixels,p,depth):contactShade<false>(pixels,p,depth);
    constexpr sampler s(filter::linear,address::clamp_to_edge);
    float3 glow=float3(spread.sample(s,(float2(p)+.5f)/float2(NEU_WORLD_W,NEU_WORLD_H),level(0)).rgb);
    float3 color=float3(v)*(1.f-.091f*ambient)+glow;
    if(frontline==2){
        // Keep deep corner occlusion bounded. Resolve the decoded light in
        // linear HDR, preserving bright tubes and their coloured halation.
        float light=dot(float3(v),float3(.2126f,.7152f,.0722f));
        float contrast=.62f+.72f*light/(.115f+light);
        float contact=exp2(-.30f*ambient);
        color=float3(v)*(contact*contrast)+1.42f*glow;
    }
    scene.write(half4(half3(color),1.h),uint2(p));
}

// One tone curve for the whole scene, after blending the premultiplied MSAA
// resolve over the scaled HDR world. The drawable uses a non-sRGB format.
kernel void composite(device packed_uchar3 *rgb,
                      texture2d<half> scene [[texture(0)]],
                      texture2d<half,access::read> prop [[texture(1)]],
                      uint i [[thread_position_in_grid]]) {
    uint2 xy=uint2(i%1920,i/1920);
    float2 uv=(float2(xy)+.5f)/float2(1920,1080);
    constexpr sampler s(filter::linear,address::clamp_to_edge);
    float4 fg=float4(prop.read(xy));
    float3 world=float3(scene.sample(s,uv).xyz);
    float3 v=max(0.f,fg.rgb+world*(1.f-fg.a));
    float2 q=uv*2-1;
    v*=1.03f-.12f*dot(q,q);
    float3 mapped=(v*(2.51f*v+.03f))/(v*(2.43f*v+.59f)+.14f);
    float3 color=pow(saturate(mapped),float3(1.f/2.2f));
    rgb[i]=uchar3(round(color*255.f));
}

// The inspector reads the actual attachments after the final draw. It writes
// a separate RGB24 buffer and never replaces the output used by comparisons.
// Page 8 is the meshes page of a full frame with a weapon layer: the weapon
// at the output over the meshes of the small frame.
kernel void practicePreview(device const half4 *hdr,device const packed_uchar3 *rgb,
                            device packed_uchar3 *preview,constant int &page,
                            texture2d<half> shadow [[texture(0)]],
                            texture2d<half> resolved [[texture(1)]],
                            texture2d<half> scaled [[texture(2)]],
                            texture2d<half> fg [[texture(3)]],
                            texture2d<half> weapon [[texture(4)]],
                            uint i [[thread_position_in_grid]]) {
    constexpr sampler s(filter::linear,address::clamp_to_edge);
    uint2 xy=uint2(i%320,i/320);
    float2 uv=(float2(xy)+.5f)/float2(320,180);
    float4 raw=float4(hdr[(NEU_PREVIEW_TAP(xy.y))*NEU_WORLD_W+NEU_PREVIEW_TAP(xy.x)]);
    float3 v;
    switch(page) {
    case 1: {
        uv.x=(uv.x-.5f)*16.f/9.f+.5f;
        float h=1.f-float(shadow.sample(s,uv,level(0)).r);
        v=float3(h*1.55f);
        break;
    }
    case 2: v=raw.rgb;break;
    case 3: v=float3(1.f/(1+.21f*raw.w*raw.w));break;
    case 4: v=float3(resolved.sample(s,uv,level(0)).rgb);break;
    case 5: v=float3(scaled.sample(s,uv,level(0)).rgb);break;
    case 6:
    case 8: {
        float4 f=float4(fg.sample(s,uv,level(0)));
        if(page==8){
            float4 w=float4(weapon.sample(s,uv,level(0)));
            f=w+(1-w.a)*f;
        }
        v=f.rgb+(1-f.a)*.022f;
        break;
    }
    default:
        preview[i]=rgb[(xy.y*6+3)*1920+xy.x*6+3];
        return;
    }
    if(page!=1 && page!=3) v=pow(saturate((v*(2.51f*v+.03f))/(v*(2.43f*v+.59f)+.14f)),float3(1.f/2.2f));
    preview[i]=uchar3(round(255.f*saturate(v)));
}

// The full-frame path (full_frame of struct neu_plan): meshes and effects drew at
// the world extent, so composite there and upscale once at the end. Same
// vignette and tone curve as composite; alpha keeps the mesh coverage, which
// the learned upscaler reads. The platform scaler takes a texture copy.
// `mode` is 1 for that copy, and 2 for the world alone, whose meshes
// frameWeapon lays over the upscaled result.
kernel void frameComposite(device half4 *frame,constant int &mode,
                           texture2d<half,access::read> scene [[texture(0)]],
                           texture2d<half,access::read> prop [[texture(1)]],
                           texture2d<half,access::write> copy [[texture(2)]],
                           uint i [[thread_position_in_grid]]) {
    uint2 xy=uint2(i%NEU_WORLD_W,i/NEU_WORLD_W);
    float2 uv=(float2(xy)+.5f)/float2(NEU_WORLD_W,NEU_WORLD_H);
    float4 fg=mode==2?float4(0):float4(prop.read(xy));
    float3 v=max(0.f,fg.rgb+float3(scene.read(xy).xyz)*(1.f-fg.a));
    float2 q=uv*2-1;
    v*=1.03f-.12f*dot(q,q);
    float3 mapped=(v*(2.51f*v+.03f))/(v*(2.43f*v+.59f)+.14f);
    half4 out=half4(half3(pow(saturate(mapped),float3(1.f/2.2f))),half(saturate(fg.a)));
    frame[i]=out;
    if(mode==1)copy.write(out,xy);
}

// What draws at the output over an upscaled frame, as a premultiplied HDR
// layer at 1920 x 1080: the first-person weapon of a full frame drawn smaller
// than the output, or every mesh when only the world was small. That frame
// is tone mapped already, so undo the curve, blend as composite does and map
// again; opaque pixels come out exactly as composite would draw them. Pixels
// the layer leaves empty keep the upscaler's bytes.
inline float3 untoneMap(float3 display) {
    // y = v(2.51v + .03) / (v(2.43v + .59) + .14) solved for v >= 0, in the
    // form that avoids cancellation on each side of b = 0.
    float3 y=pow(display,float3(2.2f));
    float3 a=2.43f*y-2.51f,b=.59f*y-.03f,c=.14f*y;
    float3 root=sqrt(b*b-4.f*a*c);
    return select((-b-root)/(2.f*a),2.f*c/(root-b),b<0.f);
}
kernel void frameWeapon(device packed_uchar3 *rgb,texture2d<half,access::read> layer [[texture(0)]],
                        uint i [[thread_position_in_grid]]) {
    uint2 xy=uint2(i%1920,i/1920);
    float4 fg=float4(layer.read(xy));
    if(all(fg==0.f))return;
    float2 q=(float2(xy)+.5f)/float2(1920,1080)*2-1;
    // The frame below carries its own vignette already.
    float3 below=untoneMap(float3(rgb[i])*(1.f/255.f));
    float3 v=max(0.f,fg.rgb*(1.03f-.12f*dot(q,q))+below*(1.f-fg.a));
    float3 mapped=(v*(2.51f*v+.03f))/(v*(2.43f*v+.59f)+.14f);
    rgb[i]=uchar3(round(pow(saturate(mapped),float3(1.f/2.2f))*255.f));
}

// Bilinear to the 1920 x 1080 output, sampling at output pixel centres. The
// weights are computed, not filtered, so every GPU rounds alike.
kernel void frameBilinear(device const half4 *frame,device packed_uchar3 *rgb,
                          uint i [[thread_position_in_grid]]) {
    uint2 o=uint2(i%1920,i/1920);
    float2 at=clamp((float2(o)+.5f)*float2(NEU_WORLD_W,NEU_WORLD_H)/float2(1920,1080)-.5f,
                    float2(0),float2(NEU_WORLD_LAST_X,NEU_WORLD_LAST_Y));
    uint2 a=uint2(at),b=min(a+1,uint2(NEU_WORLD_LAST_X,NEU_WORLD_LAST_Y));
    float2 f=at-float2(a);
    float3 top=mix(float3(frame[a.x+a.y*NEU_WORLD_W].rgb),float3(frame[b.x+a.y*NEU_WORLD_W].rgb),f.x);
    float3 bottom=mix(float3(frame[a.x+b.y*NEU_WORLD_W].rgb),float3(frame[b.x+b.y*NEU_WORLD_W].rgb),f.x);
    rgb[i]=uchar3(round(saturate(mix(top,bottom,f.y))*255.f));
}

// The platform scaler's 1920 x 1080 result, packed as the RGB24 frame.
kernel void framePack(device packed_uchar3 *rgb,texture2d<half,access::read> src [[texture(0)]],
                      uint i [[thread_position_in_grid]]) {
    rgb[i]=uchar3(round(saturate(float3(src.read(uint2(i%1920,i/1920)).rgb))*255.f));
}

// Where each frame pixel was one frame ago, for the learned upscaler: xy is
// that offset in output pixels, z how far the previous depth there misses
// the expected one (0 seen, 1 disoccluded), w the mesh coverage. World pixels
// follow the camera and their ray distance; mesh pixels, mostly the
// first-person weapon when it is drawn small, stay put on screen. p holds
// the current camera, the previous one at p+15, and at p[30] the output
// pixels per frame pixel and whether there is a previous frame.
kernel void frameMotion(device const half4 *light,device const half4 *frame,
                        device half *depth,device const half *previous,device half4 *motion,
                        constant float4 *p,uint i [[thread_position_in_grid]]) {
    float distance=float(light[i].w);
    depth[i]=half(min(distance,65000.f));
    half coverage=frame[i].a;
    if(p[30].y==0.f){
        motion[i]=half4(0.h,0.h,1.h,coverage);
        return;
    }
    if(coverage>.5h){
        motion[i]=half4(0.h,0.h,0.h,coverage);
        return;
    }
    constant float4 *old=p+15;
    Ray r=bayRay(i,p);
    float3 fromOld=r.o-float3(old[0].x,1.5f+cameraFloor(old),old[0].y)+distance*r.d;
    float3 eye=toEyeDir(fromOld,old);
    if(eye.z<=.01f){
        motion[i]=half4(0.h,0.h,1.h,coverage);
        return;
    }
    float zoom=1.f-.24f*smoothstep(0.f,1.f,old[9].y);
    float2 uv=float2(NEU_WORLD_CX,NEU_WORLD_CY)+eye.xy*float2(NEU_WORLD_W2,-NEU_WORLD_W2)/(.76f*zoom*eye.z);
    float2 mv=uv-float2(i%NEU_WORLD_W,i/NEU_WORLD_W);
    // The closest of the four previous depths around uv, relative to the
    // distance the surface should have had. Off screen counts as unseen.
    float miss=1.f;
    if(all(uv>=0.f) && all(uv<=float2(NEU_WORLD_LAST_X,NEU_WORLD_LAST_Y))){
        float expected=length(fromOld);
        uint2 q=uint2(uv);
        float best=1e9f;
        for(uint j=0;j<4;j++){
            uint2 t=min(q+uint2(j%2,j/2),uint2(NEU_WORLD_LAST_X,NEU_WORLD_LAST_Y));
            best=min(best,abs(float(previous[t.x+t.y*NEU_WORLD_W])-expected));
        }
        miss=smoothstep(1.f,4.f,best/(.003f+.01f*expected));
    }
    // Bounded so that a surface just in front of the old camera stays finite
    // in half.
    motion[i]=half4(half2(clamp(mv*p[30].x,-8192.f,8192.f)),half(miss),coverage);
}
