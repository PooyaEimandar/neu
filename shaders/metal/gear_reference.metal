// Offline only. Path-traced light on the weapon and the fighters, the
// reference for their native shading. The rasterized surface and material
// are the game's own (kiteSurface, kilnSurface). Light comes from the
// ceiling banks, sampled over both tubes, and from the lit world itself:
// rays that leave the meshes take the Hybrid radiance of whatever they hit,
// as the reflection cube does, but from the shaded point rather than the
// camera. The posed meshes block light and bounce it once. The game build
// never compiles this file.
#include <metal_raytracing>

using GearScene=raytracing::primitive_acceleration_structure;

// A posed vertex: world position and emitted strength, then base color and
// metallic coverage. Secondary hits read the three of a triangle.
struct GearPosed {
    float4 position, material;
};

// args: mesh kind (0 the weapon, 1 a fighter), first posed vertex, count.
kernel void gearPose(device const uint2 *mesh [[buffer(0)]],device GearPosed *posed [[buffer(1)]],
                     constant float4 *p [[buffer(2)]],constant int4 &args [[buffer(3)]],
                     uint i [[thread_position_in_grid]]) {
    if(i>=uint(args.z))return;
    VMVertex src=vmVertex(mesh,i);
    float3 x,n;
    if(args.x==0)x=kiteWorld(kiteSkin(src,p).eye,p);
    else kilnSkin(src,p,x,n);
    float mask=src.finish.x;
    float glow=mask==4?2.6f:mask==5?4.f:0.f;
    posed[uint(args.y)+i]={float4(x,glow),src.base};
}

struct GearHit {
    float t;
    uint prim;
    float2 bary;
};
inline GearHit gearHit(GearScene scene,float3 o,float3 d,float far,bool any) {
    raytracing::intersector<raytracing::triangle_data> it;
    it.accept_any_intersection(any);
    it.assume_geometry_type(raytracing::geometry_type::triangle);
    it.force_opacity(raytracing::forced_opacity::opaque);
    raytracing::intersection_result<raytracing::triangle_data> r=it.intersect(raytracing::ray(o,d,0.f,far),scene);
    if(r.type==raytracing::intersection_type::none)return {-1.f,0u,float2(0)};
    return {r.distance,r.primitive_id,r.triangle_barycentric_coord};
}

// What gearLights reads, for training it. args as there.
kernel void gearParts(constant float4 *centres [[buffer(0)]],device float *out [[buffer(1)]],
                      constant int2 &args [[buffer(2)]],constant float4 *p [[buffer(8)]],
                      constant float4 *room [[buffer(9)]],
                      texture3d<half> probes [[texture(0)]],texture3d<half> fixtures [[texture(1)]],
                      uint part [[thread_position_in_grid]]) {
    PartPose pose=partPose(part,args.x==0,centres[part].xyz,p);
    float around[PART_PROBES],f[PART_INPUTS];
    for(uint i=0;i<PART_PROBES;i++)around[i]=partProbe(pose.x,i,p,room,probes);
    partInputs(pose,args.x==0,around,p,room,fixtures,f);
    device float *to=out+(uint(args.y)*GEAR_PARTS+part)*PART_INPUTS;
    for(uint i=0;i<PART_INPUTS;i++)to[i]=f[i];
}

// GGX with Schlick Fresnel and correlated Smith visibility, as frontGloss
// but without its roughness floor: the gear goes down to 0.14.
inline float3 gearGloss(float3 n,float3 v,float3 l,float a2,float3 f0) {
    float3 h=normalize(v+l);
    float nv=max(.035f,dot(v,n)),nl=saturate(dot(l,n));
    float nh=saturate(dot(h,n)),vh=saturate(dot(h,v));
    float d=1.f+nh*nh*(a2-1.f);
    float vis=.5f/max(.001f,nl*sqrt(nv*nv*(1-a2)+a2)+nv*sqrt(nl*nl*(1-a2)+a2));
    return (f0+(1-f0)*powr(1-vh,5.f))*(a2*vis/(d*d));
}

// One sample of the four ceiling banks around x, past the posed meshes or
// with them in the way, in the units and layout of
// bankSample (frontline_reference.metal). `u.x` picks a tube, which may be
// dead, and a point across it; `u.y` a point along its 2.68 m.
template<bool BLOCKED=true>
inline float3 gearLamp(float3 x,float3 geom,float3 n,float3 v,float3 rho,float3 f0,float a2,uint j,float2 u,
                       constant float4 *room,GearScene scene) {
    float2 c=floor(x.xz/float2(5,6)-float2(.5f,0))*float2(5,6)+float2(2.5f+5*(j&1),6*(j/2));
    if(abs(c.x)>yardX || abs(c.y)>yardZ)return 0;
    uint tube=u.x<.5f?0u:1u;
    if((bankOut(c,room)&(1u<<tube))!=0)return 0;
    float3 origin=x+geom*.001f;
    float3 d=float3(c.x+(tube==0?-.125f:.125f)+.16f*(fract(u.x*2)-.5f),5.26f,c.y+2.68f*(u.y-.5f))-origin;
    if(d.y<=0 || dot(geom,d)<=0 || dot(n,d)<=0)return 0;
    if(yardArchitecture(ray(origin,d),room).t<.9999f)return 0;
    float len=length(d);
    float3 dir=d/len;
    if(BLOCKED && gearHit(scene,origin,dir,len,true).t>=0)return 0;
    float w=13.5f*fixtureEdge(c-x.xz)*dir.y*dot(n,dir)/max(.08f,len*len);
    float3 gloss=a2>0?gearGloss(n,v,dir,a2,f0):float3(0);
    return 4.f*fixtureLamp(c)*min(w,8.f)*(rho+gloss);
}

struct GearWorld {
    texture2d<float> surfaces;
    texture3d<half> probes;
    texture2d<float> finish;
    texture2d_array<float> colors, data;
    constant half4 *weights;
    constant float4 *room;
    GearScene scene;
    device const GearPosed *posed;
    device const uint *triangles;
};

// Radiance arriving at o from direction d. A posed mesh reflects one bank
// sample and the probe light the native shader gives it. The world returns
// its Hybrid radiance, without the lens of a ceiling fixture: gearLamp
// already samples that light.
template<bool POSED=true>
inline float3 gearIncoming(GearWorld w,float3 o,float3 d,float2 u,uint j) {
    GearHit m={-1.f,0u,float2(0)};
    if(POSED)m=gearHit(w.scene,o,d,1.e4f,false);
    Ray r=ray(o,d);
    Hit h=yardArchitecture(r,w.room);
    if(m.t>=0 && m.t<h.t) {
        uint3 k=uint3(w.triangles[3*m.prim],w.triangles[3*m.prim+1],w.triangles[3*m.prim+2]);
        float3 b=float3(1-m.bary.x-m.bary.y,m.bary);
        GearPosed a=w.posed[k.x],e=w.posed[k.y],f=w.posed[k.z];
        float3 y=a.position.xyz*b.x+e.position.xyz*b.y+f.position.xyz*b.z;
        float3 n=normalize(cross(e.position.xyz-a.position.xyz,f.position.xyz-a.position.xyz));
        if(dot(n,d)>0)n=-n;
        float4 material=a.material*b.x+e.material*b.y+f.material*b.z;
        float glow=a.position.w*b.x+e.position.w*b.y+f.position.w*b.z;
        float3 albedo=material.rgb*(1-material.a);
        float3 ambient=.15f+.083f*n.y+2.55f*bounce(w.probes,y,w.room[2].x).rgb;
        return albedo*(gearLamp(y,n,n,-d,1,0,0,j,u,w.room,w.scene)+ambient)+glow*material.rgb;
    }
    float3 x=r.o+h.t*r.d;
    if(h.id==2){
        float2 q=abs(x.xz-yardGrid(x.xz));
        if(q.x<.34f && q.y<1.48f)return 0;
    }
    float4 tex;
    return shade(yardLight<true>(r,h,w.room,w.surfaces,w.probes,w.finish,w.colors,w.data,0.f,tex),w.weights);
}

// The traced light in the parts of GearTerms: the banks, then room light on
// the diffuse and on the specular lobe. Each sample takes one bank sample,
// one cosine ray and one GGX ray. Sample sequences are rank-1 lattices
// shifted per pixel, so a pass of a few samples is already stratified.
// args: seed, samples, record, debug view.
struct GearTraced {
    float3 lamps, diffuse, specular;
};
inline GearTraced gearTrace(GearWorld w,GearMaterial m,float3 v,float3 x,float3 geom,uint2 pixel,uint4 args) {
    if(args.w==1){
        // Alignment check: the camera ray to this fragment meets the posed
        // meshes at the fragment. Green within 2 mm, red in front, blue behind.
        float3 cam=float3(w.room[0].x,1.5f+cameraFloor(w.room),w.room[0].y);
        float3 d=x-cam;
        float len=length(d);
        GearHit h=gearHit(w.scene,cam,d/len,len+1.f,false);
        float e=h.t<0?1.f:h.t-len;
        return {abs(e)<.002f?float3(0,.5f,0):e<0?float3(1,0,0):float3(0,0,1),0,0};
    }
    float3 n=m.normal;
    if(dot(n,v)<0)n=normalize(n-1.01f*dot(n,v)*v);
    float3 rho=m.base*(1-m.metal),f0=mix(float3(.04f),m.base,m.metal);
    float a=max(.0016f,m.rough*m.rough),a2=a*a;
    float nv=max(.035f,dot(n,v));
    float3 origin=x+geom*.001f;
    uint key=ptHash(pixel.x*0x9e3779b9u^ptHash(pixel.y+0x632be5abu));
    GearTraced sum={0,0,0};
    for(uint s=0;s<args.y;s++){
        uint i=args.x*args.y+s;
        uint rng=ptHash(key^(i*0x85ebca6bu));
        float2 shift=ptPair(rng),turn=ptPair(rng),spin=ptPair(rng);
        float2 lattice=float2(float(i)*.7548776662f,float(i)*.5698402910f);
        sum.lamps+=gearLamp(x,geom,n,v,rho,f0,a2,i%4,fract(shift+lattice),w.room,w.scene);
        float2 u=fract(turn+lattice);
        float3 d=ptCosine(n,u);
        if(dot(d,geom)>0)sum.diffuse+=rho*gearIncoming(w,origin,d,fract(spin+lattice.yx),i/4%4);
        // Sample the half vector from D. Weight: F G2 (v.h) / (n.v n.h).
        float2 g=fract(spin+lattice);
        float cos2=(1-g.x)/(1+(a2-1)*g.x),sin1=sqrt(max(0.f,1-cos2));
        float3 t=normalize(cross(abs(n.y)<.99f?float3(0,1,0):float3(1,0,0),n));
        float3 hv=normalize(t*(sin1*cos(6.2831853f*g.y))+cross(n,t)*(sin1*sin(6.2831853f*g.y))+n*sqrt(cos2));
        float3 l=reflect(-v,hv);
        float nl=dot(n,l),nh=saturate(dot(n,hv)),vh=saturate(dot(v,hv));
        if(nl>0 && dot(l,geom)>0 && nh>0){
            float vis=.5f/max(.001f,nl*sqrt(nv*nv*(1-a2)+a2)+nv*sqrt(nl*nl*(1-a2)+a2));
            float3 fresnel=f0+(1-f0)*powr(1-vh,5.f);
            sum.specular+=fresnel*(4*nl*vis*vh/nh)*gearIncoming(w,origin,l,fract(shift+lattice.yx),i/16%4);
        }
    }
    float k=1.f/float(max(1u,args.y));
    return {sum.lamps*k,sum.diffuse*k,sum.specular*k};
}
// The traced color, or one part of it for the debug views 2, 3 and 4.
inline float3 gearShown(GearTraced t,uint view) {
    return view==2?t.lamps:view==3?t.diffuse:view==4?t.specular:t.lamps+t.diffuse+t.specular;
}

// What one fully covered pixel saw, for fitting the native shader to the
// tracer. The traced parts sum every pass, `lamps.w` counting them. The
// native terms are gearTerms after their scale; `extra` holds a one, where the
// vertex occlusion was, the fighter's floor contact (the rest of the native product),
// the mesh and which fighter (its p[2].y); `weights` the barycentrics and
// the nearest depth's key.
struct GearRecord {
    float4 lamps, diffuse, specular;
    half4 nativeDiffuse, nativeSpecular, nativeLamps, extra;
    uint4 vertices;
    float4 weights;
};
// These fragment functions write device memory, so every surface under a
// pixel runs them, hidden ones too, before the depth test. A pass with
// `record` 2 keeps the nearest depth of each pixel in `weights.w`; passes
// with `record` 1 then take only the fragment at that depth.
inline bool gearSeen(device GearRecord *records,uint2 pixel,float depth,uint mode) {
    // The raster order group serialises a pixel's fragments: no atomics.
    device uint *key=(device uint*)&records[pixel.y*1920+pixel.x].weights+3;
    uint nearest=~as_type<uint>(depth);
    if(mode==2){
        *key=max(*key,nearest);
        return false;
    }
    return *key==nearest;
}
inline void gearRecord(device GearRecord *records,uint2 pixel,GearTraced traced,GearTerms t,float factor,
                       uint3 vertices,uint mesh,float who,float3 bary) {
    device GearRecord &r=records[pixel.y*1920+pixel.x];
    r.lamps+=float4(traced.lamps,1);
    r.diffuse+=float4(traced.diffuse,0);
    r.specular+=float4(traced.specular,0);
    r.nativeDiffuse=half4(half3(t.diffuse*t.scale),1);
    r.nativeSpecular=half4(half3(t.specular*t.scale),1);
    r.nativeLamps=half4(half3(t.lamps*t.scale),1);
    r.extra=half4(1.h,half(factor),half(mesh),half(who));
    r.vertices=uint4(vertices,mesh+1);
    r.weights.xyz=bary;
}

fragment half4 kiteTrace(VMOut in [[stage_in]],constant float4 *p [[buffer(0)]],
                         texture2d_array<float> grains [[texture(0)]],
                         texture3d<half> probes [[texture(2)]],
                         texture2d<float> surfaces [[texture(3)]],
                         texture2d<float> colors [[texture(4)]],
                         texture2d<float> details [[texture(5)]],
                         texture3d<half> fixtures [[texture(6)]],
                         texturecube<half> cube [[texture(7)]],
                         texture2d_array<float> worldColors [[texture(8)]],
                         constant RigLight &light [[buffer(1)]],depth2d<float> atlas [[texture(9)]],
                         texture2d<float> finish [[texture(10)]],texture2d_array<float> worldData [[texture(11)]],
                         constant float4 *room [[buffer(8)]],constant half4 *weights [[buffer(9)]],
                         GearScene scene [[buffer(10)]],device const GearPosed *posed [[buffer(11)]],
                         device const uint *triangles [[buffer(12)]],constant uint4 &args [[buffer(13)]],
                         device GearRecord *records [[buffer(14),raster_order_group(0)]],
                         device const uint *indices [[buffer(15)]],
                         uint prim [[primitive_id]],float3 bary [[barycentric_coord]],
                         uint coverage [[sample_mask]]) {
    uint2 pixel=uint2(in.position.xy);
    if(args.z==2)gearSeen(records,pixel,in.position.z,2u);
    if(in.finish.z==1) return half4(half3(counter(in.local,p)),1.h);
    KiteSurface s=kiteSurface(in,p,grains,colors,details);
    float3 geom=normalize(cross(dfdx(s.world),dfdy(s.world)));
    if(dot(geom,s.view)<0)geom=-geom;
    GearWorld w={surfaces,probes,finish,worldColors,worldData,weights,room,scene,posed,triangles};
    GearTraced traced=gearTrace(w,s.m,s.view,s.world,geom,pixel,args);
    float3 c=gearShown(traced,args.w);
    if(args.z==1 && gearSeen(records,pixel,in.position.z,1u) && coverage==0xfu){
        float lit=rigVisibility(atlas,light,s.world,s.normal);
        GearTerms t=gearTerms(s.m,s.view,s.world,p,probes,fixtures,cube,lit,room);
        uint3 k=uint3(indices[3*prim],indices[3*prim+1],indices[3*prim+2]);
        gearRecord(records,pixel,traced,t,1,k,0,0,bary);
    }
    return half4(half3(c+kiteFlash(s,in,p)),1.h);
}

fragment half4 kilnTrace(VMOut in [[stage_in]],constant float4 *p [[buffer(0)]],
                         texture2d_array<float> grains [[texture(0)]],
                         texture2d<half> world [[texture(1)]],
                         texture3d<half> probes [[texture(2)]],
                         texture2d<float> surfaces [[texture(3)]],
                         texture2d<float> colors [[texture(4)]],
                         texture2d<float> details [[texture(5)]],
                         texture3d<half> fixtures [[texture(6)]],
                         texturecube<half> cube [[texture(7)]],
                         texture2d_array<float> worldColors [[texture(8)]],
                         constant RigLight &light [[buffer(1)]],depth2d<float> atlas [[texture(9)]],
                         texture2d<float> finish [[texture(10)]],texture2d_array<float> worldData [[texture(11)]],
                         constant float4 *room [[buffer(8)]],constant half4 *weights [[buffer(9)]],
                         GearScene scene [[buffer(10)]],device const GearPosed *posed [[buffer(11)]],
                         device const uint *triangles [[buffer(12)]],constant uint4 &args [[buffer(13)]],
                         device GearRecord *records [[buffer(14),raster_order_group(0)]],
                         device const uint *near [[buffer(16)]],device const uint *far [[buffer(17)]],
                         texture2d_array<half> markColor [[texture(12)]],texture2d_array<half> markSurface [[texture(13)]],
                         texture3d<half> lost [[texture(14)]],
                         constant uint4 &scars [[buffer(20)]],
                         uint prim [[primitive_id]],float3 bary [[barycentric_coord]],
                         uint coverage [[sample_mask]]) {
    KilnSurface s=kilnSurface(in,p,grains,colors,details);
    bool mirror=in.finish.w>=32;
    float3 geom=normalize(cross(dfdx(in.eye),dfdy(in.eye)));
    if(dot(geom,s.view)<0)geom=-geom;
    GearWorld w={surfaces,probes,finish,worldColors,worldData,weights,room,scene,posed,triangles};
    uint2 pixel=uint2(in.position.xy);
    GearTraced traced=gearTrace(w,s.m,s.view,in.eye,geom,pixel,args);
    float3 c=gearShown(traced,args.w);
    float lit=rigVisibility(atlas,light,in.eye,normalize(in.normal));
    GearTerms t=gearTerms(s.m,s.view,in.eye,p,probes,fixtures,cube,lit,room);
    if(args.z!=0 && !mirror && gearSeen(records,pixel,in.position.z,args.z) && coverage==0xfu){
        // The far mesh beyond 6.5 m, as in neu_viewmodel_fighter_mesh().
        bool distant=p[14].x>6.5f;
        device const uint *index=distant?far:near;
        uint3 k=uint3(index[3*prim],index[3*prim+1],index[3*prim+2]);
        float contact=.46f+.54f*smoothstep(.02f,.58f,in.eye.y-botFloor(p));
        gearRecord(records,pixel,traced,t,contact,k,distant?2u:1u,p[2].y,bary);
    }
    float shade=kilnTrimShade(t,in,p,room,probes,lost);
    return half4(half3(kilnFinish(c,s,in,p,cube,world,surfaces,worldColors,markColor,markSurface,scars,shade)),1.h);
}

// What a posed fighter leaves of the light on the floor, for training its
// shadow (caster.metal). One thread per texel of its tile, nine floats:
//   0-3 of each ceiling bank around the fighter, with no walls in the way
//   4-5 the room's bounced light with the fighter, and without
//   6-7 all banks past the walls with the fighter, and without
//   8   what the game leaves (teamShadow)
// Both of a pair take the same samples. A texel off the fighter's floor, or
// behind a wall from it, keeps -1. args: seed, samples of each.
kernel void casterTruth(device float *out [[buffer(0)]],device float *light [[buffer(1)]],constant half4 *weights [[buffer(2)]],
                        device const GearPosed *posed [[buffer(3)]],device const uint *triangles [[buffer(4)]],
                        constant uint4 &args [[buffer(5)]],constant float4 *p [[buffer(8)]],
                        constant float4 *room [[buffer(9)]],GearScene scene [[buffer(10)]],
                        texture2d<float> surfaces [[texture(0)]],texture3d<half> probes [[texture(1)]],
                        texture2d<half> shadow [[texture(2)]],texture3d<half> fixtures [[texture(3)]],
                        texture2d<float> finish [[texture(4)]],
                        texture2d_array<float> colors [[texture(5)]],texture2d_array<float> data [[texture(6)]],
                        uint tid [[thread_position_in_grid]]) {
    if(tid==0){
        CasterLight l=casterLight(p,room,probes,fixtures);
        for(int j=0;j<4;j++)for(int k=0;k<3;k++)light[3*j+k]=l.bank[j][k];
        light[12]=l.ambient;
    }
    GearWorld w={surfaces,probes,finish,colors,data,weights,room,scene,posed,triangles};
    uint side=shadow.get_height()/2;
    float2 root=p[1].xy,texel=float2(tid%side,tid/side);
    float2 middle=((texel+.5f)/float(side)*2-1)*CASTER_REACH;
    float floor=botFloor(p);
    device float *to=out+9*tid;
    for(int k=0;k<9;k++)to[k]=-1;
    if(any(abs(root+middle)>float2(yardX,yardZ)) || abs(deckHeight(root+middle)-floor)>.03f)return;
    if(yardHidden(float3(root.x,floor+.16f,root.y),float3(middle.x,-.15f,middle.y),room))return;
    constexpr float3 up=float3(0,1,0);
    float2 corner=metal::floor(root/float2(5,6)-float2(.5f,0))*float2(5,6)+float2(2.5f,0);
    uint key=ptHash(tid*0x9e3779b9u^ptHash(args.x+0x632be5abu));
    float with[4]={0,0,0,0},open[4]={0,0,0,0},bounced[2]={0,0},all[2]={0,0};
    for(uint s=0;s<args.y;s++){
        uint rng=ptHash(key^(s*0x85ebca6bu));
        float2 lattice=float2(float(s)*.7548776662f,float(s)*.5698402910f);
        float2 at=ptPair(rng),turn=ptPair(rng),spin=ptPair(rng);
        // Anywhere in the texel: the tile is read with a linear filter.
        float2 q=root+middle+(fract(at+lattice.yx)-.5f)*2*CASTER_REACH/float(side);
        float3 x=float3(q.x,floor,q.y),origin=x+up*.001f;
        float2 u=fract(turn+lattice);
        for(int j=0;j<4;j++){
            // The points of gearLamp, of a bank whose tubes both burn.
            float2 c=corner+float2(5*(j&1),6*(j/2));
            float3 d=float3(c.x+(u.x<.5f?-.125f:.125f)+.16f*(fract(u.x*2)-.5f),5.26f,c.y+2.68f*(u.y-.5f))-origin;
            float len=length(d),e=d.y*d.y/(len*len*len*len);
            open[j]+=e;
            if(gearHit(scene,origin,d/len,len,true).t<0)with[j]+=e;
        }
        float lamp=dot(gearLamp<false>(x,up,up,up,1,0,0,s%4,u,room,scene),PART_LUMA);
        all[1]+=lamp;
        if(lamp>0)all[0]+=dot(gearLamp<true>(x,up,up,up,1,0,0,s%4,u,room,scene),PART_LUMA);
        float3 d=ptCosine(up,fract(spin+lattice));
        float room_light=dot(gearIncoming<false>(w,origin,d,u.yx,s/4%4),PART_LUMA);
        bounced[1]+=room_light;
        bounced[0]+=gearHit(scene,origin,d,1.e4f,true).t<0?room_light
                                                        :dot(gearIncoming<true>(w,origin,d,u.yx,s/4%4),PART_LUMA);
    }
    for(int j=0;j<4;j++)to[j]=with[j]/open[j];
    for(int k=0;k<2;k++){
        to[4+k]=bounced[k]/float(args.y);
        to[6+k]=all[k]/float(args.y);
    }
    to[8]=teamShadow(root+middle,room,shadow);
}
