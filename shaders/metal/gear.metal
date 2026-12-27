inline float3 eyeToWorldDir(float3 v,constant float4 *p) {
    float f=v.z*p[3].y-v.y*p[3].x;
    return float3(v.x*p[0].w+f*p[0].z,v.y*p[3].y+v.z*p[3].x,f*p[0].w-v.x*p[0].z);
}
inline float gearFresnel(float cosine) {
    float x=1.f-saturate(cosine);
    return (x*x)*(x*x)*x;
}
// GGX with Schlick Fresnel and a separable Smith approximation.
inline float3 vmLight(float3 n,float3 v,float3 l,float3 albedo,float3 f0,float a,float specWeight) {
    float3 h=(l+v)*rsqrt(max(1.e-8f,dot(l+v,l+v)));
    float nl=saturate(dot(n,l)),nv=max(.045f,dot(n,v)),nh=saturate(dot(n,h));
    float a2=a*a,d=nh*nh*(a2-1)+1;
    float k=(a+2.f*sqrt(a)+1.f)*.125f;
    float visibility=.25f/((nl*(1-k)+k)*(nv*(1-k)+k));
    float3 fresnel=f0+(1-f0)*gearFresnel(dot(h,v));
    return nl*.31831f*((1-fresnel)*albedo+specWeight*fresnel*visibility*a2/(d*d));
}

// A single world-space HDR probe for the player and the visible rigs. It sees
// the live architecture, shutter, displays and cover, without recursive draws.
template<bool neural>
inline void reflectYard(uint i,constant half4 *weights,constant float4 *p,texture2d<float> map,texture3d<half> probes,
                        texture2d<float> finish,texture2d_array<float> colors,texture2d_array<float> data,
                        texturecube<half,access::write> cube) {
    uint w=cube.get_width(),face=i/(w*w);
    uint2 xy=uint2(i%w,i/w%w);
    float2 q=(float2(xy)+.5f)*(2.f/float(w))-1.f;
    float3 d;
    switch(face){
        case 0:d=float3(1,-q.y,-q.x);break;
        case 1:d=float3(-1,-q.y,q.x);break;
        case 2:d=float3(q.x,1,q.y);break;
        case 3:d=float3(q.x,-1,-q.y);break;
        case 4:d=float3(q.x,-q.y,1);break;
        default:d=float3(-q.x,-q.y,-1);break;
    }
    Ray r=ray(float3(p[0].x,1.5f+cameraFloor(p),p[0].y),normalize(d));
    Hit h=yardArchitecture(r,p);
    float4 tex;
    float3 c=shade<neural>(yardLight<true>(r,h,p,map,probes,finish,colors,data,0.f,tex),weights);
    cube.write(half4(half3(clamp(c,0.f,4.f)),1.h),xy,face);
}
kernel void gearReflection(constant half4 *weights,constant float4 *p,
    texture2d<float> map [[texture(0)]],texture3d<half> probes [[texture(1)]],
    texture2d<float> finish [[texture(4)]],texture2d_array<float> colors [[texture(5)]],
    texture2d_array<float> data [[texture(6)]],texturecube<half,access::write> cube [[texture(7)]],
    uint i [[thread_position_in_grid]]) {
    reflectYard<true>(i,weights,p,map,probes,finish,colors,data,cube);
}
kernel void gearReflectionPlain(constant half4 *weights,constant float4 *p,
    texture2d<float> map [[texture(0)]],texture3d<half> probes [[texture(1)]],
    texture2d<float> finish [[texture(4)]],texture2d_array<float> colors [[texture(5)]],
    texture2d_array<float> data [[texture(6)]],texturecube<half,access::write> cube [[texture(7)]],
    uint i [[thread_position_in_grid]]) {
    reflectYard<false>(i,weights,p,map,probes,finish,colors,data,cube);
}

// The plane in which a mark lies on the undeformed mesh, by the largest axis
// of its normal.
inline float2 gearPlane(float3 p,float3 an) {
    return an.y>max(an.x,an.z)?p.zx:an.x>an.z?p.zy:p.xy;
}
// The layers of the fine grain (mesh.c) and the metres that a tile of each is
// wide: coated and bare metal, moulded plastic and rubber, cloth, leather.
enum Grain : uint { Hard, Moulded, Woven, Hide };
constant float GRAIN_METRES[]={.12f,.09f,.045f,.06f};
struct GearMaterial {
    float3 base, normal;
    float rough, metal, ao;
    // How much of this is paint that takes the team's colour.
    float paint;
};
// The surface of the weapon or of a robot, from the atlas of the asset, which
// tools/gear_atlas.py writes:
//   colors   base colour | roughness
//   details  normal X, Y in the frame below, 128 being 0 | occlusion | kind
// Kind is 0 for the team's paint, 1/2 for all else that is no metal, 1 for
// metal. `grain` is the layer of the fine grain and the metres that the atlas
// is wide here. Near the eye a texel of the atlas is larger than a pixel, and
// the grain goes on where it ends. Its mips are neutral, so it needs no fading.
inline GearMaterial gearMaterial(float2 uv,float3 pos,float3 normal,float2 grain,
    texture2d<float> colors,texture2d<float> details,texture2d_array<float> grains) {
    float2 dx=dfdx(uv),dy=dfdy(uv);
    float3 x=dfdx(pos),y=dfdy(pos),n=normalize(normal);
    // The atlas, read once.
    constexpr sampler chart(filter::linear,mip_filter::linear,address::clamp_to_edge,max_anisotropy(4));
    float4 pigment=colors.sample(chart,uv),detail=details.sample(chart,uv);
    uint layer=uint(grain.x);
    float repeat=grain.y/GRAIN_METRES[layer];
    float footprint=max(dot(dx,dx),dot(dy,dy))*(repeat*repeat);
    constexpr sampler tile(filter::linear,mip_filter::linear,address::repeat);
    float4 fine=grains.sample(tile,uv*repeat,layer,level(.5f*log2(max(1.e-12f,footprint))+9.f))-128.f/255.f;
    float2 xy=detail.xy*(255.f/127.f)-128.f/127.f;
    float2 slope=xy*rsqrt(max(.06f,1-dot(xy,xy)))+fine.xy;
    // Cotangent frame follows animated joints, including reflected instances
    // and charts that are mirrored in the atlas.
    float3 a=cross(y,n),b=cross(n,x);
    float3 t=a*dx.x+b*dy.x,bt=a*dx.y+b*dy.y;
    float scale=rsqrt(max(1.e-20f,max(dot(t,t),dot(bt,bt))));
    float handedness=dot(b,y)<0?-1.f:1.f;
    n=normalize(n+(t*slope.x+bt*slope.y)*(scale*handedness));
    return {pigment.rgb*(1+fine.a),n,clamp(pigment.a+.5f*fine.b,layer>=Woven?.64f:.14f,.96f),
        saturate(2*detail.a-1),detail.b,saturate(1-2*detail.a)};
}

// One stable light projection per articulated rig. Project along the
// blended ceiling direction, keeping depth linear in metres and Y up.
struct RigLight {
    float4 centerSpan;
    float4 slopeOrigin;
    float4 resolution;
};
struct RigDepth { float4 position [[position]]; };
inline float4 rigClip(float3 world,constant RigLight &l) {
    float3 q=(world-l.centerSpan.xyz)/l.centerSpan.w;
    return float4(2.f*(q.xz-q.y*l.slopeOrigin.xy),.5f-q.y,1);
}
inline float rigVisibility(depth2d<float> atlas,constant RigLight &l,float3 x,float3 normal) {
    float size=l.resolution.x;
    if(size<=0)return 1;
    float texel=l.centerSpan.w/size;
    float3 light=normalize(float3(l.slopeOrigin.x,1,l.slopeOrigin.y));
    float grazing=1-saturate(dot(normal,light));
    float3 q=rigClip(x+normal*texel*(.45f+1.12f*grazing),l).xyz;
    float2 pixel=(q.xy*float2(.5f,-.5f)+.5f)*size;
    float edge=min(min(pixel.x,pixel.y),size-max(pixel.x,pixel.y));
    if(edge<2.f || q.z<=0 || q.z>=1)return 1;
    float2 inv=1.f/float2(atlas.get_width(),atlas.get_height());
    float2 uv=(pixel+l.slopeOrigin.zw)*inv;
    constexpr sampler pcf(filter::linear,address::clamp_to_edge,compare_func::less_equal);
    // Four bilinear comparisons. Keep even the outer taps in this tile.
    float2 a=float2(.91f,.38f)*inv,b=float2(-.38f,.91f)*inv;
    float z=q.z-(.77f+grazing*.85f)/size;
    float lit=atlas.sample_compare(pcf,uv-a,z)+atlas.sample_compare(pcf,uv+a,z)
             +atlas.sample_compare(pcf,uv-b,z)+atlas.sample_compare(pcf,uv+b,z);
    return mix(1.f,lit*.25f,smoothstep(2.f,6.f,edge));
}

// The light gearLight sums, kept apart: room light on the diffuse and the
// specular lobe, and the four nearest ceiling banks. `scale` is the
// material's own occlusion and the rig shadow on the room light. `room` is
// the world's argument buffer. Armor and the weapon read the same circuits
// as the walls, so both dim under a dead lamp.
struct GearTerms {
    float3 diffuse, specular, lamps;
    float scale;
};
inline GearTerms gearTerms(GearMaterial m,float3 v,float3 x,constant float4 *p,
    texture3d<half> probes,texture3d<half> fixtures,texturecube<half> cube,float visibility,
    constant float4 *room) {
    float3 n=m.normal;
    float3 diffuse=m.base*(1-m.metal),f0=mix(float3(.04f),m.base,m.metal);
    float3 r=reflect(-v,n);
    float rough=m.rough;
    float nv=saturate(dot(n,v));
    float rim=gearFresnel(nv);
    float3 fresnel=f0+(max(f0,1-rough)-f0)*rim;
    float4 probe=relight(probes,bounce(probes,x,p[2].x),x,room,0u);
    float3 bounceLight=probe.rgb;
    // Keep the other ceiling banks and the bounced component in shade.
    // Muzzle flashes and emissive readouts are added outside this function.
    float direct=.23f+.77f*visibility;
    GearTerms t;
    // The traced grid holds all of the room's light but the banks'. The other
    // one leaves some of it to a constant.
    bool traced=tracedGrid(probes);
    if(traced)bounceLight*=mix(RING_LEVEL,STRIP_LEVEL,probe.a);
    t.diffuse=diffuse*(traced?.03f+BOUNCE_SCALE*bounceLight:.15f+.083f*n.y+2.55f*bounceLight);
    constexpr sampler smooth(filter::linear,mip_filter::linear,address::clamp_to_edge);
    // The mip width follows the GGX lobe. Keep painted plates and exposed
    // metal distinct from fabric, even where their base colours match.
    float polish=saturate((.80f-rough)*2.5f);
    float4 env=float4(cube.sample(smooth,r,level(.65f+4.8f*rough*rough)));
    t.specular=fresnel*((traced?.01f:.042f)+env.rgb*(1.8f+1.4f*polish)+bounceLight);
    if(traced){
        // The camera probe sees the actual decoded colours on either side
        // of a nearby rig. Filter a broad cone around the surface normal,
        // fading to the local irradiance grid outside the camera's room.
        float3 delta=x-float3(p[0].x,1.5f+cameraFloor(p),p[0].y);
        float local=1.f-smoothstep(4.f,49.f,dot(delta,delta));
        float3 fill=float3(cube.sample(smooth,n,level(4.35f)).rgb);
        fill=min(fill,.6f)*local;
        t.diffuse+=diffuse*fill*1.65f;
        // The Radiance cube stores hit distance in alpha. Project the
        // reflection from the surface back into that cube for the narrow
        // coat lobe. Limit the shift where the camera is against a wall.
        if(polish>0.f){
            float3 tangent=delta-r*dot(delta,r);
            float3 coatRay=r+tangent*(local/max(env.a,1.5f+length(tangent)));
            float coat=polish*(.48f+.52f*saturate(m.paint+m.metal));
            float reflectance=coat*(.055f+.945f*rim);
            float3 reflection=float3(cube.sample(smooth,coatRay,level(.5f+1.6f*rough)).rgb);
            t.diffuse*=1.f-reflectance;
            t.specular=t.specular*(1.f-reflectance)+reflection*(3.f*reflectance);
        }
        t.specular+=fill*(.065f+.58f*rim)*(1.f-m.metal);
    }
    t.lamps=0;
    float3 uv=(x+float3(yardX,0,yardZ))/float3(2*yardX,yardH,2*yardZ);
    uv.z=.5f*(clamp(uv.z,.0032f,.9968f)+p[2].x);
    float4 vis=float4(fixtures.sample(smooth,uv,level(0)));
    int2 cell=int2(floor(x.xz/float2(5,6)-float2(.5f,0)));
    float gloss=rough*(1.f-.21f*polish);
    float a=gloss*gloss;
    float2 follow=r.xy/(dot(r.xy,r.xy)+.2f*rough*rough);
    for(int j=0;j<4;j++){
        int2 ix=cell+int2(j%2,j/2);
        float2 center=float2(ix)*float2(5,6)+float2(2.5f,0);
        float3 d=float3(center.x,5.26f,center.y)-x;
        float energy=vis[(ix.x&1)+2*(ix.y&1)]*fixtureEdge(d.xz);
        if(anyOutage(room))energy*=bankPower(bankOut(center,room));
        if(energy<=0.f || dot(n,d)+1.34f*abs(n.z)<=0.f)continue;
        // Closest point to the reflection ray on the 2.68 m strip.
        // Spread GGX over its finite length to avoid pinprick highlights.
        // Seen square on, the ray runs along the strip, and its closest point
        // would jump from end to end with the least change of the normal. The
        // wider the lobe, the less it follows the ray.
        float along=dot(d.xy,follow);
        float3 lamp=d;
        lamp.z+=clamp(along*r.z-d.z,-1.34f,1.34f);
        float inv=rsqrt(.45f+dot(d,d));
        float width=.15f*inv;
        float3 l=normalize(lamp);
        float3 brdf=vmLight(n,v,l,diffuse,f0,min(1.f,a+width),a/(a+.66f*inv));
        t.lamps+=fixtureLamp(center)*brdf*(39.f*energy*inv*inv*inv*d.y*direct);
    }
    if(traced)t.lamps*=BANK_LEVEL;
    t.scale=m.ao*(.79f+.21f*visibility);
    return t;
}
// `response` weights the three terms at this point of the mesh.
inline float3 gearLight(GearTerms t,float3 response=float3(1)) {
    return (t.diffuse*response.x+t.specular*response.y+t.lamps*response.z)*t.scale;
}
inline float3 gearLight(GearMaterial m,float3 v,float3 x,constant float4 *p,
    texture3d<half> probes,texture3d<half> fixtures,texturecube<half> cube,float visibility,
    constant float4 *room) {
    return gearLight(gearTerms(m,v,x,p,probes,fixtures,cube,visibility,room));
}
