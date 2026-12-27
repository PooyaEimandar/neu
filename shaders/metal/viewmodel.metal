// During a reload the old magazine leaves at 30%, the swap happens at
// maximum withdrawal and the replacement seats at 70%. Firing remains
// locked by the simulation until the full animation has completed.
inline float magazineRounds(constant float4 *p) {
    float remaining=p[3].w;
    return remaining>0.f && remaining<=.5f ? 12.f : p[9].x;
}
// Whether p lies on one of the segments in mask of a seven-segment digit.
inline bool digitSegments(float2 p, int mask) {
    float2 a=abs(p);
    int h=p.y>.5f?1:p.y<-.5f?8:64;
    int v=p.x<0?(p.y>0?32:16):(p.y>0?2:4);
    return ((mask&h) && a.x<.44f && min(abs(a.y-.88f),a.y)<.094f)
        || ((mask&v) && abs(a.x-.45f)<.092f && abs(a.y-.44f)<.37f);
}
inline bool segmentDigit(float2 p, int number) {
    const int segments[]={63,6,91,79,102,109,125,7,127,111};
    return digitSegments(p,segments[clamp(number,0,9)]);
}
// A liquid crystal behind glass: the segments that are off can still be made out.
inline float3 counter(float3 hit,constant float4 *p) {
    float2 q=float2(hit.x,hit.y-.0708f)/float2(.0095f,.0077f);
    float3 back=float3(.0024f,.0075f,.0115f)*(1.f+.55f*q.y);
    if(p[3].w>.3f && p[3].w<.7f) return back;
    int count=int(magazineRounds(p));
    bool tens=q.x<-1.82f;
    float2 digit=q+float2(tens?2.55f:1.09f,0);
    bool cell=digitSegments(digit,127), lit=segmentDigit(digit,tens?count/10:count%10);
    if(q.x>.16f && q.x<3.28f && abs(q.y)<.66f) {
        float pos=(q.x-.16f)/.26f;
        cell=fract(pos)<.64f && abs(q.y)<.32f+.1f*floor(pos*.33f);
        lit=cell && pos<float(count);
    }
    float3 ink=count<=3?float3(1.75f,.29f,.045f):float3(.065f,1.31f,1.54f);
    return lit?ink:cell?back*1.9f:back;
}

// A tileable 2K detail map generated once on the GPU. R/G encode surface
// slope, B contains roughness variation and A isolates abrasion streaks.
inline float vmNoise(uint2 xy) {
    uint q=xy.x*1597334677u+xy.y*3812015801u;
    q=(q^(q>>16))*0x7feb352du;
    q=(q^(q>>15))*0x846ca68bu;
    return float(q^(q>>16))*(1.f/4294967296.f);
}
kernel void materialMap(texture2d<half,access::write> dst [[texture(0)]],
                        uint i [[thread_position_in_grid]]) {
    uint2 xy=uint2(i%2048,i/2048);
    float grain=vmNoise(xy);
    float line=vmNoise(uint2(xy.x/32,xy.y));
    float nick=0;
    for(int k=0;k<4;k++){
        uint2 b=uint2(xy.x+k*291,xy.y+(xy.x*(1+5*k))/16);
        float v=vmNoise(uint2((b.x&2047)/64,b.y&2047));
        nick=max(nick,smoothstep(.973f,.998f,v));
    }
    dst.write(half4(grain,vmNoise(xy.yx+49),.59f*grain+.22f*line+.19f*vmNoise(xy/5),nick),xy);
}

// A mesh vertex as the rigs read it: bind position and joint, rest normal,
// its place in the atlas, the surface and the round, the layer of the fine
// grain and the metres that the atlas is wide here. `base` is the material's
// colour and metallic: only the tracer's bounces read it, the atlas holds what
// is drawn.
struct VMVertex {
    float4 bind,base;
    float3 normal;
    float2 uv,finish,grain;
    uint response;
};
// The GPU form of neu_mesh_pack() (mesh.h): 16 materials of two float4, then
// six words a vertex. Positions are the loader's floats.
constant uint MESH_HEADER=64;
inline VMVertex vmVertex(device const uint2 *mesh,uint i) {
    device const float4 *materials=(device const float4*)mesh;
    device const uint2 *w=mesh+MESH_HEADER+3*i;
    uint2 a=w[0],b=w[1],c=w[2];
    // The octahedron, with its lower half unfolded.
    float2 o=float2(int2(int(b.y<<18),int(b.y<<4))>>18)*(1.f/8191.f);
    float3 n=float3(o,1-abs(o.x)-abs(o.y));
    float fold=max(-n.z,0.f);
    n.xy-=copysign(float2(fold),n.xy);
    uint m=2*((c.y>>24)&15u);
    VMVertex v;
    v.bind=float4(as_type<float2>(a),as_type<float>(b.x),float(c.y>>28));
    v.normal=normalize(n);
    v.uv=float2(c.x&65535u,c.x>>16)*(1.f/65535.f);
    v.base=materials[m];
    v.finish=float2(materials[m+1].y,float(b.y>>28));
    v.grain=materials[m+1].zw;
    v.response=c.y&0xffffffu;
    return v;
}
struct VMOut {
    // The robots' colour is drawn where its depth equals that of the pass
    // before. Two pipelines may round the same sum in two ways, and then the
    // room shows through a triangle.
    float4 position [[position,invariant]];
    float3 local,eye,normal,rest,response;
    float2 uv;
    // The fine grain, the surface, and the part.
    float4 finish [[flat]];
};
// The learned weights of the room diffuse, room specular and lamp terms of
// gearLight at this vertex, fitted to the gear tracer (neu/render/response.h):
// one byte each, 24 codes per octave, 192 being one. The light network
// (gearLights) moves them with the pose and the lamps: per part, `light`
// holds its coefficients for each term, and `code` the vertex's own three
// numbers and a one.
inline float3 gearResponse(VMVertex src,uint code,device const half4 *light) {
    uint q=src.response;
    float4 c=unpack_snorm4x8_to_float(code);
    light+=3*uint(src.bind.w);
    float3 u=(float3(uint3(q,q>>8,q>>16)&255u)-192.f)*(M_LN2_F/24.f)
            +float3(dot(c,float4(light[0])),dot(c,float4(light[1])),dot(c,float4(light[2])));
    return exp(clamp(u,-6.f,3.f));
}
inline float3 hinge(float3 v,float roll,float pitch,float yaw) {
    v.xy=rotate2(v.xy,roll);
    v.zy=rotate2(v.zy,pitch);
    v.zx=rotate2(v.zx,yaw);
    return v;
}
// A shared weapon transform keeps the bore, both wrists and the shot origin
// together. Sway trails the camera only at the hip. ADS stays on the aim ray.
struct KitePose {
    float3 angles, offset;
    float time, ads, cant;
};
inline KitePose kitePose(constant float4 *p) {
    float t=1-p[3].w, age=p[9].w, walk=p[3].z, stride=p[9].z;
    float ads=smoothstep(0.f,1.f,p[9].y), hip=1-ads;
    float cant=smoothstep(.015f,.265f,t)*(1-smoothstep(.715f,.995f,t));
    float seat=smoothstep(.65f,.70f,t)*(1-smoothstep(.70f,.78f,t));
    float kick=(.48f+.52f*smoothstep(0.f,1.f,age))*(1-smoothstep(1.f,6.f,age));
    float recover=smoothstep(4.f,6.f,age)*(1-smoothstep(6.f,10.f,age));
    float bob=stride*sin(walk), step=stride*sin(2*walk);
    float breath=p[13].y;
    float2 lag=p[14].zw;
    float roll=(.029f+.014f*bob-.029f*lag.x)*hip-.685f*cant+.018f*seat-.014f*kick;
    float yaw=(-.142f-.018f*lag.x+.004f*bob)*hip-.186f*cant+.0035f*kick;
    float pitch=(.056f-.016f*lag.y+.003f*step)*hip+.09f*cant+.014f*seat
              +(.032f*kick-.005f*recover)*(1-.7f*ads);
    float3 offset=mix(float3(.217f-.008f*bob-.003f*lag.x,
                      -.216f-.0045f*step+.0024f*breath-.003f*lag.y,.132f+.002f*step),
                      float3(0,-.118f,.113f),ads);
    offset+=float3(.06f,.138f,.091f)*cant+float3(-.004f,.009f,.003f)*seat;
    offset+=float3(-.002f,.003f,-.031f)*kick+float3(0,-.001f,.003f)*recover;
    if(p[7].w>0){
        float down=smoothstep(0.f,.82f,p[7].w);
        roll-=down*.75f;
        pitch-=down*.41f;
        offset+=float3(.15f,-.55f,-.06f)*down;
    }
    return {float3(roll,pitch,yaw),offset,t,ads,cant};
}
inline float3 kiteRotate(float3 v,KitePose k) {
    return hinge(v,k.angles.x,k.angles.y,k.angles.z);
}
// Pose distal segments before proximal ones, rotating normals with the
// skin. Weights use the undeformed position to blend across each crease.
inline void fingerBend(thread float3 &v,thread float3 &n,float2 pivot,float angle) {
    v.xy=rotate2(v.xy-pivot,angle)+pivot;
    n.xy=rotate2(n.xy,angle);
}
inline void fingerCurl(thread float3 &v,thread float3 &n,float2 pivot,float angle) {
    v.zx=rotate2(v.zx-pivot,angle)+pivot;
    n.zx=rotate2(n.zx,angle);
}
inline void supportPose(thread float3 &v,thread float3 &n,uint part,float t,float recoil) {
    float grip=smoothstep(.072f,.286f,t)*(1-smoothstep(.735f,.954f,t));
    float pull=smoothstep(.30f,.49f,t)*(1-smoothstep(.53f,.70f,t));
    float reach=part==3?smoothstep(.185f,.448f,v.z):1.f;
    if(part!=1) {
        float release=4*grip*(1-grip);
        if(part>=5) {
            float i=float(part-5), x=v.x;
            float lag=.008f*i;
            // Release from the little finger out. Close the index first.
            float open=smoothstep(.019f+lag,.128f+lag,t)*(1-smoothstep(.196f-lag,.288f-lag,t))
                      +smoothstep(.713f+lag,.783f+lag,t)*(1-smoothstep(.882f-lag,.985f-lag,t));
            float extend=open*(.92f+.045f*i)-.026f*recoil*(1-grip);
            fingerBend(v,n,float2(.029f,-.046f),-.72f*extend*smoothstep(.016f,.040f,x));
            fingerBend(v,n,float2(-.024f,-.057f),-.41f*extend*smoothstep(-.035f,-.012f,x));
            fingerBend(v,n,float2(-.063f,-.047f),-.29f*extend*smoothstep(-.076f,-.052f,x));
            // A narrow fan when the fingers are free. Neither the magazine
            // nor the hand can slide relative to the other during the pull.
            v.z+=(i-1.5f)*.0038f*open*smoothstep(-.059f,.042f,x);
        } else if(part==4) {
            float z=v.z;
            float lift=release-.025f*recoil*(1-grip);
            fingerBend(v,n,float2(-.053f,.036f),.46f*lift*smoothstep(.566f,.596f,z));
            fingerBend(v,n,float2(-.081f,-.009f),.69f*lift*smoothstep(.482f,.540f,z));
            fingerCurl(v,n,float2(.514f,-.071f),-.24f*release*smoothstep(.490f,.535f,z));
        }
        // Move outside the receiver before turning the palm under it.
        float angle=1.39f*grip*reach;
        v.zy=rotate2(v.zy-float2(.58f,-.03f),angle)+float2(.58f,-.03f);
        n.zy=rotate2(n.zy,angle);
        v+=reach*(float3(-.001f,-.136f,-.123f)*grip+float3(-.074f,-.053f,.009f)*release);
    }
    float weight=pull*reach;
    float angle=-.23f*weight*weight;
    v.xy=rotate2(v.xy-float2(0,-.166f),angle)+float2(0,-.166f);
    n.xy=rotate2(n.xy,angle);
    v+=weight*float3(-.033f,-.256f,-.052f);
}
inline VMOut kiteSkin(VMVertex src,constant float4 *p) {
    uint part=uint(src.bind.w);
    float3 v=src.bind.xyz,n=src.normal;
    KitePose k=kitePose(p);
    float age=p[9].w;
    float recoil=1-smoothstep(1.f,6.f,age);
    // Collapse absent rounds before skinning so they disappear from both
    // the color and shadow passes. The housing and inset remain untouched.
    if(part==1 && src.finish.y>magazineRounds(p)) v=float3(0,-.166f,.432f);
    if(part==1 || (part>=3 && part<=8)) supportPose(v,n,part,k.time,recoil);
    if(part==2) v.z-=.048f*(1-smoothstep(0.f,3.f,age))+.052f*exp(-powr(abs((k.time-.79f)/.047f),2.f));
    if(part==10 || part==11) {
        float squeeze=1-smoothstep(1.f,5.f,age);
        if(part==11) {
            float a=-.38f*squeeze;
            v.zy=rotate2(v.zy-float2(.323f,-.071f),a)+float2(.323f,-.071f);
            n.zy=rotate2(n.zy,a);
        } else {
            // Index clears the trigger as the wrist rolls. The pad follows
            // the trigger's pivot at ignition and releases over four ticks.
            float3 bind=v;
            float curl=k.cant;
            float tip=(1-smoothstep(.008f,.024f,bind.x))*smoothstep(.319f,.335f,bind.z);
            float mid=smoothstep(.309f,.338f,bind.z);
            fingerCurl(v,n,float2(.343f,.014f),.53f*curl*tip);
            fingerCurl(v,n,float2(.315f,.043f),(.77f*curl-.10f*squeeze)*mid);
            fingerCurl(v,n,float2(.285f,.051f),(.29f*curl-.026f*squeeze)*smoothstep(.282f,.302f,bind.z));
            v.y+=.021f*curl*smoothstep(.283f,.337f,bind.z);
            v.z-=.006f*squeeze*mid;
        }
    } else if(part>=13 && part<=15){
        float i=float(part-13), lag=i*.42f;
        float tight=(.036f+.008f*i)*(1-smoothstep(.8f+lag,5.f+lag,age))
                   +.025f*k.cant+.022f*smoothstep(.65f,.70f,k.time)*(1-smoothstep(.70f,.79f,k.time));
        float z=.306f-i*.005f;
        float x=v.x;
        fingerCurl(v,n,float2(z-.004f,-.014f),-tight*(1-smoothstep(-.022f,-.005f,x)));
        fingerCurl(v,n,float2(z-.006f,.027f),-tight*(1-smoothstep(.012f,.037f,x)));
    }
    float3 eye=kiteRotate(v,k)+k.offset;
    if(part==3) {
        float elbow=1-smoothstep(.21f,.45f,src.bind.z);
        eye.xy-=float2(.18f,.54f)*elbow*k.cant;
    }
    float zoom=1.f-.24f*k.ads;
    VMOut o;
    o.position=float4(eye.xy/(float2(.76f,.4275f)*zoom),eye.z-.045f,eye.z);
    o.eye=eye;
    o.normal=kiteRotate(n,k);
    o.local=src.bind.xyz;
    o.rest=src.normal;
    o.uv=src.uv;
    o.finish=float4(src.grain,src.finish.x,float(part));
    o.response=0; // the vertex function knows the light
    return o;
}
vertex VMOut kiteVertex(uint i [[vertex_id]],device const uint2 *mesh [[buffer(0)]],
                        constant float4 *p [[buffer(1)]],device const uint *codes [[buffer(5)]],
                        device const half4 *light [[buffer(6)]]) {
    VMVertex src=vmVertex(mesh,i);
    VMOut o=kiteSkin(src,p);
    o.response=gearResponse(src,codes[i],light);
    return o;
}

inline float3 kiteWorld(float3 eye,constant float4 *p) {
    return float3(p[0].x,1.5f+cameraFloor(p),p[0].y)+eyeToWorldDir(eye,p);
}
vertex RigDepth kiteDepth(uint i [[vertex_id]],device const uint2 *mesh [[buffer(0)]],
                          constant float4 *p [[buffer(1)]],constant RigLight &light [[buffer(2)]]) {
    return {rigClip(kiteWorld(kiteSkin(vmVertex(mesh,i),p).eye,p),light)};
}

// The optic is drawn after particles. Keep its transparent depth and exact
// reticle separate so the opaque weapon shader can reject hidden fragments.
fragment half4 kiteGlass(VMOut in [[stage_in]],constant float4 *p [[buffer(0)]],
                         texturecube<half> cube [[texture(7)]]) {
    if(in.rest.z>-.9f) discard_fragment();
    float2 q=in.local.xy-float2(0,.118f);
    float radius=length(q);
    float edge=saturate(length(q/float2(.055f,.038f)));
    // Slight curvature on the coated glass. Attenuate the reflection
    // near the reticle so the target stays legible when aiming.
    float3 glass=normalize(in.normal+float3(1.32f*q,0));
    float3 reflected=eyeToWorldDir(reflect(normalize(in.eye),glass),p);
    constexpr sampler lens(filter::linear,mip_filter::linear);
    float3 room=float3(cube.sample(lens,reflected,level(1.35f)).rgb);
    float dotMask=1-smoothstep(.00074f,.00145f,radius);
    float arc=saturate(1-abs(radius-.008f)*2140)*step(.0035f,abs(q.x));
    float3 color=float3(.001f,.015f,.023f)*(.54f+edge*edge);
    color+=float3(.041f,.094f,.115f)*min(room,1.45f)*(.22f+.78f*edge);
    color+=float3(3.1f,.012f,.002f)*(dotMask+.38f*arc+.16f*exp(-radius*364));
    return half4(half3(color),.13h+half(edge*edge)*.12h);
}

// The weapon's surface in world space, before any light. The offline gear
// tracer shades this same surface.
struct KiteSurface {
    GearMaterial m;
    float3 world, view, normal;
    float flash;
};
// An open surface has a diffuse response of about one over this.
constant float FLASH_REACH=2.3f;
inline KiteSurface kiteSurface(VMOut in,constant float4 *p,texture2d_array<float> grains,
                               texture2d<float> colors,texture2d<float> details) {
    GearMaterial m=gearMaterial(in.uv,in.eye,in.normal,in.finish.xy,colors,details,grains);
    float3 eye=eyeToWorldDir(in.eye,p);
    float flash=saturate(m.normal.z+.19f);
    m.normal=eyeToWorldDir(m.normal,p);
    return {m,kiteWorld(in.eye,p),normalize(-eye),eyeToWorldDir(normalize(in.normal),p),flash};
}
// What its own muzzle flash adds. The response to the room's light says how
// deep inside the weapon a point lies.
inline float3 kiteFlash(KiteSurface s,VMOut in,constant float4 *p) {
    return p[2].z*float3(2.6f,.67f,.16f)*s.flash*(s.m.base+.04f*(1-s.m.metal))
        *(s.m.ao*min(1.f,FLASH_REACH*in.response.x));
}
fragment half4 kiteFragment(VMOut in [[stage_in]],constant float4 *p [[buffer(0)]],
                            texture2d_array<float> grains [[texture(0)]],
                            texture3d<half> probes [[texture(2)]],
                            texture2d<float> colors [[texture(4)]],
                            texture2d<float> details [[texture(5)]],
                            texture3d<half> fixtures [[texture(6)]],
                            texturecube<half> cube [[texture(7)]],
                            constant RigLight &light [[buffer(1)]],depth2d<float> atlas [[texture(9)]],
                            constant float4 *room [[buffer(8)]]) {
    if(in.finish.z==1) return half4(half3(counter(in.local,p)),1.h);
    KiteSurface s=kiteSurface(in,p,grains,colors,details);
    float lit=rigVisibility(atlas,light,s.world,s.normal);
    float3 c=gearLight(gearTerms(s.m,s.view,s.world,p,probes,fixtures,cube,lit,room),in.response);
    return half4(half3(c+kiteFlash(s,in,p)),1.h);
}
