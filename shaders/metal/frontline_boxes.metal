// INSERT_INSTRUMENTS
// What stands on the floor of the arena and is not of concrete: the freight
// cases, which can break, the numbered containers and the switchgear. Their
// shape is in yard_trace.metal and their material in the four tiles of the kit
// (research/arena/boxes_blender.py), which hold what is moulded, stamped, bolted
// on and worn off. Here is where a point of a box lies in a tile, and the paint.
// A point on a face of a block, in metres. The sides look outwards: u runs to
// the right of who faces them, from the middle, and y up from the floor. `rim`
// is how far the nearer of the two upright edges is.
struct BoxFace {
    int id;
    float u,y,rim;
};
inline BoxFace boxFace(Hit h,float3 x) {
    bool side=abs(h.n.x)>.5f;
    int id=h.id-32;
    float4 b=yardBoxes[id];
    float2 interval=side?b.yw:b.xz;
    float u=((side?x.z:x.x)-.5f*(interval.x+interval.y))*sign(h.n.x-h.n.z);
    return {id,u,x.y,.5f*(interval.y-interval.x)-abs(u)};
}

// A face of any size takes its tile whole at the edges and leaves out the middle:
// a latch, a post or a casting keeps its size and its place. `u` is counted from
// the middle of the face, `rim` from its edge; the tile is `wide`. The plate in
// the middle of the larger faces, half of it `plate`, stays there too.
inline float boxCut(float u,float rim,float wide,float plate) {
    return abs(u)<plate?u:copysign(max(.5f*wide-rim,0.f),u);
}
inline BoxSpot boxSpot(BoxFace f,Hit h,float3 x,thread uint &layer) {
    float4 b=yardBoxes[f.id];
    uint kind=boxKind(f.id,h.n.y>.5f);
    float2 facing=float2(sign(h.n.x-h.n.z),1);
    if(kind>=LidLong){
        // The tile of a lid is wider than it is deep, and may lie across. Its rows
        // run down for who looks from above, to the right along x or z.
        float2 size=.5f*(b.zw-b.xy),q=x.xz-.5f*(b.xy+b.zw);
        bool turned=size.y>size.x,small=kind==LidLong;
        if(turned){q=float2(q.y,-q.x);size=size.yx;}
        float2 wide=small?float2(2.45f,.65f):float2(2.10f,1.65f),rim=size-abs(q);
        float2 at=float2(boxCut(q.x,rim.x,wide.x,0),-boxCut(q.y,rim.y,wide.y,0));
        layer=CaseTops;
        return {(at*800.f+(small?float2(1024,1712):float2(884,704)))/2048.f,float2(1,turned?-1:1),turned};
    }
    float reach=f.rim+abs(f.u);
    if(kind==CaseLong || kind==CaseHeavy){
        bool small=kind==CaseLong;
        float at=boxCut(f.u,f.rim,small?2.45f:2.10f,reach<.7f?0.f:.25f);
        layer=CaseSides;
        return {float2(at*800.f+(small?1024.f:884.f),(1.12f-f.y)*800.f+(small?44.f:1064.f))/2048.f,facing,false};
    }
    layer=TallSides;
    float row=(2.65f-f.y)*640.f+176.f;
    if(kind==CabinetSide)
        return {float2(boxCut(f.u,f.rim,1.6f,.22f)*640.f+1424.f,row)/2048.f,facing,false};
    // The left end of a container, and whole folds of its sheet up to the middle.
    // The right half is its mirror image.
    float span=2*reach-.36f,fold=(f.rim-.18f)*round(span/.275f)*.275f/span;
    if(fold>.9f)fold=.1f+fract((fold-.1f)/.825f)*.825f;
    float at=f.rim<.18f?f.rim:.18f+fold;
    return {float2(at*640.f+48.f,row)/2048.f,facing*float2(f.u<0?1:-1,1),false};
}

// The machines and the lockers are rows of one tile each, 1.745 m and 1.085 m
// wide, which stand where the formulas around them put them.
inline BoxSpot moduleSpot(float u,float y,bool fan,Hit h) {
    float2 at=float2((fract(u*.573f+.5f)-.5f)*640.f/.573f+606.5f,1.9f-clamp(y,.1f,1.9f));
    at.y=fan?at.y*640.f+48.f:at.y*408.9f+1264.f;
    return {at/2048.f,float2(sign(h.n.x-h.n.z),1),false};
}
// Two complete housings between the posts of block 10. In the model's
// metres the hub is at (0,1) and the lip has radius .775 (boxes_models.py).
inline float2 turbinePoint(float u,float y) {
    return float2(u-copysign(.795f,u),y-1.f)/.912f;
}

// The guard is fixed to the mouth. A ray through it meets the impeller
// 70 mm further in. Nine swept blades narrow towards the tips. Their pitch
// changes across the chord, so the highlight travels over the curved steel.
inline void turbineRotor(thread Surface &s,float2 q,float2 slope,float aa,
                         float4 rotor,float4 holes,uint stress,float2 wobble) {
    float radius=length(q);
    bool struck=rotor.z>=0.f;
    bool stalled=rotor.w!=-1.f;
    if(stalled)s.emission=0;
    if(radius>.698f){
        if(stalled && abs(radius-.727f)<.015f)s.tint*=.19f;
        return;
    }
    if(radius<.122f && !stalled)return;
    // The fixed grille tears at the impact sites. A seized shaft takes the
    // center plate with it, tearing open the guard between the two strikes.
    float tear=1.f;
    float2 guardPoint=q;
    float2 v=q+.070f*slope;
    if(struck){
        v+=wobble;
        float2 delta=q-holes.xy;
        if(rotor.w>=0.f && distance(q,holes.zw)<length(delta))delta=q-holes.zw;
        tear=length(delta)-(stalled?.225f:.137f);
        if(stalled){
            tear=min(tear,radius-.324f);
            // Bearing drops out of true as the impeller winds down.
            v+=float2(.03f,.065f);
        }
        float buckle=1.f-smoothstep(-.02f,.19f,tear);
        float2 kink=sin(q.yx*float2(39.f,58.f)+q*24.f);
        guardPoint+=buckle*(.012f*kink-.15f*delta);
        tear+=.037f*kink.x+.023f*kink.y+.012f*sin(q.x*113.f+q.y*91.f);
    }
    float r=max(length(v),.001f);
    float2 radial=v/r;
    float span=saturate((r-.15f)/.526f);
    // Integrate half a frame of travel. A stopped blade has no motion blur.
    float speed=rotor.y;
    float angle=atan2(radial.y,radial.x)-.55f*(span*sqrt(span)*.6f+span*sqrt(sqrt(span))*.4f);
    float pitch=angle*(9.f/(2.f*M_PI_F))-rotor.x+.5f;
    float blade=fract(pitch)-.5f;
    float chord=.375f-.0875f*span;
    float width=min(.24f,speed*.25f+1.43f*aa/max(.15f,r));
    float cover=1.f-smoothstep(chord-width,chord+width,abs(blade));
    float t=saturate(.5f+.5f*blade/chord);
    float lip=1.f-smoothstep(0.f,.14f,t);
    float2 bend=float2(-radial.y,radial.x)*(.12f+.46f*t-.46f*lip)-radial*(.31f*t);
    float steel=(.45f+.52f*(1.f-t)+.88f*lip)*(.62f+.38f*span);
    cover*=1.f-smoothstep(.675f-aa,.675f+aa,r);
    if(struck){
        float slot=floor(pitch);
        slot-=9.f*floor(slot/9.f);
        // Three bits per blade. The same strain travels with the
        // impeller during run-down and remains after it stops.
        float strain=float((stress>>(3u*uint(slot)))&7u)/7.f;
        bend+=radial*(strain*span*(.35f+.65f*t));
        bool snapped=slot==rotor.z || slot==rotor.w || strain>.52f || (stalled && strain>.27f);
        if(snapped || stalled || strain>0.f){
            float reach=snapped?.32f-.14f*strain:(stalled?.56f:.71f)-.21f*strain;
            float fracture=reach+.072f*sin(5.f*slot)+.13f*blade+
                           .026f*sin(33.f*blade)+.014f*sin(62.f*blade);
            cover*=1.f-smoothstep(fracture-aa,fracture+aa,r);
            if(stalled){
                steel*=.24f+.39f*span;
                bend+=radial*(.48f*sin(slot*3.f+t));
            }
            steel+=1.18f*smoothstep(fracture-.014f,fracture,r);
        }
    }
    float hub=1.f-smoothstep(.17f-aa,.17f+aa,r);
    float shade=mix(.034f,steel,cover);
    shade=mix(shade,.48f+.4f*radial.y,hub);
    bend=mix(bend*cover,radial*.65f,hub);
    // The broken cap exposes a recessed stator, copper windings and a
    // short steel spindle. The spindle projects in front of the coils.
    float3 alloy=float3(1.12f,.94f,.77f);
    if(stalled && r<.18f){
        float2 motor=v+.043f*slope;
        float bore=length(motor);
        float winding=1.f-smoothstep(.022f,.029f,abs(bore-.118f));
        float sector=atan2(motor.y,motor.x)*(8.f/M_PI_F);
        float rib=grid(sector);
        float bundle=.67f+.33f*sin(floor(sector)*5.f);
        float strands=.78f+.22f*cos(bore*482.f);
        float coil=winding*smoothstep(.07f,.17f,rib)*bundle*strands;
        float bearing=1.f-smoothstep(.009f,.014f,abs(r-.066f));
        float shaft=1.f-smoothstep(.027f,.032f,length(v-.022f*slope));
        shade=.018f+.62f*coil+.49f*bearing+shaft*(.28f+.24f*radial.y);
        alloy=mix(alloy,float3(1.17f,.39f,.105f),coil);
        bend=radial*(bearing+.29f*coil);
        bend+=float2(-radial.y,radial.x)*coil*(fract(sector)-.5f);
    }
    // The wall of the duct hides the far edge when viewed from the side.
    float wall=smoothstep(.683f-aa,.693f+aa,r);
    shade=mix(shade,.19f-.12f*radial.y,wall);
    bend=mix(bend,-radial*.78f,wall);
    // Concentric wire and eight radial braces in front of the rotor.
    // Conserve their coverage as the projected wires get subpixel.
    float guardRadius=max(.001f,length(guardPoint));
    float ring=grid((guardRadius-.190f)/.0565f)*.0565f;
    float brace=grid(atan2(guardPoint.y,guardPoint.x)*(4.f/M_PI_F)-.5f)*(.25f*M_PI_F)*guardRadius;
    float wire=min(max(ring,.19f-guardRadius),brace*.72f);
    float aaWire=max(.0035f,aa);
    float guard=saturate((aaWire+.0035f-wire)/aaWire)*(.0035f/aaWire);
    guard*=smoothstep(-aaWire,aaWire,tear);
    float wireLight=(1.65f+.52f*q.y/max(radius,.001f))*(stalled?.58f:1.f);
    wireLight*=.27f+.73f*smoothstep(.018f,.16f,tear);
    float3 body=mix(shade*alloy,wireLight*float3(1.12f,.94f,.77f),guard);
    // The painted housing uses material zero. Convert the rotor's bare
    // alloy reflectance to that material's tint (bayBase).
    s.tint=body*float3(.39f,.40f,.42f)/float3(.085f,.115f,.16f);
    s.tilt=mix(bend,float2(0,.28f),guard);
    s.metallic=.42f+.35f*guard;
    s.rough=.44f-.16f*guard;
    s.ao=.85f;
}
inline BoxSpot lockerSpot(float u,float y,Hit h) {
    float facing=sign(h.n.x-h.n.z);
    return {float2(u*facing*640.f+1611.f,(2.85f-y)*640.f+48.f)/2048.f,float2(facing,1),false};
}

// The paint of a box, over which its tile lies. `band` is the paint of the hall.
inline Surface boxSurface(BoxFace f,Hit h,float3 x,float3 band,float aa) {
    bool cargo=yardCargo[f.id]!=0;
    // The posts of what stands as tall as a wall warn like the corners of one do.
    // Counted from the edge, the stripes of both faces of a post meet there.
    bool post=!cargo && f.rim<(f.id<24?.150f:.055f) && f.y>.13f && f.y<1.34f;
    if(post)
        band=mix(float3(.16f),float3(2.61f,1.18f,.044f),
                 smoothstep(-aa,aa,.104f-.4f*grid((f.y+f.rim*.69f)*2.5f)));
    Surface s={0,post?band:cargo?mix(float3(1.10f,1.02f,.84f),band,.54f):band*(1.41f-.44f*band.b),
               float3(0),.25f+.75f*smoothstep(.0f,.5f,min(x.y,yardH-x.y)),.38f,float2(0),0};
    if((f.id==16 || f.id==17) && abs(h.n.x)<.5f)
        coat(s,float3(2.45f,2.12f,1.86f),1-smoothstep(-.002f,.002f,bayNumberDistance(float2(f.u,f.y-1.52f),x.z>0)));
    return s;
}

// Dents pull the pressed seams apart near the most heavily loaded corners.
// All six cargo cases are 1.12 m high.
inline float caseFinish(float3 pos,int block,constant float4 *p,float aa) {
    int i=block<4?block-2:block-34;
    uint wear=as_type<uint>(p[251+i/4][i%4]);
    uint peeled=as_type<uint>(p[253+i/4][i%4]);
    float4 box=yardBoxes[block];
    if(wear==0u)return 1.f;
    float2 mid=(box.xy+box.zw)*.5f;
    // Expose the ribbed liner beneath a detached skin. Numbering matches
    // the lid and wall plates in debrisVertex.
    if(peeled!=0u){
        float2 uv=clamp((pos.xz-box.xy)/(box.zw-box.xy),float2(0.f),float2(.99999f));
        bool lid=pos.y>1.119f;
        bool side=min(uv.x,1.f-uv.x)<min(uv.y,1.f-uv.y);
        float along=side?uv.y*3.f:uv.x*5.f;
        uint panel=lid?uint(uv.x*4.f)+4u*uint(uv.y*2.f):
            8u+((side?uv.x:uv.y)>.5f?8u:0u)+(side?5u:0u)+uint(along);
        if((peeled&(1u<<panel))!=0u){
            float2 local=lid?fract(uv*float2(4.f,2.f)):float2(fract(along),pos.y/1.12f);
            float2 edgeDist=min(local,1.f-local);
            float border=min(edgeDist.x,edgeDist.y);
            float rib=abs(fract(local.y*9.f)-.5f);
            float cavity=.12f+.17f*smoothstep(.30f,.38f,rib);
            return mix(1.3f,cavity,smoothstep(.012f,.038f+aa,border));
        }
    }
    uint node=(pos.x>mid.x?1u:0u)+(pos.z>mid.y?2u:0u)+(pos.y>.56f?4u:0u);
    float load=float((wear>>(4u*node))&15u)/15.f;
    float2 rim=min(pos.xz-box.xy,box.zw-pos.xz);
    float3 d=max(float3(rim.x,rim.y,min(pos.y,1.12f-pos.y)),float3(0.f));
    float seam=min(max(d.x,d.y),min(max(d.x,d.z),max(d.y,d.z)));
    float reach=1.f-smoothstep(.16f,.36f+.29f*load,length(d));
    float split=abs(seam-.061f+.004f*sin(dot(pos,float3(87.f,107.f,91.f))));
    return 1.f-load*reach*(.28f+.66f*(1.f-smoothstep(.003f,.003f+.012f*load+aa,split)));
}
