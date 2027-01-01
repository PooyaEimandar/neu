// Lamps are lit, or `Bare`: without the glow that stands for their light on
// what they are mounted on, or `Dark`: the tracer samples them on its own.
enum YardLamps { Lit, Bare, Dark };

// Placement is shared by the visible fittings and the indirect light bake.
// Coordinates run along the face and up from the floor, in metres.
struct YardLamp {
    float2 center;
    float extent;
    float width;
    float3 tint;
    bool vertical;
    uint slot;
};

inline YardLamp wallLamp(int id,bool side,float plane,float along){
    float4 bounds=id<0?float4(-yardX,-yardZ,yardX,yardZ):yardBoxes[max(0,id)];
    float2 span=side?bounds.yw:bounds.xz;
    float4 profile=lampProfiles[2*(id<0?YARD_COUNT:id)+int(side)];
    bool cabinet=profile.x==0 || (id<0 && side && plane<0 && abs(along)<12.4f);
    float mid,extent=profile.z,radius=abs(profile.w),y=profile.y;
    bool post=profile.w<0;
    uint slot;
    if(cabinet){
        float col=floor(along*.922f);
        mid=(col+.5f)/.922f;
        slot=uint(col-(id<0?-16.f:floor(span.x*.922f)));
        y=2.64f;radius=.073f;
        extent=min(.447f,min(mid-span.x,span.y-mid)-.06f);
    }else{
        float pitch=(span.y-span.x)/profile.x;
        slot=uint(clamp(floor((along-span.x)/pitch),0.f,profile.x-1.f));
        mid=span.x+(float(slot)+.5f)*pitch;
        if(id<0 && side && plane<0 && along>=12.4f)slot+=21;
    }
    // Sample the region at the centre, so a single tube cannot change colour
    // halfway across a zone boundary. Portable cases have no power supply.
    float2 anchor=side?float2(plane,mid):float2(mid,plane);
    float3 tint=yardColor(anchor);
    if(cabinet && !post)tint=float3(.30f,.64f,1.f);
    if(id==30)tint=float3(1.f,.42f,.035f);
    return {float2(mid,y),extent,radius,tint,post,slot};
}

// What the path tracer gives the lamps on walls, gantries and canopy, for all
// that has to agree with it. A lens on a wall is a half round, so that it
// lights the wall it sits on as well: seen from the side it is half as wide as
// from the front.
// Radiance over pi of these lenses. That of the ceiling's is 16: 13.5 over
// the 0.86 square metres of a bank.
constant float LENS_POWER=9.f;
// A lens reaches this far. What it brings fades over the last part.
constant float LENS_REACH=5.f;
inline float2 lensSize(float extent,float width) {
    // Only the lens shines, not the channel it sits in.
    return float2(extent-.089f,width*.48f);
}
inline float3 lensColor(float3 tint) {
    return mix(tint,float3(1),.16f);
}
inline float lensFade(float d2) {
    return 1.f-smoothstep(.6f*LENS_REACH*LENS_REACH,LENS_REACH*LENS_REACH,d2);
}

// 116..158 are face circuits, 159..201 store impact offsets, 202..203
// are overhead circuits. A dark lamp can still have an intact lens.
inline uint faceCircuits(int id,uint face,constant float4 *p) {
    return as_type<uint>(p[116+(id<0?YARD_COUNT:id)][face]);
}
inline bool lampOut(uint circuit,uint slot) {
    return (circuit&(1u<<slot))!=0;
}
inline uint bankBit(float2 center) {
    int2 tile=int2(round((center-float2(2.5f,0))/float2(5,6)))+int2(4,3);
    if(any(tile<0) || tile.x>=8 || tile.y>=7)return 112u;
    return 2*uint(tile.y*8+tile.x);
}
inline uint bankOut(float2 center,constant float4 *p) {
    uint bit=bankBit(center);
    return (as_type<uint>(p[202][bit/32])>>(bit%32))&3u;
}
inline float bankPower(uint outage) {
    return 1.f-.5f*float(popcount(outage));
}

// Visibility is evaluated only when baking the static light volume. Use
// the closest point on each finite diffuser and reject back-facing walls.
// The two gate states are baked separately and moving cover is excluded.
inline float3 lampBounce(float3 x,constant float4 *p){
    float3 sum=0;
    constexpr float range=2.5f;
    #pragma clang loop unroll(disable)
    for(int id=-1;id<YARD_COUNT;id++){
        float2 normal;
        float plane;
        if(id<0){
            float2 room=float2(yardX,yardZ);
            float2 gap=room-abs(x.xz);
            if(min(gap.x,gap.y)>range)continue;
            normal=gap.x<gap.y?float2(-sign(x.x),0):float2(0,-sign(x.z));
            plane=-dot(room,abs(normal));
        }else{
            if(yardCargo[id]!=0)continue;
            float4 b=yardBoxes[id];
            float2 delta=x.xz-.5f*(b.xy+b.zw);
            float2 gap=abs(delta)-.5f*(b.zw-b.xy);
            float outside=max(gap.x,gap.y);
            if(outside<=0 || outside>range)continue;
            normal=gap.x>gap.y?float2(sign(delta.x),0):float2(0,sign(delta.y));
            plane=dot(x.xz,normal)-outside;
        }
        bool side=normal.x!=0;
        float2 axis=abs(normal.yx);
        float along=dot(x.xz,axis);
        YardLamp lamp=wallLamp(id,side,plane*(normal.x+normal.y),along);
        if(lamp.extent<.17f)continue;
        float2 line=lamp.vertical?float2(0,1):float2(1,0);
        float t=clamp(dot(float2(along,x.y)-lamp.center,line),-lamp.extent,lamp.extent);
        float2 point=lamp.center+t*line;
        float2 pos=normal*(plane+.065f)+axis*point.x;
        float3 d=float3(pos.x,point.y,pos.y)-x;
        float d2=dot(d,d);
        if(d2>=range*range || yardHidden(x,d,p))continue;
        float reach=1.f-smoothstep(1.f,range*range,d2);
        float power=lamp.width*min(1.f,lamp.extent*1.5f);
        sum+=mix(lamp.tint,float3(1),.25f)*power*reach*(2.55f/(1.f+4.6f*d2));
    }
    return min(sum,float3(.32f));
}

// Ray offsets approximate a raised channel and recessed lens in the surface
// shader. Collision, shot placement and reprojection keep the supporting face.
// A single puncture retains its precise offset. Once several sections have
// separated, shade the nearest broken one, including on reflected rays.
inline float tearCentre(uint code,float x,float L,bool multi) {
    if(!multi)return clamp((float(code)-128.f)*.014f,.102f-L,L-.102f);
    float best=3.f*L;
    for(uint i=0u;i<8u;i++){
        if((code&(1u<<i))==0u)continue;
        float centre=(float(i)-3.5f)*(L-.102f)/3.5f;
        if(abs(centre-x)<abs(best-x))best=centre;
    }
    return best;
}

inline void lampFinish(thread Surface &s,YardLamp lamp,float2 uv,float2 view,
                       float facing,float aa,float grit,bool failed,uint address,constant float4 *p,
                       bool glow=true) {
    if(lamp.extent<.17f)return;
    float2 q=uv-lamp.center;
    if(lamp.vertical){q=q.yx;view=view.yx;}
    float2 a=abs(q);
    float L=lamp.extent, W=lamp.width;
    if(a.y>W+.52f || a.x>L+.52f)return;
    float3 light=failed?float3(0):mix(lamp.tint,float3(1),.16f);
    float2 slope=view/max(facing,.24f);
    float2 shift=clamp(.042f*slope,float2(-.085f,-.057f),float2(.085f,.057f));
    float2 front=q+shift;
    float2 outline=float2(L,W)-.021f;
    float edge=signBox(front,outline)-.021f;
    if(edge>0){
        float base=signBox(q,outline)-.021f;
        // Side of the aluminium extrusion, including the heat sink ribs.
        if(base<0) {
            float depth=base/(base-edge);
            float fin=1-smoothstep(.025f,.13f+aa*10.f,grid(depth*3.f));
            s.mat=0;s.rough=.37f;s.metallic=.68f;s.ao=.41f+.54f*depth;
            s.tint=float3(.33f,.39f,.48f)*(.68f+fin+.31f*grit);
            s.emission=light*(.004f+.017f*fin);
            s.tilt=sign(q)*step((a-float2(L,W)).yx,a-float2(L,W))*.86f;
            if(lamp.vertical)s.tilt=s.tilt.yx;
            return;
        }
        // Short-range grazing light on the mounting surface. The broad
        // contribution on other objects comes from the occluded probe bake.
        float2 delta=float2(max(a.x-L+.08f,0.f),a.y-.026f);
        float d2=dot(delta,delta);
        float falloff=(1.f-smoothstep(.014f,.25f,d2))/(1.f+108.f*d2);
        float shadow=smoothstep(.002f,.043f,base);
        float beam=lamp.vertical?1.f:(q.y<0?1.32f:.58f);
        if(glow)s.emission+=light*frontDiffuse(s)*falloff*shadow*(2.2f*beam);
        s.ao*=.33f+.67f*shadow;
        return;
    }
    q=front;
    a=abs(q);
    // Powder-coated extruded channel, gasket and machined bevels.
    float3 black=float3(.17f,.18f,.19f);
    float3 alloy=float3(1.56f,1.31f,1.12f);
    float rim=1-smoothstep(.001f,.004f+aa,abs(edge+.009f));
    s.mat=0;s.rough=.35f;s.ao=.94f;s.metallic=.56f;s.emission=0;
    s.tilt=(a-float2(L,W)).x>a.y-W?float2(sign(q.x),0):float2(0,sign(q.y));
    s.tilt*=.58f*rim;
    s.tint=mix(black,alloy,rim*.77f)*(1.f+.45f*(grit-.5f));
    if(edge>-.005f)s.tint*=.24f;
    float cap=L-a.x;
    float lens=W*.48f;
    if(cap<.071f){
        // End blocks have a fixing bolt, washer and a recessed screw slot.
        float2 bolt=float2(cap-.037f,q.y);
        float radius=length(bolt);
        if(cap>.014f && cap<.062f)s.tint+=float3(.20f);
        if(radius<.017f)s.tint=radius<.011f?alloy*1.33f:black*.4f;
        if(radius<.008f && abs(bolt.x+.6f*bolt.y)<.0021f)s.tint*=.045f;
    }else{
        float lip=signBox(q,float2(L-.089f,lens-.014f))-.014f;
        float bevel=1-smoothstep(.001f,.006f+aa,abs(lip-.011f));
        s.tint+=alloy*(.11f+bevel*1.21f);
        s.emission=light*(.035f+bevel*.35f);
        s.tilt.y-=sign(q.y)*.66f*bevel;
        if(lip<.007f)s.tint=black*.18f;
        if(lip<aa){
            float2 inside=q-.010f*slope;
            float v=abs(inside.y)/lens;
            float lensEdge=1-smoothstep(-aa,aa,lip);
            float inner=1-smoothstep(.65f,1.f,v);
            float endFade=smoothstep(.06f,.14f,L-abs(inside.x));
            // Suppress prismatic flutes and individual LED spacing as the
            // projected footprint widens. Keep total light stable at range.
            float ribs=1-smoothstep(.0012f,.004f,aa);
            float cells=1-smoothstep(.005f,.024f,aa);
            float die=cos(inside.x*67.f)*cells;
            float diffusion=1.f+.115f*die+.10f*cos(inside.y*697.f)*ribs;
            float hot=inner*endFade*(1-smoothstep(.1f,.74f,v));
            float3 opal=mix(light,float3(1.f,.96f,.90f),.72f*hot);
            float power=(.49f+inner*endFade*1.83f+hot*2.13f)*diffusion;
            if(failed){
                float rib=grid(inside.x*12.f);
                s.tint=float3(.17f,.19f,.21f)*(.5f+.6f*grit+.7f*step(.43f,rib));
                s.tint*=.44f+.56f*inner;
            }else s.emission+=opal*power*lensEdge*(.62f+.38f*facing);
            s.rough=.19f;s.metallic=0;
        }
        // Retaining clips bridge long lenses. Deep returns and brushed
        // ridges catch both the ceiling banks and the local diffuser.
        float clip=abs(cap-(L>.87f?.29f:.118f));
        if(L>.36f && clip<.026f && edge<-.006f){
            s.tint=clip<.019f?alloy*.48f:black*.37f;
            s.tilt.x=sign(q.x)*sign(clip-.01f)*.52f;
            s.emission=light*(clip>.018f?.15f:.028f);
            s.rough=.31f;s.metallic=.81f;
        }
    }
    if(failed){
        uint packed=as_type<uint>(p[159+address/16][(address/4)%4]);
        uint code=(packed>>(8*(address%4)))&255u;
        if(code!=0){
            bool multi=(as_type<uint>(p[239+address/128][(address/32)%4])&(1u<<(address%32)))!=0u;
            float impact=tearCentre(code,q.x,L,multi);
            float2 v=q-float2(impact,0);
            // A torn opening in the opal cover exposes the recessed LED rail.
            // Offset the rail independently as the eye moves past the hole.
            float noise=hash21(float2(float(address),impact));
            float wave=sin(v.y*132.f+17.f*noise)+.43f*sin(v.y*391.f-4.f*noise);
            wave+=.23f*sin(876.f*v.y+noise*31.f)*(1.f-smoothstep(.001f,.004f,aa));
            float split=abs(v.x+.025f*wave)-(max(.18f,.16f*L)+noise*.095f)+abs(v.y)*.64f;
            float ridge=abs(q.y)-lens;
            float gap=max(max(split,ridge),.064f-cap);
            float edgeAA=max(.001f,aa);
            if(gap<0){
                float2 pcb=v-.027f*slope;
                float2 die=float2(grid((pcb.x+impact)*12.f)/12.f,abs(pcb.y));
                float trace=abs(die.y-.016f);
                float burn=smoothstep(.017f,.105f,length(pcb));
                s.tint=float3(.037f,.056f,.051f)*(1.f+.8f*grit);
                if(trace<.0024f || (die.x<.015f && die.y<.005f))s.tint=float3(1.32f,.65f,.22f);
                if(die.x<.009f && die.y<.009f)s.tint=die.x<.006f && die.y<.006f?
                    float3(1.27f,.89f,.34f):float3(1.65f,1.58f,1.4f);
                if(die.y>lens*.82f)s.tint=alloy*(die.y<lens?.64f:.065f);
                s.tint*=.1f+.9f*burn;
                // Two severed conductors curl out of the channel. Bare
                // copper at the ends catches light from adjacent tubes.
                float curl=sin(pcb.x*19.f+noise*5.f);
                float2 wires=abs(pcb.y-float2(.43f*lens+.009f*curl,-.57f*lens+.005f*curl));
                float2 ends=float2(-pcb.x-.052f,pcb.x-.027f);
                float2 cord=1.f-smoothstep(.0018f,.0036f+edgeAA,wires);
                cord*=smoothstep(0.f,.006f,ends);
                float copper=max(cord.x*step(ends.x,.022f),cord.y*step(ends.y,.017f));
                s.tint=mix(s.tint,float3(2.9f,.24f,.025f),cord.x);
                s.tint=mix(s.tint,float3(2.2f,1.46f,.41f),cord.y);
                s.tint=mix(s.tint,float3(3.32f,1.61f,.42f),copper);
                s.mat=4;s.ao=.72f+.23f*burn;s.rough=.49f;s.metallic=.23f;
                s.tilt=0;
            }else if(ridge<0 && cap>.066f){
                float a=atan2(v.y,abs(v.x)+.001f);
                float radial=grid(a*13.f+.32f*sin(v.x*37.f+noise*15.f)+.12f*wave);
                float crack=(1.f-smoothstep(.013f,.066f+edgeAA,radial))*(1.f-smoothstep(.17f,.50f,abs(v.x)));
                // Catch a narrow specular line along a dark fracture.
                s.mat=4;s.metallic=.08f;
                s.tint=float3(.68f,.77f,.79f)*(.55f+grit*.56f+wave*.058f)*(1.f-.86f*crack);
                s.tilt.y+=crack*sign(v.y)*.41f;
            }else{
                s.tint*=.22f+.78f*smoothstep(.02f,.19f,length(v));
            }
            float lip=1.f-smoothstep(.001f,.004f+edgeAA,abs(gap));
            s.tint+=float3(1.8f,2.05f,2.16f)*lip*max(.06f,.55f+.4f*wave);
            s.tilt+=lip*float2(sign(v.x)*.55f,wave*.45f);
        }
    }
    if(lamp.vertical)s.tilt=s.tilt.yx;
}

// Visibility of the four nearest ceiling banks at x, one channel per grid
// parity, from the fixture grid baked at load. Its 25 cm cells hold nearly
// binary values, so trilinear filtering turns a slanted shadow edge into
// stair steps. With every bank lit they hide one another; beside a dead
// bank the next one's steps show. Reconstruct across the receiving surface
// with a cubic B-spline from four linear taps. Along the normal keep the
// linear lookup 15 cm off the surface, where the grid steps off the face.
// Elsewhere one trilinear tap is enough: smooth, from deadBankWeight, moves
// to the reconstruction only as far as a dead bank reaches, so the rest of
// the hall keeps the light that view memory saved before the failure.
inline float4 fixtureVisibility(texture3d<half> fixtures,float3 x,float3 n,float gate,float smooth) {
    constexpr sampler interp(filter::linear,address::clamp_to_edge);
    float4 linear=0;
    if(smooth<1.f){
        float3 uv=(x+.15f*n+float3(yardX,0,yardZ))/float3(2*yardX,yardH,2*yardZ);
        uv.z=.5f*(clamp(uv.z,.0032f,.9968f)+gate);
        linear=float4(fixtures.sample(interp,uv,level(0)));
        if(smooth<=0)return linear;
    }
    float3 dims=float3(fixtures.get_width(),fixtures.get_height(),fixtures.get_depth()/2);
    float3 g=(x+.15f*n+float3(yardX,0,yardZ))/float3(2*yardX,yardH,2*yardZ)*dims;
    g.z=clamp(g.z,.54f,dims.z-.54f);
    float3 a=abs(n);
    uint normal=a.x>=max(a.y,a.z)?0u:(a.y>=a.z?1u:2u);
    uint2 plane=normal==0u?uint2(1,2):(normal==1u?uint2(0,2):uint2(0,1));
    // Per in-plane axis, two linear taps whose positions and weights sum the
    // B-spline weights of the four texels around g. Texel centres are at
    // half-integers; clamping a tap to the outer centre is clamp-to-edge and
    // keeps the taps inside this gate's half of the texture.
    float2 tap[2],weight[2];
    for(int k=0;k<2;k++){
        float t=g[plane[k]]-.5f,i=floor(t),f=t-i,e=1.f-f;
        float w0=e*e*e/6.f,w3=f*f*f/6.f,w1=2.f/3.f-.5f*f*f*(2.f-f),w2=1.f-w0-w1-w3;
        weight[k]=float2(w0+w1,w2+w3);
        tap[k]=clamp(float2(i-.5f+w1/weight[k].x,i+1.5f+w3/weight[k].y),.5f,dims[plane[k]]-.5f);
    }
    float4 sum=0;
    for(int j=0;j<4;j++){
        float3 c=g;
        c[plane[0]]=tap[0][j&1];
        c[plane[1]]=tap[1][j>>1];
        float3 uv=c/dims;
        uv.z=.5f*(uv.z+gate);
        sum+=weight[0][j&1]*weight[1][j>>1]*float4(fixtures.sample(interp,uv,level(0)));
    }
    return smooth<1.f?mix(linear,sum,smooth):sum;
}

// Light that changes during play. The probe volume, the fixture grid and the
// learned field all hold every lamp at full power in an empty room. These
// helpers work out what a dead circuit or a fighter in the way removes at
// one point, so each shading path can take it off what was baked.
// p[203].y is set while any circuit is out. p[203].z flags fallen fighters,
// whose shadow on the floor is a projected one, in bits 0-4.
// Its bit 8 is set while the camera player stands in a team view: their body
// at the camera casts like the others. Bit 5 of a caster mask stands for it.
constant uint PLAYER=1u<<5;
inline bool anyOutage(constant float4 *p) {
    return as_type<uint>(p[203].y)!=0u;
}
inline float2 casterRoot(uint i,constant float4 *p) {
    if(i==5u)return p[0].xy;
    float4 pair=p[5+i/2];
    return (i&1u)?pair.zw:pair.xy;
}
// One bit per standing caster within reach of x, 2.2 m unless given.
inline uint fightersNear(float2 x,constant float4 *p,float reach2=4.84f) {
    uint down=as_type<uint>(p[203].z),near=0;
    for(int i=0;i<int(p[2].y)-1;i++){
        float2 q=casterRoot(uint(i),p)-x;
        if((down&(1u<<i))==0u && dot(q,q)<reach2)near|=1u<<i;
    }
    float2 q=p[0].xy-x;
    if((down&256u)!=0u && dot(q,q)<reach2)near|=PLAYER;
    return near;
}
// 1 where a standing caster hides the light at x+d from x. Take the closest
// approach of that path to the body axis, hips to shoulders. A ceiling bank
// is a long strip, so the shadow softens and fades behind the caster. With
// a reach, a caster's shade also fades out over the last 30 cm of it.
inline float fighterShade(float3 x,float3 d,constant float4 *p,uint near,float reach=0) {
    float shade=0;
    for(;near!=0u;near&=near-1u){
        uint i=ctz(near);
        float2 root=casterRoot(i,p);
        float3 axis=float3(0,1.16f,0);
        float3 r=x-float3(root.x,deckHeight(root)+.32f,root.y);
        float a=dot(d,d),e=dot(axis,axis),f=dot(axis,r),c=dot(d,r),b=dot(d,axis);
        float denom=a*e-b*b;
        float s=denom>1.e-6f?saturate((b*f-c*e)/denom):0.f;
        float t=saturate((b*s+f)/e);
        s=saturate((b*t-c)/a);
        float gap=length(r+d*s-axis*t);
        float behind=s*sqrt(a);
        float soft=.05f+.3f*behind;
        float cover=saturate((.27f+soft-gap)/(2.f*soft))*min(1.f,.27f/soft);
        if(reach>0)cover*=saturate((reach-distance(root,x.xz))*3.3f);
        shade=max(shade,cover*saturate(2.2f-behind));
    }
    return shade;
}

// What one wall strip adds to the baked volume at x, before the visibility
// test. Keep this identical to one iteration of lampBounce. Also return the
// path to the strip and its circuit.
inline float3 stripBounce(int id,float3 x,thread float3 &d,thread uint &face,thread uint &slot) {
    constexpr float range=2.5f;
    float2 normal;
    float plane;
    d=0;face=0;slot=0;
    if(id<0){
        float2 room=float2(yardX,yardZ);
        float2 gap=room-abs(x.xz);
        if(min(gap.x,gap.y)>range)return 0;
        normal=gap.x<gap.y?float2(-sign(x.x),0):float2(0,-sign(x.z));
        plane=-dot(room,abs(normal));
    }else{
        if(yardCargo[id]!=0)return 0;
        float4 b=yardBoxes[id];
        float2 delta=x.xz-.5f*(b.xy+b.zw);
        float2 gap=abs(delta)-.5f*(b.zw-b.xy);
        float outside=max(gap.x,gap.y);
        if(outside<=0 || outside>range)return 0;
        normal=gap.x>gap.y?float2(sign(delta.x),0):float2(0,sign(delta.y));
        plane=dot(x.xz,normal)-outside;
    }
    bool side=normal.x!=0;
    float2 axis=abs(normal.yx);
    float along=dot(x.xz,axis);
    YardLamp lamp=wallLamp(id,side,plane*(normal.x+normal.y),along);
    if(lamp.extent<.17f)return 0;
    float2 line=lamp.vertical?float2(0,1):float2(1,0);
    float t=clamp(dot(float2(along,x.y)-lamp.center,line),-lamp.extent,lamp.extent);
    float2 point=lamp.center+t*line;
    float2 pos=normal*(plane+.065f)+axis*point.x;
    d=float3(pos.x,point.y,pos.y)-x;
    float d2=dot(d,d);
    if(d2>=range*range)return 0;
    face=side?uint(normal.x>0):2u+uint(normal.y>0);
    slot=lamp.slot;
    float reach=1.f-smoothstep(1.f,range*range,d2);
    float power=lamp.width*min(1.f,lamp.extent*1.5f);
    return mix(lamp.tint,float3(1),.25f)*power*reach*(2.55f/(1.f+4.6f*d2));
}
inline uint2 blocksNear(constant uint2 *tiles,float3 x) {
    int2 halfSize=int2(yardX,yardZ);
    int2 cell=clamp(int2(floor(x.xz))+halfSize,int2(0),halfSize*2-1);
    return tiles[cell.x+cell.y*2*halfSize.x];
}
inline uint2 stripsNear(float3 x) {
    return blocksNear(lampTiles,x);
}
// A strip reaches 2.5 m, and a lens of the traced grid 5 m, so only the blocks
// listed for this square metre can stand in its way. The result matches
// yardHidden over every block.
inline bool stripHidden(float3 x,float3 d,uint2 masks,constant float4 *p) {
    Ray r=ray(x,d);
    for(int group=0;group<2;group++){
        for(uint mask=masks[group];mask!=0u;mask&=mask-1u){
            if(yardBlocks(r,uint(group*32)+ctz(mask),p))return true;
        }
    }
    return gateOrRamp(r,p);
}
// Baked bounce missing at x: every strip whose circuit is out, or with a
// mask of fighters, the part of each live strip that they hide.
inline float3 stripLoss(float3 x,constant float4 *p,uint fighters) {
    bool hidden=fighters!=0u;
    uint2 masks=stripsNear(x);
    float3 loss=0;
    for(int group=-1;group<2;group++){
        for(uint mask=group<0?1u:masks[group];mask!=0u;mask&=mask-1u){
            int id=group<0?-1:group*32+int(ctz(mask));
            if(!hidden && all(as_type<uint4>(p[116+(id<0?YARD_COUNT:id)])==0u))continue;
            float3 d;
            uint face,slot;
            float3 light=stripBounce(id,x,d,face,slot);
            if(light.g<=0)continue;
            bool dead=lampOut(faceCircuits(id,face,p),slot);
            float share=hidden?(dead?0.f:fighterShade(x,d,p,fighters,1.6f)):float(dead);
            if(share<=0 || stripHidden(x,d,masks,p))continue;
            loss+=share*light;
        }
    }
    return loss;
}
// Which casters may shade a surface at x facing n. Walls take all of them,
// and so do block tops, which bank light reaches past a body beside them.
// The floor has the others' projected shadows, so it takes only the
// player's. Nothing facing down sees a lamp past a body: ceilings take none.
inline uint castMask(float3 x,float3 n) {
    if(abs(n.y)<.7f)return ~0u;
    if(n.y<0)return 0u;
    return x.y>deckHeight(x.xz)+.3f?~0u:PLAYER;
}
// Whether the casters in mask can shade x at all, from the four nearest
// banks or a strip within reach, before any visibility test. Strips are
// tested from x pushed off the surface, as relight does.
inline bool castersShade(float3 x,float3 n,constant float4 *p,uint mask) {
    float2 corner=floor(x.xz/float2(5,6)-float2(.5f,0))*float2(5,6)+float2(2.5f,0);
    for(int k=0;k<4;k++){
        float2 c=corner+float2(5*(k%2),6*(k/2));
        if(fighterShade(x,float3(c.x,5.26f,c.y)-x,p,mask)>0)return true;
    }
    float3 off=x+.17f*n;
    uint close=mask&fightersNear(off.xz,p,2.56f);
    if(close==0u)return false;
    uint2 masks=stripsNear(off);
    for(int group=-1;group<2;group++){
        for(uint m=group<0?1u:masks[group];m!=0u;m&=m-1u){
            int id=group<0?-1:group*32+int(ctz(m));
            float3 d;
            uint face,slot;
            if(stripBounce(id,off,d,face,slot).g>0 && fighterShade(off,d,p,close,1.6f)>0)return true;
        }
    }
    return false;
}
// Casters whose shadow may fall on a surface at x facing n. Light there can
// move with them, so temporal history and view memory skip it. Every other
// fighter within reach counts. The player counts only where their body can
// shade x, or every wall beside the camera would lose its history.
inline uint castersAt(float3 x,float3 n,constant float4 *p) {
    uint near=fightersNear(x.xz,p)&castMask(x,n);
    if((near&PLAYER)!=0u && !castersShade(x,n,p,PLAYER))near&=~PLAYER;
    return near;
}
struct ArenaLens {
    float3 at,along,across,normal,power;
    float2 half_size;
    // Its circuit: a word of the world arguments, and a bit there.
    uint word,bit;
    bool out;
};
constant uint ARENA_LENSES=WALL_LAMPS+17;
// Lens i: the wall lamps, then the canopy's eleven and the gantries' six.
inline ArenaLens arenaLens(uint i,constant float4 *p) {
    ArenaLens l;
    YardLamp lamp;
    bool panel=false;
    if(i<WALL_LAMPS){
        float4 q=wallLamps[i];
        panel=q.x<0 && q.y==1 && abs(q.w)<12.4f;
        int id=int(q.x);
        uint face=uint(q.y);
        bool side=face<2;
        lamp=wallLamp(id,side,q.z,q.w);
        float3 run=side?float3(0,0,1):float3(1,0,0);
        l.normal=(side?float3(1,0,0):float3(0,0,1))*((face&1)?1.f:-1.f);
        l.at=(side?float3(q.z,0,0):float3(0,0,q.z))+run*lamp.center.x+float3(0,lamp.center.y,0)+.065f*l.normal;
        l.along=lamp.vertical?float3(0,1,0):run;
        // There is no fitting where the wall leaves no room for one.
        l.word=4*(116+(id<0?YARD_COUNT:id))+face;
        l.bit=lamp.slot;
        l.out=lamp.extent<.17f || lampOut(faceCircuits(id,face,p),lamp.slot);
    }else{
        i-=WALL_LAMPS;
        bool canopy=i<11;
        int k=canopy?int(i)-5:int((i-11)%3)-1;
        float side=i<14?-1.f:1.f,span=canopy?2.27f:2.34f;
        lamp={float2(0),span*.41f,.109f,float3(.70f,.83f,1.f),true,0};
        l.at=canopy?float3(-14.13f,3.245f,k*span):float3(8.63f+k*span,3.836f,2.26f*side);
        l.along=canopy?float3(0,0,1):float3(1,0,0);
        l.normal=float3(0,-1,0);
        int bit=canopy?11+k:1+k+(side>0?3:0);
        l.word=4*203;
        l.bit=bit;
        l.out=(as_type<uint>(p[203].x)&(1u<<bit))!=0;
    }
    l.across=cross(l.normal,l.along);
    l.half_size=lensSize(lamp.extent,lamp.width);
    if(panel){
        // The workshop's panels end in the middle of their last lamps.
        float cut=.5f*max(0.f,abs(l.at.z)+l.half_size.x-12.4f);
        l.half_size.x-=cut;
        l.at.z-=copysign(cut,l.at.z);
    }
    l.power=lensColor(lamp.tint)*(LENS_POWER*4*l.half_size.x*l.half_size.y);
    return l;
}
// The light that a lens brings to x, in luminance, as the path tracer sums it
// (arenaStrip). d leads to the closest point of the lens. How the surface
// faces it is left to the caller (towardsLens).
inline float lensLight(float3 d,float3 normal,float2 size,float3 tint) {
    float d2=dot(d,d);
    if(d2>=LENS_REACH*LENS_REACH)return 0.f;
    float power=LENS_POWER*4*size.x*size.y*dot(lensColor(tint),float3(.2126f,.7152f,.0722f));
    float front=.5f-.5f*dot(normal,d)*rsqrt(max(d2,1e-6f));
    return power*front*lensFade(d2)/max(d2,.05f);
}
// How much of the light along d a cell of the grid takes. Near a surface it is
// what that one takes, which faces along off.xyz and lies that far behind the
// point that d starts from: the lenses on its own wall only graze it. .04 is
// what arrives by way of other surfaces. In the open a cell faces every way in
// turn. off.w fades from one to the other, as fieldSides() does.
inline float towardsLens(float3 d,float4 off) {
    if(off.w<=0)return .25f;
    d+=off.xyz;
    return mix(.25f,.04f+saturate(dot(d,normalize(off.xyz))*rsqrt(max(dot(d,d),1e-6f))),off.w);
}
// Lens i of the gantries' six and the canopy's eleven, by its bit in p[203].x.
inline float overheadLight(uint i,float3 x,thread float3 &d) {
    bool canopy=i>=6u;
    float k=canopy?float(i)-11.f:float(i%3u)-1.f,span=canopy?2.27f:2.34f;
    float3 at=canopy?float3(-14.13f,3.245f,span*k):float3(8.63f+span*k,3.836f,i<3u?-2.26f:2.26f);
    float2 size=lensSize(.41f*span,.109f),run=canopy?float2(0,size.x):float2(size.x,0);
    at.xz+=clamp(x.xz-at.xz,-run,run);
    d=at-x;
    return d.y<=0?0.f:lensLight(d,float3(0,-1,0),size,float3(.70f,.83f,1.f));
}
// Whether a strip that is out lit x in the grid of Neural Shading. The traced
// one has lost its dead strips already (fieldRelight).
inline bool deadStripNear(bool traced,float3 x,constant float4 *p) {
    if(traced)return false;
    float2 gap=float2(yardX,yardZ)-abs(x.xz);
    if(min(gap.x,gap.y)<3.f && any(as_type<uint4>(p[116+YARD_COUNT])!=0u))return true;
    uint2 masks=stripsNear(x);
    for(int group=0;group<2;group++){
        for(uint mask=masks[group];mask!=0u;mask&=mask-1u){
            if(any(as_type<uint4>(p[116+group*32+int(ctz(mask))])!=0u))return true;
        }
    }
    return false;
}
// yardProbe bakes the 3x3 banks around the nearest one. Per pixel that
// window jumps at every midline between banks, and beside a dead bank the
// light steps there. Weigh the 4x4 banks around x instead: full within one
// bank spacing on each axis, falling to zero at 1.5, the reach of the old
// window that view memory assumes (BANK_REACH_X and _Z in practice/memory.c).
// cell is the bank's offset in the window, c its centre.
inline float bankWindow(float2 x,int2 cell,thread float2 &c) {
    float2 u=(x-float2(2.5f,0))/float2(5,6),base=floor(u);
    c=(base+float2(cell))*float2(5,6)+float2(2.5f,0);
    float2 taper=saturate(3.f-2.f*abs(float2(cell)-(u-base)));
    return taper.x*taper.y;
}
// How close x is to a dead bank, from 0 out of reach of any to 1 within
// one bank spacing. Most of the hall is out of reach of any one failure:
// find out with bit tests before sampling or summing anything.
inline float deadBankWeight(float3 x,constant float4 *p) {
    if(all(as_type<uint4>(p[202])==0u))return 0.f;
    float near=0;
    for(int z=-1;z<=2;z++)for(int j=-1;j<=2;j++){
        float2 c;
        float w=bankWindow(x.xz,int2(j,z),c);
        if(w>near && bankOut(c,p)!=0u)near=w;
    }
    return near;
}
inline bool deadBankNear(float3 x,constant float4 *p) {
    return deadBankWeight(x,p)>0;
}
// Share of the ceiling light at x that still has power, with the weights
// that yardProbe bakes, over the window above.
inline float bankShare(float3 x,constant float4 *p) {
    float lit=0,total=0;
    for(int z=-1;z<=2;z++)for(int j=-1;j<=2;j++){
        float2 c;
        float taper=bankWindow(x.xz,int2(j,z),c);
        if(taper<=0 || abs(c.x)>yardX || abs(c.y)>yardZ)continue;
        float3 dir=float3(c.x,4.96f,c.y)-x;
        float w=taper/(1+dot(dir,dir));
        total+=w;
        lit+=w*bankPower(bankOut(c,p));
    }
    return lit/max(total,.0001f);
}
// How much a dead bank darkens the polished floor's own pool of light, from
// the four nearest banks. The falloff .48/(1+.38d^2) is lowered to reach zero
// 5 m out, where a bank leaves this 2x2 window, so the floor has no seam.
inline float floorBankLoss(float2 x,constant float4 *p) {
    float2 base=floor((x-float2(2.5f,0))/float2(5,6));
    float loss=0;
    for(int k=0;k<4;k++){
        float2 c=(base+float2(k&1,k>>1))*float2(5,6)+float2(2.5f,0),delta=c-x;
        float w=max(1.f/(1.f+.38f*dot(delta,delta))-1.f/10.5f,0.f)*(.48f*10.5f/9.5f);
        loss+=(1.f-bankPower(bankOut(c,p)))*w;
    }
    return min(loss,.9f);
}
// How much of what the strips of the traced grid bring to x is missing. Weigh
// each lens as the path tracer does. The constant lets the share fade where
// only the last of their reach is left.
//
// With DEAD, for the cells of the grid (fieldRelight): what the lamps that are
// out brought. Else, for a pixel: what the mask of fighters hides of the lamps
// that still work, from the nearest one of each block's nearest face. No path
// is tested for a lamp that no fighter hides. A cell near a surface passes how
// far and which way it is off that, else 0.
template<bool DEAD>
inline float stripShare(float3 x,constant float4 *p,uint fighters,float4 off=0) {
    uint2 masks=blocksNear(DEAD?lensTiles:lampTiles,x);
    float lost=0,all=.0003f;
    for(int group=-1;group<2;group++){
        for(uint mask=group<0?1u:masks[group];mask!=0u;mask&=mask-1u){
            int id=group<0?-1:group*32+int(ctz(mask));
            if(id>=0 && yardCargo[id]!=0)continue;
            float2 delta=x.xz,gap=abs(x.xz)-float2(yardX,yardZ);
            if(id>=0){
                float4 b=yardBoxes[id];
                delta=x.xz-.5f*(b.xy+b.zw);
                gap=abs(delta)-.5f*(b.zw-b.xy);
            }else{
                // The room faces inwards.
                delta=-delta;
                gap=-gap;
            }
            int first=0,end=2;
            if(!DEAD){
                first=id<0?int(gap.x>=gap.y):int(gap.x<=gap.y);
                end=first+1;
            }
            #pragma clang loop unroll(disable)
            for(int axis=first;axis<end;axis++){
                if(gap[axis]<=0 || gap[axis]>=(DEAD?LENS_REACH:2.5f))continue;
                float2 normal=0;
                normal[axis]=sign(delta[axis]);
                bool side=axis==0;
                float at=x.xz[axis]-normal[axis]*gap[axis],along=x.xz[1-axis];
                uint circuits=faceCircuits(id,2u*uint(axis)+uint(normal[axis]>0),p);
                // For a cell every lamp of the face in reach, found a panel
                // column at a time, the shortest way between two.
                float last=1e6f;
                #pragma clang loop unroll(disable)
                for(int k=DEAD?-6:0;k<=(DEAD?6:0);k++){
                    float probe=along+float(k)/.922f;
                    // The workshop's panels end inside a column, 12.4 m out.
                    // Beyond that wallLamp() names a lamp that is not there:
                    // take the last panel.
                    bool workshop=id<0 && side && at<0;
                    if(workshop && abs(probe)>=12.4f && abs(probe)<13.364f)probe=copysign(12.399f,probe);
                    YardLamp lamp=wallLamp(id,side,at,probe);
                    if(lamp.extent<.17f || lamp.center.x==last)continue;
                    last=lamp.center.x;
                    bool out=lampOut(circuits,lamp.slot);
                    if(out && !DEAD)continue;
                    float2 size=lensSize(lamp.extent,lamp.width);
                    if(workshop && abs(probe)<12.4f){
                        // That panel ends in the middle of its lamp.
                        float cut=.5f*max(0.f,abs(lamp.center.x)+size.x-12.4f);
                        size.x-=cut;
                        lamp.center.x-=copysign(cut,lamp.center.x);
                    }
                    float2 line=lamp.vertical?float2(0,1):float2(1,0);
                    float2 point=lamp.center+line*clamp(dot(float2(along,x.y)-lamp.center,line),-size.x,size.x);
                    float2 pos=side?float2(at+.065f*normal.x,point.x):float2(point.x,at+.065f*normal.y);
                    float3 d=float3(pos.x,point.y,pos.y)-x;
                    float light=lensLight(d,float3(normal.x,0,normal.y),size,lamp.tint);
                    if(DEAD)light*=towardsLens(d,off);
                    // Fade within the 2.5 m of a pixel's search.
                    if(!DEAD)light*=1.f-smoothstep(1.f,6.25f,dot(d,d));
                    if(light<=0)continue;
                    float part=DEAD?float(out):fighterShade(x,d,p,fighters,1.6f);
                    if((DEAD || part>0) && stripHidden(x,d,masks,p))continue;
                    all+=light;
                    lost+=part*light;
                }
            }
        }
    }
    if(!DEAD && lost<=0)return 0;
    uint overhead=as_type<uint>(p[203].x);
    if(x.x<-8.9f || (x.x>.1f && abs(x.z)<7.5f)){
        for(uint i=x.x<0?6u:0u;i<(x.x<0?17u:6u);i++){
            float3 d;
            float light=overheadLight(i,x,d);
            if(DEAD)light*=towardsLens(d,off);
            bool out=(overhead&(1u<<i))!=0u;
            if(light<=0 || (DEAD?stripHidden(x,d,masks,p):out))continue;
            all+=light;
            if(out)lost+=light;
        }
    }
    return lost/all;
}
// Indirect light at x, sampled from the volume as `probe`. Remove a dead
// strip at the eight texels the sampler blended: the difference is then what
// the bake added, and no halo stays around the dark fitting. A fighter only
// softens a strip, which needs no such care. Dead tubes scale the rest. The
// traced grid knows the part of the strips instead, bounces and all, and no
// longer holds that of dead ones; return that part of what is left in alpha.
// `traced` tells the grids apart; a pass that only sees one of them says so
// itself, and is spared the code for the other.
inline float4 relight(bool traced,texture3d<half> probes,float4 probe,float3 x,constant float4 *p,
                      bool strips,bool tubes,uint fighters) {
    if(traced){
        uint close=fighters!=0u?fighters&fightersNear(x.xz,p,2.56f):0u;
        float out=close!=0u?stripShare<false>(x,p,close):0.f;
        float strip=probe.a*(1.f-out),bank=1.f-probe.a;
        if(tubes)bank*=bankShare(x,p);
        float left=strip+bank;
        return float4(probe.rgb*left,strip/max(left,1e-4f));
    }
    float3 loss=0;
    if(strips){
        float3 size=float3(2*yardX,yardH,2*yardZ),origin=float3(yardX,0,yardZ);
        float3 dims=float3(probes.get_width(),probes.get_height(),probes.get_depth()/2);
        float3 g=(x+origin)/size*dims-.5f;
        float3 base=floor(g),f=g-base;
        for(int k=0;k<8;k++){
            float3 corner=float3(k&1,(k>>1)&1,k>>2);
            float3 w=mix(1.f-f,f,corner);
            float3 texel=clamp(base+corner,float3(0),dims-1.f);
            loss+=w.x*w.y*w.z*stripLoss((texel+.5f)/dims*size-origin,p,0u);
        }
    }
    // A strip is a weak fill light. Only someone within 1.6 m shades it:
    // beyond that the shade is under a tenth and takes less than 0.1% of
    // the strip's peak light, and receivers on the strip's own wall can't
    // be shaded at all. fighterShade fades the last 30 cm, so no step.
    if(fighters!=0u){
        uint close=fighters&fightersNear(x.xz,p,2.56f);
        if(close!=0u)loss+=stripLoss(x,p,close);
    }
    float3 lit=max(probe.rgb-loss,.2f*probe.rgb);
    if(tubes)lit*=mix(1.f,bankShare(x,p),.85f);
    return float4(lit,probe.a);
}
inline float4 relight(bool traced,texture3d<half> probes,float4 probe,float3 x,constant float4 *p,uint fighters) {
    bool out=anyOutage(p);
    if(!out && fighters==0u)return probe;
    bool strips=out && deadStripNear(traced,x,p),tubes=out && deadBankNear(x,p);
    if(!strips && !tubes && fighters==0u)return probe;
    return relight(traced,probes,probe,x,p,strips,tubes,fighters);
}
inline float4 relight(texture3d<half> probes,float4 probe,float3 x,constant float4 *p,uint fighters) {
    return relight(tracedGrid(probes),probes,probe,x,p,fighters);
}
