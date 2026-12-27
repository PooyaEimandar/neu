// Offline only. The light of the arena, path traced: the one reference that
// the light grid, the Frontline CNN and the surface field learn from. Light
// leaves the ceiling banks, the lamps on walls, gantries and canopy, and what
// glows by itself. It bounces off the real surface colours until it dies out.
// Nothing stands for light that no path brought: a corner that no lamp
// reaches, directly or not, is black.
//
// Units: a bank adds fixtureLamp * 13.5 * cos * cos / d^2 to the radiance of
// a white surface, so pi cancels. A lens looks far dimmer than it shines, as
// the ceiling's always have: a real one would white out the picture.
constant int ARENA_BOUNCES=8;

// The tracer's large parts stay functions: inlined at every use they take the
// GPU compiler minutes.
#define ARENA_CALL __attribute__((noinline))

struct ArenaRoom {
    constant float4 *p;
    texture2d<float> map;
    texture3d<half> probes;
    texture2d<float> finish;
    texture2d_array<float> colors,detail;
};
// Light by what brings it, in the groups of the light-transfer field: the
// four nearest banks by grid parity, the other banks, the lamps on walls,
// gantries and canopy, and then what glows without a lamp circuit.
struct ArenaLight {
    float3 group[7];
};
inline float3 arenaTotal(ArenaLight l) {
    float3 sum=0;
    for(int k=0;k<7;k++)sum+=l.group[k];
    return sum;
}
inline ArenaLight arenaDark() {
    ArenaLight l;
    for(int k=0;k<7;k++)l.group[k]=0;
    return l;
}

// Pick one of a stream of candidates with the odds of their weights. `u` is
// uniform and stays so for the next one.
struct ArenaPick {
    float u,total,chosen;
};
inline bool arenaPick(thread ArenaPick &pick,float w) {
    pick.total+=w;
    float q=w/pick.total;
    if(pick.u<q){
        pick.u/=q;
        pick.chosen=w;
        return true;
    }
    pick.u=(pick.u-q)/(1-q);
    return false;
}

// The normal for an eye that may see the back of a bump.
inline float3 arenaBump(float3 n,float3 eye) {
    float front=dot(n,eye);
    return front<.02f?normalize(n+(.02f-front)*eye):n;
}
// Two directions along a surface.
inline float3 arenaRight(float3 n) {
    return normalize(cross(abs(n.y)<.99f?float3(0,1,0):float3(1,0,0),n));
}
// The eye that sees a surface at a tenth of the straight view's cosine.
inline float3 arenaGraze(float3 geom,float turn) {
    float3 right=arenaRight(geom);
    return normalize(.102f*geom+cos(turn)*right+sin(turn)*cross(geom,right));
}

// A surface that light arrives at. `eye` matters only with a gloss: f0>=0.
// With `around` the gloss is the mean of what EYES grazing ones see, all
// around the surface from that angle on. One eye would seldom find a lamp in
// a narrow highlight, and then leave a bright speck.
constant int EYES=16;
struct ArenaSide {
    float3 x,geom,n,eye,rho,f0;
    float rough,around;
};
inline float3 arenaReflect(ArenaSide s,float3 dir) {
    if(s.f0.x<0)return s.rho;
    if(s.around<=0)return s.rho+frontGloss(s.n,s.eye,dir,s.rough,s.f0);
    float3 gloss=0;
    #pragma clang loop unroll(disable)
    for(int k=0;k<EYES;k++){
        float3 eye=arenaGraze(s.geom,s.around+float(k)*(6.2831853f/float(EYES)));
        gloss+=frontGloss(arenaBump(s.n,eye),eye,dir,s.rough,s.f0);
    }
    return s.rho+gloss/float(EYES);
}

// One sample of every ceiling bank. `ix` is the one it came from.
ARENA_CALL static float3 arenaBank(ArenaSide s,float u,float2 v,constant float4 *p,thread int2 &ix) {
    ArenaPick pick={u,0,0};
    ix=0;
    for(int z=-3;z<=3;z++)for(int j=-4;j<4;j++){
        float2 c=float2(j,z)*float2(5,6)+float2(2.5f,0);
        float3 d=float3(c.x,5.26f,c.y)-s.x;
        float side=dot(s.n,d)+1.34f*abs(s.n.z)+.21f*abs(s.n.x);
        float power=bankPower(bankOut(c,p));
        if(d.y<=0 || side<=0 || power<=0)continue;
        float dd=dot(d,d)+.05f;
        if(arenaPick(pick,power*d.y*side/(dd*dd)))ix=int2(j,z);
    }
    if(pick.chosen<=0)return 0;
    float2 c=float2(ix)*float2(5,6)+float2(2.5f,0);
    bool right=v.x>=.5f;
    uint out=bankOut(c,p);
    if(out&(right?2u:1u))return 0;
    float3 origin=s.x+s.geom*.003f;
    float3 d=float3(c.x+(right?.125f:-.125f)+.16f*(fract(v.x*2)-.5f),5.26f,c.y+2.68f*(v.y-.5f))-origin;
    if(d.y<=0 || dot(s.geom,d)<=0 || dot(s.n,d)<=0)return 0;
    if(yardArchitecture(ray(origin,d),p).t<.9999f)return 0;
    float3 dir=normalize(d);
    float w=13.5f*dir.y*dot(s.n,dir)/max(.08f,dot(d,d));
    return fixtureLamp(c)*(min(w,8.f)*pick.total/pick.chosen)*arenaReflect(s,dir);
}

// One sample of every lamp on a wall, a gantry or the canopy.
ARENA_CALL static float3 arenaStrip(ArenaSide s,float u,float2 v,constant float4 *p) {
    ArenaPick pick={u,0,0};
    ArenaLens lens;
    for(uint i=0;i<ARENA_LENSES;i++){
        if(i<WALL_LAMPS){
            float4 q=wallLamps[i];
            float2 d=(q.y<2?q.zw:q.wz)-s.x.xz;
            // Its middle, up to 1.54 m from its ends.
            if(dot(d,d)>(LENS_REACH+1.6f)*(LENS_REACH+1.6f))continue;
        }
        ArenaLens l=arenaLens(i,p);
        float3 d=l.at-s.x;
        float front=.5f-.5f*dot(l.normal,normalize(d));
        float side=dot(s.n,d)+l.half_size.x*abs(dot(s.n,l.along))+l.half_size.y*abs(dot(s.n,l.across));
        if(l.out || side<=0)continue;
        float3 close=d-l.along*clamp(dot(d,l.along),-l.half_size.x,l.half_size.x);
        float dd=dot(close,close)+.01f;
        if(dd>LENS_REACH*LENS_REACH)continue;
        if(arenaPick(pick,l.power.y*front*side*rsqrt(dd)/dd))lens=l;
    }
    if(pick.chosen<=0)return 0;
    float3 origin=s.x+s.geom*.003f;
    float3 at=lens.at+lens.along*(lens.half_size.x*(2*v.x-1))+lens.across*(lens.half_size.y*(2*v.y-1));
    float3 d=at-origin;
    if(dot(s.geom,d)<=0 || dot(s.n,d)<=0)return 0;
    if(yardArchitecture(ray(origin,d),p).t<.9999f)return 0;
    float dd=dot(d,d);
    float3 dir=d/sqrt(dd);
    float w=(.5f-.5f*dot(lens.normal,dir))*dot(s.n,dir)/max(.004f,dd);
    return min(lens.power*(w*lensFade(dd)),8.f)*(pick.total/pick.chosen)*arenaReflect(s,dir);
}

inline uint arenaGroup(int2 bank,int2 base) {
    return all(bank>=base) && all(bank<=base+1)?uint((bank.x&1)+2*(bank.y&1)):4u;
}
inline int2 arenaBase(float3 x) {
    return int2(floor(x.xz/float2(5,6)-float2(.5f,0)));
}

// What a surface gives off by itself hangs on no lamp, but for the glow of
// the ceiling around the tubes of a bank.
inline uint arenaGlow(Hit h,float3 x,int2 base) {
    float2 bank=yardGrid(x.xz),q=abs(x.xz-bank);
    if(h.id!=2 || (abs(q.x-.125f)<.113f && q.y<1.39f))return 6u;
    return arenaGroup(int2(round((bank-float2(2.5f,0))/float2(5,6))),base);
}

// Follow one path from x along d and add what it brings, by group. A hit
// takes the mean colour over a hand's breadth: finer grain is only noise.
ARENA_CALL static void arenaFollow(ArenaRoom a,float3 x,float3 geom,float3 d,float3 through,int2 base,
                        thread uint &rng,thread ArenaLight &sum) {
    for(int k=0;k<ARENA_BOUNCES;k++){
        Ray r=ray(x+.003f*geom,d);
        Hit h=yardArchitecture(r,a.p);
        float4 tex;
        BayLight l=yardLight<false,Dark>(r,h,a.p,a.map,a.probes,a.finish,a.colors,a.detail,40.f,tex);
        x=r.o+h.t*r.d;
        geom=h.n;
        sum.group[arenaGlow(h,x,base)]+=through*l.surface.emission;
        // A metal sends on what it takes, if not in every direction.
        float3 rho=min(plainColor(l)+l.surface.metallic*frontF0(l.surface),.92f);
        ArenaSide s={x,geom,geom,geom,through*rho,float3(-1),1.f};
        int2 bank;
        float u=ptRand(rng);
        float2 v=ptPair(rng);
        float3 light=arenaBank(s,u,v,a.p,bank);
        sum.group[arenaGroup(bank,base)]+=light;
        u=ptRand(rng);
        v=ptPair(rng);
        sum.group[5]+=arenaStrip(s,u,v,a.p);
        through*=rho;
        if(k>=2){
            float keep=min(.95f,2.f*vmax(through));
            if(ptRand(rng)>=keep)return;
            through/=keep;
        }
        d=ptCosine(geom,ptPair(rng));
    }
}

// The light that the surface at h sends back along r, by group, over `count`
// paths shared by 32 lanes. With `mirror` a path may also leave as the
// surface's own gloss: the polished floor goes without, as a live ray mirrors
// the room there. That ray sees a varnish, so the steel in the floor scatters
// all that it reflects. `gloss` is for the lamps' own
// highlights. With `graze` every path has an eye of its own, all around the
// surface at a tenth of the straight view's cosine.
ARENA_CALL static ArenaLight arenaSurface(ArenaRoom a,Ray r,Hit h,BayLight l,float3 eye,uint key,uint count,uint lane,
                               bool gloss,bool mirror,bool graze=false) {
    float3 x=r.o+h.t*r.d;
    float3 rho=plainColor(l),f0=frontF0(l.surface);
    if(!mirror){
        rho=min(rho/max(1-l.surface.metallic,.1f),.92f);
        f0=.04f;
    }
    float rough=l.surface.rough,alpha=max(.09f,rough*rough),a2=alpha*alpha;
    int2 base=arenaBase(x);
    ArenaLight sum=arenaDark();
    uint start=ptHash(key);
    float2 shift=ptPair(start),turn=ptPair(start),spin=ptPair(start);
    float pick=ptRand(start),around=ptRand(start);
    for(uint i=lane;i<count;i+=32){
        uint rng=ptHash(key^((i+1u)*0xa511e9b3u));
        // By a sequence of its own, as in fieldTeacher.
        float circle=graze?.001f+6.2831853f*fract(around+float(i)*.6180339887f):0.f;
        if(graze)eye=arenaGraze(h.n,circle);
        float3 n=arenaBump(l.normal,eye);
        float nv=max(.035f,dot(n,eye));
        float3 near=f0+(1-f0)*powr(1-nv,5.f);
        float shiny=mirror?clamp(vmax(near)/(vmax(near)+vmax(rho)),.15f,.85f):0.f;
        ArenaSide side={x,h.n,graze?l.normal:n,eye,rho,gloss?f0:float3(-1),rough,circle};
        // The mirrored room of a floor has the lenses on the walls in it.
        ArenaSide strip=side;
        if(!mirror)strip.f0=-1;
        float2 grid=float2((float(i)+.5f)/count,float(reverse_bits(i))*2.32830643654e-10f);
        float2 lattice=float2(float(i)*.7548776662f,float(i)*.5698402910f);
        int2 bank;
        float3 light=arenaBank(side,fract(pick+grid.x),fract(shift+lattice),a.p,bank);
        sum.group[arenaGroup(bank,base)]+=light;
        sum.group[5]+=arenaStrip(strip,fract(pick+grid.y),fract(turn+lattice),a.p);
        float2 u=fract(spin+grid);
        bool coat=ptRand(rng)<shiny;
        float3 d=ptCosine(h.n,u),through=rho/(1-shiny);
        if(coat){
            // Sample the half vector from D. Weight: F G2 (v.h) / (n.v n.h).
            float cos2=(1-u.x)/(1+(a2-1)*u.x),sin1=sqrt(max(0.f,1-cos2));
            float3 t=normalize(cross(abs(n.y)<.99f?float3(0,1,0):float3(1,0,0),n));
            float3 hv=normalize(t*(sin1*cos(6.2831853f*u.y))+cross(n,t)*(sin1*sin(6.2831853f*u.y))+n*sqrt(cos2));
            d=reflect(-eye,hv);
            float nl=dot(n,d),nh=saturate(dot(n,hv)),vh=saturate(dot(eye,hv));
            if(nl<=0 || dot(d,h.n)<=0 || nh<=0)continue;
            float vis=.5f/max(.001f,nl*sqrt(nv*nv*(1-a2)+a2)+nv*sqrt(nl*nl*(1-a2)+a2));
            float3 fresnel=f0+(1-f0)*powr(1-vh,5.f);
            through=fresnel*(4*nl*vis*vh/(nh*shiny));
        }
        arenaFollow(a,x,h.n,d,through,base,rng,sum);
    }
    for(int k=0;k<7;k++)sum.group[k]=simd_sum(sum.group[k])/float(count);
    sum.group[arenaGlow(h,x,base)]+=l.surface.emission;
    return sum;
}
// The light that falls on a surface at x facing n, as a white one would send
// it back.
ARENA_CALL static float3 arenaWhite(ArenaRoom a,float3 x,float3 n,uint key,uint count,uint lane) {
    int2 base=arenaBase(x),bank;
    ArenaLight sum=arenaDark();
    ArenaSide side={x,n,n,n,float3(1),float3(-1),1.f};
    uint start=ptHash(key);
    float2 shift=ptPair(start),turn=ptPair(start),spin=ptPair(start);
    float pick=ptRand(start);
    for(uint i=lane;i<count;i+=32){
        uint rng=ptHash(key^((i+1u)*0xa511e9b3u));
        float2 grid=float2((float(i)+.5f)/count,float(reverse_bits(i))*2.32830643654e-10f);
        float2 lattice=float2(float(i)*.7548776662f,float(i)*.5698402910f);
        sum.group[0]+=arenaBank(side,fract(pick+grid.x),fract(shift+lattice),a.p,bank);
        sum.group[0]+=arenaStrip(side,fract(pick+grid.y),fract(turn+lattice),a.p);
        arenaFollow(a,x,n,ptCosine(n,fract(spin+grid)),float3(1),base,rng,sum);
    }
    return simd_sum(arenaTotal(sum))/float(count);
}
inline float3 arenaFog(float3 rgb,float distance) {
    return mix(rgb,float3(.128f,.145f,.171f),.0038f*distance);
}

// The inputs of the network, 12x12 pixels for each of the patches at p[15].
kernel void frontCapture(device MapPair *dst,device const FieldPoint *hits,device const Chart *sheets,
    device const uchar4 *codes,constant half4 *field,device const LensMap &lenses,constant float4 *p,
    texture2d_array<float> colors [[texture(5)]],texture2d_array<float> detail [[texture(6)]],
    texture2d<float> map [[texture(0)]],texture3d<half> probes [[texture(1)]],
    texture2d<float> finish [[texture(4)]],texture2d<half> shadow [[texture(2)]],texture3d<half> fixtures [[texture(3)]],
    texture3d<half> lost [[texture(9)]],uint i [[thread_position_in_grid]]) {
    uint xy=i%144, patchId=i/144;
    uint pixel=uint(p[15+patchId/4][patchId%4])+xy%12+(xy/12)*NEU_WORLD_W;
    float z;
    uchar unused;
    FieldPoint hit=hits[pixel];
    Ray r=bayRay(pixel,p);
    half3 unusedExposure;
    float3 light=wallLight(codes,field,sheets[hit.sheet],hit.sheet,r.o+hit.t*r.d,p,probes,fixtures,lost,unusedExposure);
    dst[i].input=frontFeatures(pixel,p,lenses,map,probes,shadow,fixtures,finish,colors,detail,z,unused,light);
    dst[i].target=half4(0,0,0,half(z));
}

kernel void frontTrace(device MapPair *dst,constant float4 *p,
    texture2d_array<float> colors [[texture(5)]],texture2d_array<float> detail [[texture(6)]],
    texture2d<float> map [[texture(0)]],texture3d<half> probes [[texture(1)]],
    texture2d<float> finish [[texture(4)]],texture2d<half> shadow [[texture(2)]],uint tid [[thread_position_in_grid]]) {
    uint i=tid/32,lane=tid%32,xy=i%144,patchId=i/144;
    uint pixel=uint(p[15+patchId/4][patchId%4])+xy%12+(xy/12)*NEU_WORLD_W;
    Ray r=bayRay(pixel,p);
    ArenaRoom room={p,map,probes,finish,colors,detail};
    uint count=uint(p[23].x),key=ptHash(pixel^as_type<uint>(p[23].y));
    float depth=0,amount=0;
    float3 color=0;
    #pragma clang loop unroll(disable)
    for(int pass=0;pass<2;pass++){
        Hit h=yardArchitecture(r,p);
        float4 tex;
        BayLight l=yardLight<false,Bare>(r,h,p,map,probes,finish,colors,detail,depth,tex);
        bool ground=h.id==1 || h.id==22;
        float3 lit=arenaTotal(arenaSurface(room,r,h,l,-r.d,key,count,lane,true,h.id!=1));
        lit+=p[2].z*float3(.62f,.22f,.045f)*l.surface.tint*saturate(1-h.t*.32f)*saturate(dot(l.normal,-r.d));
        lit=arenaFog(lit,l.distance);
        if(pass==1){
            color=mix(color,min(lit,1.48f),amount);
            break;
        }
        depth=h.t;
        color=lit;
        if(ground)color*=teamShadow((r.o+depth*r.d).xz,p,shadow);
        if(h.id!=1)break;
        amount=sheen(tex,-r.d.y);
        r=floorRay(r,h,tex,map);
        key^=0x2379cf01u;
    }
    if(lane==0)dst[i].target.xyz=half3(color);
}

// Whether x is inside the building: a block, a closed gate, the deck, or a
// fitting under the ceiling. A path that starts there sees out of the solid.
inline bool arenaSolid(float3 x,constant float4 *p) {
    if(abs(x.x)>yardX || abs(x.z)>yardZ || x.y<0 || x.y>yardH)return true;
    for(int k=0;k<YARD_COUNT;k++){
        float4 b=yardBoxes[k];
        if(all(x.xz>b.xy) && all(x.xz<b.zw) && x.y<yardTops[k] && !missingCase(k,p))return true;
    }
    for(int k=0;k<2;k++){
        float4 b=k==0?p[8]:serviceGate;
        if(all(x.xz>b.xy) && all(x.xz<b.zw) && x.y>2.75f*abs(p[2].x-float(k)))return true;
    }
    if(x.x>deckX && x.y<deckHeight(x.xz))return true;
    if(x.y<2.7f)return false;
    float3 a=float3(x.x,x.y,abs(x.z));
    if(abs(x.y-4.96f)<.297f && abs(x.z-2.42f-round((x.z-2.42f)/6.f)*6.f)<.142f)return true;
    float3 pipe=pipeProfile(x.x);
    return length(x.xy-pipe.xy)<pipe.z ||
        all(abs(a-float3(8.63f,4.13f,2.26f))<float3(3.51f,.264f,.225f)) ||
        all(abs(float3(abs(x.x),a.yz)-float3(5.2f,3.07f,5.24f))<float3(.164f,.366f,1.74f)) ||
        all(abs(a-float3(14.93f,3.60f,11.87f))<float3(3.12f,.42f,.15f)) ||
        all(abs(x-float3(0,3.12f,0))<float3(1.64f,.37f,.23f)) ||
        all(abs(x-float3(-6.775f,3.12f,0))<float3(1.44f,.37f,.23f)) ||
        all(abs(x-float3(-14.98f,3.41f,0))<float3(3.01f,.135f,12.42f));
}

// The light grid's teacher. A cell holds the light that a white surface there
// would send back, less what the shaders add on their own: the straight light
// of the four nearest banks, as far as fixtureEdge lets it through. Near a
// wall, floor or ceiling the surface is that one, so that lookups just off it
// find its light; in the open it faces every way in turn, which gives the
// mean radiance. A cell inside a solid takes the surface it is closest to.
// Square roots would do as well: the bytes are sRGB, which the texture view
// decodes before it interpolates.
constant int FIELD_SIDES=6;
struct FieldSides {
    float3 x[FIELD_SIDES+1],n[FIELD_SIDES+1];
    float w[FIELD_SIDES+1],total;
};
inline FieldSides fieldSides(float3 x,constant float4 *p) {
    FieldSides s;
    s.total=0;
    bool solid=arenaSolid(x,p);
    for(int k=0;k<FIELD_SIDES;k++){
        float3 n=0;
        n[k/2]=(k&1)?1.f:-1.f;
        s.w[k]=0;
        if(!solid){
            Hit h=yardArchitecture(ray(x,-n),p);
            if(dot(h.n,n)>.9f)s.w[k]=1-smoothstep(.2f,.55f,h.t);
            s.x[k]=x-n*h.t+.01f*h.n;
            s.n[k]=h.n;
        }else for(float t=.012f;t<.4f;t+=.012f){
            if(arenaSolid(x+t*n,p))continue;
            s.w[k]=powr(.012f/t,4.f);
            s.x[k]=x+t*n;
            s.n[k]=n;
            break;
        }
        s.total+=s.w[k];
    }
    s.x[FIELD_SIDES]=x;
    s.n[FIELD_SIDES]=0;
    s.w[FIELD_SIDES]=solid?0.f:saturate(1-s.total);
    s.total+=s.w[FIELD_SIDES];
    return s;
}
inline float3 fieldBytes(float3 v) {
    v=saturate(v);
    return select(1.055f*powr(v,1.f/2.4f)-.055f,12.92f*v,v<=.0031308f);
}
// p[14] holds the size of the grid and the first cell of this dispatch.
kernel void fieldTeacher(device uchar4 *dst,constant float4 *p,
    texture2d<float> map [[texture(0)]],texture3d<half> probes [[texture(1)]],
    texture2d<float> finish [[texture(4)]],texture2d_array<float> colors [[texture(5)]],
    texture2d_array<float> detail [[texture(6)]],uint tid [[thread_position_in_grid]]) {
    uint3 size=uint3(p[14].xyz);
    uint n=size.x*size.y*size.z,cell=as_type<uint>(p[14].w)+tid/32,lane=tid%32;
    if(cell>=n)return;
    uint3 q=uint3(cell%size.x,cell/(size.x*size.z),cell/size.x%size.z);
    float3 x=(float3(q)+.5f)/float3(size)*float3(2*yardX,yardH,2*yardZ)-float3(yardX,0,yardZ);
    ArenaRoom room={p,map,probes,finish,colors,detail};
    FieldSides sides=fieldSides(x,p);
    uint count=uint(p[23].x),key=ptHash(cell^0x5bd1e995u*(1+uint(p[2].x)));
    uint start=ptHash(key);
    float2 shift=ptPair(start),turn=ptPair(start),spin=ptPair(start);
    float2 first=ptPair(start);
    ArenaLight sum=arenaDark();
    for(uint i=lane;i<count && sides.total>0;i+=32){
        uint rng=ptHash(key^((i+1u)*0xa511e9b3u));
        float2 grid=float2((float(i)+.5f)/count,float(reverse_bits(i))*2.32830643654e-10f);
        float2 lattice=float2(float(i)*.7548776662f,float(i)*.5698402910f);
        // By a sequence of its own: one that a direction uses too would show
        // each side only a wedge of the room.
        float pick=fract(first.x+float(i)*.6180339887f)*sides.total;
        int k=0;
        while(k<FIELD_SIDES && pick>=sides.w[k])pick-=sides.w[k++];
        float3 at=sides.x[k],face=sides.n[k];
        if(k==FIELD_SIDES){
            float2 u=ptPair(rng);
            float y=2*u.x-1;
            face=float3(sqrt(1-y*y)*cos(6.2831853f*u.y),y,sqrt(1-y*y)*sin(6.2831853f*u.y));
        }
        int2 base=arenaBase(at),bank;
        ArenaSide side={at,face,face,face,float3(1),float3(-1),1.f};
        float3 light=arenaBank(side,fract(first.y+grid.x),fract(shift+lattice),p,bank);
        uint group=arenaGroup(bank,base);
        if(group<4u)light*=1-fixtureEdge(float2(bank)*float2(5,6)+float2(2.5f,0)-at.xz);
        sum.group[group]+=light;
        sum.group[5]+=arenaStrip(side,fract(first.x+grid.x),fract(turn+lattice),p);
        arenaFollow(room,at,face,ptCosine(face,fract(spin+grid)),float3(1),base,rng,sum);
    }
    float3 light=simd_sum(arenaTotal(sum))/float(count),strips=simd_sum(sum.group[5])/float(count);
    if(lane!=0)return;
    cell+=uint(p[2].x)*n;
    float3 luma=float3(.2126f,.7152f,.0722f);
    float part=saturate(dot(strips,luma)/max(dot(light,luma),1e-5f));
    dst[cell]=uchar4(uchar3(round(fieldBytes(light/BOUNCE_SCALE)*255.f)),uchar(round(part*255.f)));
    dst[cell+2*n]=uchar4(round(yardFixtures<16>(x,p)*255.h));
}

// The surface field's teacher, and its truth: the light of field samples as
// the field shows them, in square-root HDR.
struct ArenaSample {
    float3 x,n;
    int id;
    // False inside another solid, where nobody sees it.
    bool open;
};
inline ArenaSample arenaSample(constant float4 *p,uint i) {
    ArenaSample s;
    s.open=teacherPoint(p,i,s.x,s.n,s.id) && (p[17].w==3 || !arenaSolid(s.x+.012f*s.n,p));
    return s;
}
// The light at a sample as seen straight on, or with `graze` as from all sides
// at a tenth of that angle's cosine. The polished floor stores no gloss: the
// live frame adds the lamps' and the mirrored room.
inline ArenaLight arenaTexel(ArenaRoom a,ArenaSample s,uint key,uint count,uint lane,bool graze,
                             thread BayLight &l) {
    constant float4 *p=a.p;
    Ray r=ray(s.x+3.f*s.n,-s.n);
    Hit h={3.f,s.n,s.id};
    float4 tex;
    l=yardLight<false,Bare>(r,h,p,a.map,a.probes,a.finish,a.colors,a.detail,0,tex,p[17].w==3,
                       s.id==1?1.f/min(p[15].z,p[15].w):0.f);
    // The charts of the monitors stand for all of them: light each as the
    // free part of the wall that they lie on.
    if(p[17].w==3)r.o.z=-6.2f;
    return arenaSurface(a,r,h,l,s.n,key,count,lane,s.id!=1,s.id!=1,graze);
}

// Ten responses per sample, as train_transfer.py reads them: the ordinary
// view, a distant grazing one, a contact shadow and a muzzle flash, then the
// ordinary view with one group of lamps out: each of the four nearest banks,
// the other banks, the lamps on walls, gantries and canopy. The first w is 0
// where another solid hides the sample. Those of the next three hold the root
// of the light that falls on it, which its neighbours average (LIGHT_PATHS of
// p[23].x paths). 32 lanes share a sample's paths.
constant uint LIGHT_PATHS=4;
kernel void volumeTransfer(device half4 *dst,constant float4 *p,
    texture2d<float> map [[texture(0)]],texture3d<half> probes [[texture(1)]],
    texture2d<float> finish [[texture(4)]],texture2d_array<float> colors [[texture(5)]],
    texture2d_array<float> detail [[texture(6)]],uint tid [[thread_position_in_grid]]) {
    uint i=tid/32+as_type<uint>(p[18].y),lane=tid%32;
    if(i>=uint(p[16].x)*uint(p[16].y))return;
    uint at=as_type<uint>(p[16].z)+i,key=ptHash(at^as_type<uint>(p[23].y)),count=uint(p[23].x);
    ArenaSample s=arenaSample(p,i);
    if(!s.open){
        // With p[18].z set the freight cases are gone, and only what they
        // cover is written.
        if(lane==0 && as_type<uint>(p[18].z)==0u)for(uint k=0;k<10;k++)dst[10*at+k]=0;
        return;
    }
    if(as_type<uint>(p[18].z)!=0u){
        bool covered=false;
        for(int k=0;k<YARD_COUNT;k++){
            float4 b=yardBoxes[k];
            float3 x=s.x+.012f*s.n;
            covered=covered || (yardCargo[k]!=0 && all(x.xz>b.xy) && all(x.xz<b.zw) && x.y<yardTops[k]);
        }
        if(!covered)return;
    }
    ArenaRoom room={p,map,probes,finish,colors,detail};
    BayLight l;
    ArenaLight light=arenaTexel(room,s,key,count,lane,false,l);
    float3 lit=arenaTotal(light),far=lit,glow=l.surface.emission;
    // Nobody asks the monitors for that view.
    if(s.id!=1 && p[17].w!=3)far=arenaTotal(arenaTexel(room,s,key^0x6a09e667u,count,lane,true,l));
    // The field keeps this for walls and ceilings only (surfaceLight).
    float3 white=0;
    if(s.id!=1 && s.id!=22 && p[17].w!=3)
        white=arenaWhite(room,s.x,s.n,key^0xbb67ae85u,max(count/LIGHT_PATHS,32u),lane);
    if(lane!=0)return;
    half3 root=half3(sqrt(white));
    dst[10*at]=half4(half3(sqrt(arenaFog(lit,3.f))),1);
    dst[10*at+1]=half4(half3(sqrt(arenaFog(far,18.f))),root.x);
    dst[10*at+2]=half4(half3(sqrt(arenaFog(glow+.32f*(lit-glow),3.f))),root.y);
    dst[10*at+3]=half4(half3(sqrt(arenaFog(lit+float3(.62f,.22f,.045f)*l.surface.tint,3.f))),root.z);
    for(uint k=0;k<6;k++)
        dst[10*at+4+k]=half4(half3(sqrt(arenaFog(max(lit-light.group[k],0.f),3.f))),1);
}

// The ordinary view alone, of every TRUTH_STRIDE-th sample, under the lamps
// of p. A sample that nobody sees keeps w at 0.
constant uint TRUTH_STRIDE=16;
kernel void volumeTrace(device half4 *dst,constant float4 *p,
    texture2d<float> map [[texture(0)]],texture3d<half> probes [[texture(1)]],
    texture2d<float> finish [[texture(4)]],texture2d_array<float> colors [[texture(5)]],
    texture2d_array<float> detail [[texture(6)]],uint tid [[thread_position_in_grid]]) {
    uint i=tid/32*TRUTH_STRIDE+as_type<uint>(p[18].y),lane=tid%32;
    if(i>=uint(p[16].x)*uint(p[16].y))return;
    ArenaSample s=arenaSample(p,i);
    if(!s.open)return;
    uint at=as_type<uint>(p[16].z)+i;
    ArenaRoom room={p,map,probes,finish,colors,detail};
    BayLight l;
    float3 rgb=arenaTotal(arenaTexel(room,s,ptHash(at^as_type<uint>(p[23].y)),uint(p[23].x),lane,false,l));
    if(lane==0)dst[at]=half4(half3(sqrt(arenaFog(rgb,3.f))),1);
}
