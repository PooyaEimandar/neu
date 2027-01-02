// NEUM. Four fixture visibility values per cell, indexed by grid parity
// so interpolation across a cell boundary never swaps the two nearest lights.
template<int taps>
inline half4 yardFixtures(float3 x,constant float4 *p) {
    int2 base=int2(floor(x.xz/float2(5,6)-float2(.5f,0)));
    half4 result=0;
    for(int j=0;j<4;j++){
        int2 ix=base+int2(j%2,j/2);
        float2 c=float2(ix)*float2(5,6)+float2(2.5f,0);
        if(abs(c.x)>yardX || abs(c.y)>yardZ)continue;
        half lit=0;
        for(int tap=0;tap<taps;tap++){
            float3 src=float3(c.x+((tap&1)?.125f:-.125f),5.26f,c.y+(tap+.5f-taps*.5f)*(2.56f/taps));
            Hit h=yardArchitecture(ray(x,src-x),p);
            lit+=h.t>.9999f?half(1.f/taps):0.h;
        }
        result[(ix.x&1)+2*(ix.y&1)]=lit;
    }
    return result;
}
kernel void bakeFixtures(constant float4 *p,texture3d<half,access::write> dst [[texture(0)]],
                         uint i [[thread_position_in_grid]]) {
    uint3 size=uint3(dst.get_width(),dst.get_height(),dst.get_depth()/2);
    uint3 q=uint3(i%size.x,i/size.x%size.y,i/(size.x*size.y));
    float3 x=(float3(q)+.5f)/float3(size)*float3(2*yardX,yardH,2*yardZ)-float3(yardX,0,yardZ);
    q.z+=uint(p[2].x)*size.z;
    dst.write(yardFixtures<4>(x,p),q);
}
inline float3 fixtureLamp(float2 c){
    float3 zone=mix(lampColor(c.y),yardColor(c),.13f);
    // Centres are (5i+2.5,6j), always a quarter-cell off the grid.
    return mix(float3(1),zone,.79f)*1.14f;
}
inline float fixtureEdge(float2 d) {
    float2 mask=1.f-smoothstep(float2(3.95f,4.74f),float2(5,6),abs(d));
    return mask.x*mask.y;
}
// The shine of the lamps on walls, gantries and canopy. The light grid holds
// their light but not where it comes from. LensMap lists every lens, and for
// each cell of about a metre, way a surface can face and gate state the
// LENS_NEAR that light a surface there most, 65535 for none.
constant uint LENS_NEAR=6;
constant uint3 LENS_CELLS=uint3(36,6,42);
struct Lens {
    // The middle, and half the length.
    float4 at;
    // Light over pi, and from the lowest bit on: the axis it runs along,
    // whether it faces up its other axis, that axis, and its circuit's bit
    // and word.
    packed_float3 power;
    uint code;
};
struct LensMap {
    ushort near[LENS_CELLS.x*LENS_CELLS.y*LENS_CELLS.z*12*LENS_NEAR];
    Lens lens[ARENA_LENSES];
};
inline uint lensFace(float3 n) {
    float3 a=abs(n);
    uint axis=a.x>=max(a.y,a.z)?0u:(a.y>=a.z?1u:2u);
    return 2*axis+uint(n[axis]>0);
}
inline uint lensCell(float3 x,uint face,float open) {
    float3 q=(x+float3(yardX,0,yardZ))/float3(2*yardX,yardH,2*yardZ)*float3(LENS_CELLS);
    uint3 c=uint3(clamp(q,float3(0),float3(LENS_CELLS)-1));
    return LENS_NEAR*((((uint(open)*6+face)*LENS_CELLS.y+c.y)*LENS_CELLS.z+c.z)*LENS_CELLS.x+c.x);
}
// Masks for the axes that a lens runs and faces along, as the GPU would keep a
// vector in memory to index it, and the sign of the latter.
inline float3 lensAlong(Lens l) {
    return float3(uint3(0,1,2)==(l.code&3u));
}
inline float3 lensNormal(Lens l) {
    return float3(uint3(0,1,2)==(l.code>>3&3u))*((l.code&4u)!=0?1.f:-1.f);
}
// First the lenses, without power where a wall has no room for a fitting.
kernel void listLenses(device LensMap &map,constant float4 *p,uint i [[thread_position_in_grid]]) {
    if(i>=ARENA_LENSES)return;
    ArenaLens l=arenaLens(i,p);
    uint along=l.along.x>.5f?0u:(l.along.y>.5f?1u:2u),face=lensFace(l.normal);
    map.lens[i]={float4(l.at,l.half_size.x),packed_float3(l.out?float3(0):l.power),along|face<<2|l.bit<<5|l.word<<10};
}
// Then those that matter in each cell.
kernel void bakeLenses(device LensMap &map,constant float4 *p,uint i [[thread_position_in_grid]]) {
    uint cells=LENS_CELLS.x*LENS_CELLS.y*LENS_CELLS.z;
    uint face=i/cells,c=i%cells;
    if(face>=6)return;
    float3 n=0;
    n[face/2]=(face&1)?1.f:-1.f;
    float3 size=float3(2*yardX,yardH,2*yardZ)/float3(LENS_CELLS);
    float3 middle=(float3(c%LENS_CELLS.x,c/(LENS_CELLS.x*LENS_CELLS.z),c/LENS_CELLS.x%LENS_CELLS.z)+.5f)*size-float3(yardX,0,yardZ);
    // Look from nine points of the surface that the cell holds, if any: what
    // the middle alone sees would change at the borders of the cells.
    float3 points[9];
    uint count=0;
    float reach=abs(dot(size,n));
    for(int k=0;k<9;k++){
        float2 off=.45f*float2(k%3-1,k/3-1);
        float3 from=middle+size*(face<2?float3(0,off):(face<4?float3(off.x,0,off.y):float3(off,0)))+.45f*reach*n;
        Hit h=yardArchitecture(ray(from,-n),p);
        if(h.t<reach && dot(h.n,n)>.7f)points[count++]=from+(.05f-h.t)*n;
    }
    if(count==0)points[count++]=middle+.05f*n;
    float best[LENS_NEAR];
    ushort chosen[LENS_NEAR];
    for(uint k=0;k<LENS_NEAR;k++){
        best[k]=0;
        chosen[k]=65535;
    }
    for(uint j=0;j<ARENA_LENSES;j++){
        float4 at=map.lens[j].at;
        if(distance(at.xyz,middle)>=LENS_REACH+at.w+1)continue;
        Lens l=map.lens[j];
        float power=l.power[1];
        float3 along=lensAlong(l),normal=lensNormal(l);
        if(power<=0)continue;
        float light=0;
        for(uint c=0;c<count;c++){
            float3 x=points[c],d=at.xyz-x;
            float3 close=d-along*clamp(dot(d,along),-at.w,at.w);
            float d2=dot(close,close)+.05f;
            // Somewhere in the cell the lens may be in front of the surface.
            if(d2>=LENS_REACH*LENS_REACH || dot(n,d)+at.w*abs(dot(n,along))<-.1f)continue;
            float here=power*(.5f-.5f*dot(normal,close)*rsqrt(d2))*lensFade(d2)/d2;
            if(here<=max(light,best[LENS_NEAR-1]))continue;
            bool seen=false;
            for(int k=-1;k<=1 && !seen;k++)
                seen=yardArchitecture(ray(x,d+.8f*k*at.w*along),p).t>.999f;
            if(seen)light=here;
        }
        if(light<=0)continue;
        uint k=LENS_NEAR-1;
        for(;k>0 && best[k-1]<light;k--){
            best[k]=best[k-1];
            chosen[k]=chosen[k-1];
        }
        best[k]=light;
        chosen[k]=ushort(j);
    }
    uint first=lensCell(middle,face,p[2].x);
    for(uint k=0;k<LENS_NEAR;k++)map.near[first+k]=chosen[k];
}
// Take each lens at the point of its tube that the mirrored view passes
// closest to, dimmed by the part of the tube that the highlight covers.
// Nothing tests for a wall in between. `geom` faces as the wall does.
inline float3 lensShine(float3 x,float3 geom,float3 n,float3 eye,float rough,float3 f0,
                        device const LensMap &map,constant float4 *p) {
    device const ushort *near=map.near+lensCell(x+.05f*geom,lensFace(geom),p[2].x);
    float3 m=2*dot(eye,n)*n-eye,sum=0;
    float spread=2*max(.09f,rough*rough);
    #pragma clang loop unroll(disable)
    for(uint k=0;k<LENS_NEAR;k++){
        uint id=near[k];
        if(id==65535)break;
        Lens l=map.lens[id];
        if((reinterpret_cast<constant uint *>(p)[l.code>>10]>>(l.code>>5&31u)&1u)!=0)continue;
        float3 along=lensAlong(l);
        float3 d=l.at.xyz-x;
        float b=dot(m,along);
        d+=along*clamp((b*dot(d,m)-dot(d,along))/max(1.f-b*b,1e-4f),-l.at.w,l.at.w);
        float dd=dot(d,d),inv=rsqrt(dd);
        float3 dir=d*inv;
        float nl=dot(n,dir);
        if(nl<=0 || dd>=LENS_REACH*LENS_REACH)continue;
        float front=.5f-.5f*dot(dir,lensNormal(l)),run=dot(dir,along);
        float side=max(sqrt(max(0.f,1.f-run*run)),.1f);
        float part=min(1.f,spread/(inv*side*l.at.w));
        sum+=min(float3(l.power)*(front*nl/max(.004f,dd)*lensFade(dd)),8.f)*part*frontGloss(n,eye,dir,rough,f0);
    }
    return sum;
}

// The luminance that no lamp accounts for, so that shares of the light stay
// finite in the darkest corners.
constant float LIGHT_LEFT=.01f;
// The colour of a surface without the shade that the shaders paint into the
// corners of the room: light that was traced has its own there.
inline float3 plainColor(BayLight l) {
    Surface s=l.surface;
    float ao=max(s.ao,.01f);
    return clamp(frontDiffuse(s)*(min(1.f,ao/max(l.diffuse,.01f))/ao),0.f,.92f);
}
// What a wall sends on of the light that falls on it (surfaceLight), which was
// traced for a flat face in an empty room. The nearest banks and the light
// grid tell how the grain of the surface, a pit in it or a fighter in the way
// changes that. `open` comes from frontIncident.
inline float3 wallColor(BayLight l,float3 light,float3 diffuse,float open) {
    float3 luma=float3(.2126f,.7152f,.0722f);
    float now=LIGHT_LEFT+dot(diffuse+BOUNCE_SCALE*l.indirect,luma);
    float flat=LIGHT_LEFT+open+BOUNCE_SCALE*dot(l.lamp,luma);
    return plainColor(l)*light*min(now/flat,3.f);
}

// The straight light of the four nearest banks on a wall near the camera.
// Return the luminance of what falls on a flat face there without fighters.
inline float frontIncident(float3 x,float3 normal,float3 eye,BayLight l,constant float4 *p,
    texture3d<half> fixtures,thread float3 &diffuse,thread float3 &spec) {
    float4 vis=fixtureVisibility(fixtures,x,normal,p[2].x,deadBankWeight(x,p));
    diffuse=0;spec=0;
    float open=0;
    uint cast=castersAt(x,normal,p);
    int2 base=int2(floor(x.xz/float2(5,6)-float2(.5f,0)));
    for(int j=0;j<4;j++){
        int2 ix=base+int2(j%2,j/2);
        float2 c=float2(ix)*float2(5,6)+float2(2.5f,0);
        if(abs(c.x)>yardX || abs(c.y)>yardZ)continue;
        float3 d=float3(c.x,5.26f,c.y)-x;
        float3 dir=normalize(d);
        float power=13.5f*vis[(ix.x&1)+2*(ix.y&1)]*fixtureEdge(d.xz)*saturate(dir.y)/(.45f+dot(d,d));
        if(power<=0)continue;
        if(anyOutage(p))power*=bankPower(bankOut(c,p));
        float3 incident=fixtureLamp(c)*power;
        open+=saturate(dot(normal,dir))*dot(incident,float3(.2126f,.7152f,.0722f));
        float nl=saturate(dot(l.normal,dir));
        if(nl<=0.f)continue;
        incident*=nl;
        if(cast!=0u)incident*=1.f-fighterShade(x,d,p,cast);
        diffuse+=incident;
        spec+=incident*frontGloss(l.normal,eye,dir,l.surface.rough,frontF0(l.surface));
    }
    return open;
}

// The live wall pass at a single point, through the trained output filter.
// Collapse its taps over one surface so edge pixels never pick up another material.
inline half3 fieldTarget(MapFeatures f,constant half4 *w) {
    half4 a[4],b[4];
    MapCode code;
    matrixLayer<32,4,28>(f.x,w,a);
    matrixLayer<16,4>(a,w+MAP_SECOND,b);
    matrixLayer<16,2>(b,w+MAP_THIRD,code.h);
    // The point decoder has one pre-summed float4 per input and a bias.
    constant float4 *head=reinterpret_cast<constant float4 *>(w+MAP_DECODER);
    float3 color=head[8].xyz;
    for(int k=0;k<8;k++)
        color+=head[k].xyz*float(code.h[k/4][k%4]);
    return half3(clamp(color,0.f,3.f));
}

inline void frontPrimary(thread MapFeatures &f,BayLight l,Hit h,float3 diffuse,
                         float3 spec,float3 glow,float contact) {
    f.x[0]=rootFeature(frontDiffuse(l.surface)*contact,l.surface.rough);
    f.x[1]=rootFeature(diffuse,h.t/32);
    f.x[2]=rootFeature(glow,l.surface.ao);
    f.x[3]=rootFeature(l.indirect,l.rim);
    f.x[4]=rootFeature(spec,saturate(.5f+.5f*h.n.y));
}

// Assemble unshaded material and lighting features with a single copy of
// the full Frontline surface shader for the primary and glossy floor rays.
inline MapFeatures frontFeatures(uint pixel,constant float4 *p,device const LensMap &lenses,texture2d<float> map,
    texture3d<half> probes,texture2d<half> shadow,texture3d<half> fixtures,texture2d<float> finish,
    texture2d_array<float> colors,texture2d_array<float> detail,thread float &depth,
    thread uchar &surface,float3 light=float3(0),float2 offset=float2(0)) {
    Ray r=bayRay(pixel,p,offset);
    MapFeatures f={};
    depth=0;
    float amount=0;
    #pragma clang loop unroll(disable)
    for(int pass=0;pass<2;pass++){
        Hit h=yardArchitecture(r,p);
        float4 tex;
        BayLight l=yardLight<false>(r,h,p,map,probes,finish,colors,detail,depth,tex);
        float3 x=r.o+r.d*h.t;
        float3 diffuse,spec;
        float open=frontIncident(x,h.n,-r.d,l,p,fixtures,diffuse,spec);
        float3 glow=l.surface.emission+l.accents*l.surface.ao;
        if(pass==1){
            f.x[5]=rootFeature(frontDiffuse(l.surface)*amount,amount);
            f.x[6]=rootFeature(diffuse+l.indirect,length(spec));
            f.x[7]=rootFeature(glow*amount,l.distance/32);
            break;
        }
        depth=h.t;
        // Reserve zero for live lighting. Never remember a reflected robot,
        // moving contact shadow, shutter or an animated instrument panel.
        int block=h.id-32;
        bool cabinet=(block>=12 && block<=15) || block==40 || block==41 ||
            (h.id==3 && x.x< -17.9f && abs(x.z)<12.4f);
        bool dynamic=h.id==1 || h.id==22 || h.id==8 || h.id==23 ||
            (cabinet && abs(x.y-1.51f)<.44f) || castersAt(x,h.n,p)!=0u;
        int axis=abs(h.n.x)>.5f?0:(abs(h.n.y)>.5f?1:2);
        surface=dynamic?uchar(0):uchar(3*h.id+axis);
        float contact=(h.id==1||h.id==22)?teamShadow(x.xz,p,shadow):1.f;
        frontPrimary(f,l,h,diffuse,spec,glow,contact);
        if(h.id!=1){
            f.x[5]=rootFeature(wallColor(l,light,diffuse,open),0.f);
            f.x[6]=rootFeature(lensShine(x,h.n,l.normal,-r.d,l.surface.rough,frontF0(l.surface),lenses,p),0.f);
            break;
        }
        amount=sheen(tex,-r.d.y);
        r=floorRay(r,h,tex,map);
    }
    return f;
}

kernel void frontEncode(device MapCode *latent,device half *depth,constant half4 *weights,device uchar *tags,device const LensMap &lenses,constant float4 *p,
    texture2d_array<float> colors [[texture(5)]],texture2d_array<float> detail [[texture(6)]],
    texture2d<float> map [[texture(0)]],texture3d<half> probes [[texture(1)]],
    texture2d<float> finish [[texture(4)]],texture2d<half> shadow [[texture(2)]],texture3d<half> fixtures [[texture(3)]],
    uint i [[thread_position_in_grid]]) {
    float z;
    // Only the offline supersampling teacher offsets the ray. Live rays stay
    // centered and share the same projection as depth tests and native rigs.
    uchar surface;
    if(outsideRaster(i,p))return;
    MapFeatures f=frontFeatures(i,p,lenses,map,probes,shadow,fixtures,finish,colors,detail,z,surface,float3(0),p[15].xy+rasterOffset(i,p));
    // Never store a removable case in the spatial field's view cache.
    // A breach can then invalidate just this surface rather than every view.
    int block=int(surface)/3-32;
    if(p[15].z>0 && block>=0 && block<YARD_COUNT && yardCargo[block])surface=0;
    tags[i]=surface;
    latent[i]=encodeSurface(f,weights);
    depth[i]=half(z);
}
