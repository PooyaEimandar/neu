// Phase 14. Sparse neural surface field. Only grid labels and interpolation
// coordinates are explicit. All arena RGB comes from the learned decoder.
struct VolumeGrid {
    float4 dims;
    float axis[3][128];
};
struct Chart {
    float4 uv;
    float4 image;
    float4 meta;
};
struct FieldPoint {
    float t;
    uint sheet;
};
inline int locateCell(device const float *knots,int count,float v) {
    int lo=0, hi=count;
    for(int k=0;k<7;k++){
        int mid=(lo+hi)/2;
        if(knots[mid]<=v)lo=mid;
        else hi=mid;
    }
    return lo;
}

// Walk nonuniform occupancy cells in camera order. Closed, solid cells
// terminate at their entering face. The two inclines occupy only the part
// below a linearly interpolated top inside the floor cells.
inline FieldPoint fieldPoint(Ray r,device const VolumeGrid &grid,
                             device const Chart *sheets,constant float4 *p) {
    device const uchar *label=reinterpret_cast<device const uchar *>(&grid)+sizeof(VolumeGrid);
    int3 dims=int3(grid.dims.xyz);
    int3 c=int3(locateCell(grid.axis[0],dims.x,r.o.x),
                locateCell(grid.axis[1],dims.y,r.o.y),
                locateCell(grid.axis[2],dims.z,r.o.z));
    int3 step=select(int3(-1),int3(1),r.d>=0.f);
    int3 forward=max(step,0);
    int3 edge=c+forward;
    float3 next=(float3(grid.axis[0][edge.x],grid.axis[1][edge.y],grid.axis[2][edge.z])-r.o)*r.inv;
    next=select(next,float3(1.e7f),abs(r.d)<.000001f);
    float entry=0;
    uint face=0;
    for(int j=0;j<384;j++){
        float end=vmin(next);
        uint cell=label[(c.z*dims.y+c.y)*dims.x+c.x];
        if(cell==2 && r.d.y<.22f) {
            float z=r.o.z+(.5f*(entry+end))*r.d.z;
            float slope=abs(z)>landingZ?copysign(rise/(rampEnd-landingZ),z):0;
            float denom=r.d.y+slope*r.d.z;
            float t=((slope==0?rise:abs(slope)*rampEnd)-r.o.y-slope*r.o.z)/min(-.000001f,denom);
            if(denom<0 && t>=entry-.0001f && t<=end+.0001f && t>.0001f)
                return {t,2*6+5};
        } else if(cell>2 && entry>.00001f && end>entry){
            Chart ch=sheets[cell*6+face];
            uint id=uint(ch.image.w);
            bool open=(id==8 && p[2].x>0) || (id==23 && p[2].x==0);
            if(id==Pipe){
                float3 profile=pipeProfile(r.o.x+entry*r.d.x);
                Hit pipe={end+.00001f,float3(0),0};
                conduit(r,pipe,profile.xy,profile.z);
                if(pipe.id==Pipe && pipe.t>=entry-.0001f){
                    uint f=abs(pipe.n.x)>abs(pipe.n.y)?uint(pipe.n.x>0):4u+uint(pipe.n.y>0);
                    return {pipe.t,cell*6+f};
                }
            }else if((!open || grid.axis[1][c.y]>=2.75f) && !(uint(ch.meta.z)&uint(p[7].z)))return {entry,cell*6+face};
        }
        int a=next.x<=end?0:(next.z<=end?2:1);
        entry=end;
        face=uint((a==0?0:(a==2?2:4))+(step[a]<0?1:0));
        c[a]+=step[a];
        if(c[a]<0 || c[a]>=dims[a])return {entry,6+face};
        next[a]=(grid.axis[a][c[a]+forward[a]]-r.o[a])*r.inv[a];
    }
    return {60.f,6};
}

// The codebook field (NEUVOL06) starts its codes with a table of whole
// codes and follows it with a two-byte index per sample. The loader puts the
// table's size, a u32, in weights[242].xy, and zero for the other fields.
inline uint codeBook(constant half4 *weights) {
    return as_type<uint>(weights[242].xy);
}
// The code of sample `at`, 0 to 255 a channel, through the table if any.
inline half4 codeAt(device const uchar4 *codes,uint book,uint at) {
    if(book!=0)at=reinterpret_cast<device const ushort *>(codes+book)[at];
    return half4(codes[at]);
}

inline half4 latentAt(device const uchar4 *codes,uint book,Chart s,float2 uv,constant float4 *p) {
    uint2 size=uint2(s.image.xy);
    uint start=as_type<uint>(s.image.z);
    if(s.meta.w==2 && p[2].x==0)start+=size.x*size.y;
    float2 xy=clamp((uv-s.uv.xy)*s.uv.zw-.5f,float2(0),float2(size-1));
    uint2 a=uint2(xy),b=min(a+1,size-1);
    half2 f=half2(fract(xy));
    uint row0=start+a.y*size.x,row1=start+b.y*size.x;
    uint4 at=uint4(row0+a.x,row0+b.x,row1+a.x,row1+b.x);
    // All four indices before any table read, so the loads overlap.
    if(book!=0){
        device const ushort *index=reinterpret_cast<device const ushort *>(codes+book);
        at=uint4(index[at.x],index[at.y],index[at.z],index[at.w]);
    }
    half4 top=mix(half4(codes[at.x]),half4(codes[at.y]),f.x);
    half4 bottom=mix(half4(codes[at.z]),half4(codes[at.w]),f.x);
    return mix(top,bottom,f.y)*(2.h/255.h)-1.h;
}

// The mean code of the samples that a pixel covers, where it covers several of
// them. renderer/practice/levels.h has the smaller images of a chart: whole codes,
// so two samples there read as much as one above.
inline half4 levelAt(device const uchar4 *codes,Chart s,float2 uv,uint level,constant float4 *p) {
    uint2 size=uint2(s.image.xy);
    uint start=as_type<uint>(s.meta.x),all=0,skip=0;
    #pragma clang loop unroll(full)
    for(uint k=1;k<=3;k++){
        size=(size+1)/2;
        if(k==level)skip=all;
        all+=size.x*size.y;
    }
    size=uint2(s.image.xy);
    for(uint k=0;k<level;k++)size=(size+1)/2;
    start+=skip+(s.meta.w==2 && p[2].x==0?all:0u);
    float2 xy=clamp((uv-s.uv.xy)*s.uv.zw*exp2(-float(level))-.5f,float2(0),float2(size-1));
    uint2 a=uint2(xy),b=min(a+1,size-1);
    half2 f=half2(fract(xy));
    uint row0=start+a.y*size.x,row1=start+b.y*size.x;
    half4 top=mix(half4(codes[row0+a.x]),half4(codes[row0+b.x]),f.x);
    half4 bottom=mix(half4(codes[row1+a.x]),half4(codes[row1+b.x]),f.x);
    return mix(top,bottom,f.y)*(2.h/255.h)-1.h;
}

// The code of what a camera's pixel covers, `distance` away. Two samples lie along
// the slant. The width of each is that of the pixel, drawn out by a part of what
// the two leave of the slant.
inline half4 codeSeen(device const uchar4 *codes,uint book,Chart s,float2 uv,float2 eye,float facing,
                      float distance,uint pixel,constant float4 *p) {
    float sight=1.f-.24f*smoothstep(0.f,1.f,p[9].y);
    float wide=distance*(1.52f/NEU_WORLD_WF)*sight,slant=1.f/max(.02f,facing);
    float cover=wide*s.uv.z*powr(max(1.f,.5f*slant),.6f);
    // Neighbouring pixels and the two samples take turns between the levels
    // around the right one, so no line shows where the level changes.
    uint2 at=uint2(pixel%NEU_WORLD_W,pixel/NEU_WORLD_W)&1;
    float turn=.125f+.25f*float(2*(at.x^at.y)+at.y);
    float lod=min(log2(cover)+.65f,3.f);
    if(lod+turn<1.f)return latentAt(codes,book,s,uv,p);
    float2 apart=eye*(.25f*wide*slant*rsqrt(max(1.e-8f,dot(eye,eye))));
    return .5h*(levelAt(codes,s,uv-apart,min(3u,uint(lod+turn)),p)+
                levelAt(codes,s,uv+apart,clamp(uint(lod+fract(turn+.5f)),1u,3u),p));
}

// The lamp-aware field (NEUVOL02) stores two more first-layer rows after
// the original decoder, for the share of bank and strip light that is out.
// The loader zeroes them for NEUVOL01 and sets this flag only for NEUVOL02.
inline bool lampField(constant half4 *weights) {
    return weights[241].x>0.h;
}

inline half3 fieldRadiance(half4 code,half4 pose,half2 lamps,constant half4 *weights) {
    half4 a[6],b[6];
    constant half4x4 *in=reinterpret_cast<constant half4x4 *>(weights),*last=in+51;
    #pragma clang loop unroll(full)
    for(int out=0;out<6;out++)a[out]=weights[48+out]+in[2*out]*code+in[2*out+1]*pose;
    if(any(lamps!=0.h)){
        #pragma clang loop unroll(full)
        for(int out=0;out<6;out++)a[out]=fma(lamps.y,weights[235+out],fma(lamps.x,weights[229+out],a[out]));
    }
    #pragma clang loop unroll(full)
    for(int out=0;out<6;out++)a[out]=max(a[out],.1h*a[out]);
    matrixLayer<24,6>(a,weights+54,b);
    half4 sum=weights[228];
    #pragma clang loop unroll(full)
    for(int k=0;k<6;k++)sum+=last[k]*b[k];
    half3 root=sum.xyz;
    root=clamp(root,0.h,3.h);
    return root*root;
}
inline half3 fieldRadiance(half4 code,half4 pose,constant half4 *weights) {
    return fieldRadiance(code,pose,0,weights);
}

// Decode each learned animation slice once. Filtering must average radiance,
// because averaging quantised latents before the nonlinear MLP loses thin text.
kernel void volumeReadouts(device const uchar4 *codes,constant half4 *weights,
    texture2d_array<half,access::write> dst [[texture(0)]],uint i [[thread_position_in_grid]]) {
    uint layer=i/(256*224);
    uint code=i+(layer/8)*(256*224); // skip each legacy shattered frame
    half3 rgb=fieldRadiance(codeAt(codes,codeBook(weights),code)*(2.h/255.h)-1.h,0,weights);
    dst.write(half4(rgb,1.h),uint2(i%256,(i/256)%224),layer);
}

inline bool instrumentAperture(Chart s,uint face,float2 uv,thread float2 &q,thread int &column) {
    uint id=uint(s.image.w);
    q=float2((fract(uv.x*.922f)-.5f)/.922f,uv.y-1.51f);
    column=int(floor(uv.x*.922f))+24;
    uint panel=id==3?6u:(id>=72?id-68:id-44);
    return all(abs(q)<=float2(.30435f,.27f)) && lcdMounted(panel,face,column);
}

inline bool instrumentLight(thread half3 &rgb,Chart s,uint face,float2 uv,float distance,
    float facing,constant float4 *p,texture2d_array<half> panels) {
    float2 q;
    int column;
    if(!instrumentAperture(s,face,uv,q,column))return false;
    uint id=uint(s.image.w);
    uint panel=id==3?6u:(id>=72?id-68:id-44);
    uint word=(panel*4+face)*2+uint(column)/32;
    bool broken=(as_type<uint>(p[24+word/4][word%4])&(1u<<uint(column%32)))!=0;
    bool blackout=(as_type<uint>(p[102+word/4][word%4])&(1u<<uint(column%32)))!=0;
    if(blackout && !broken){
        rgb=half3(.004h,.006h,.009h)*half(.4f+powr(1.f-facing,4.f));
        return true;
    }
    Wreck wreck={};
    float gap=1,tick=p[23].w;
    if(broken){
        wreck=panelWreck(word,uint(column),p);
        tick=wreck.tick;
        gap=wreckGap(q,wreck);
        if(gap<0){
            // The wall pass lights the open housing for the camera. In a
            // reflection it is a dim shape behind the frame.
            rgb=half3(wreckInside(q,float2(0),gap,wreck,.01f).tint*.12f);
            return true;
        }
    }
    uint frame=uint(tick)/12%14;
    uint bank=uint(column%3)*8;
    uint layer=bank+min(frame,14u-frame);
    uint next=(frame+1)%14;
    uint nextLayer=bank+min(next,14u-next);
    float2 st=q*float2(face==1 || face==2?-1.f:1.f,1.f)/float2(.60f,.52f)+.5f;
    float pixel=distance*(1.52f/NEU_WORLD_WF)*(1.f-.24f*smoothstep(0.f,1.f,p[9].y));
    float footprint=pixel*428.f;
    // Limit the across-panel footprint at oblique angles. Two displaced taps
    // preserve vertical detail on the wall of screens during a sideways run.
    float ratio=min(4.f,1.f/max(facing,.12f));
    float lod=max(0.f,log2(max(.5f,footprint*max(1.f,.5f*ratio)))-.42f);
    constexpr sampler lcd(filter::linear,mip_filter::linear,address::clamp_to_edge);
    float2 du=float2(.25f*pixel*(ratio-1.f)/.60f,0);
    // Interpolate in linear light at the panel clock. A shot freezes the
    // exact subframe and keeps the fracture and lens glare independent.
    half3 a=panels.sample(lcd,st-du,layer,level(lod)).rgb+
            panels.sample(lcd,st+du,layer,level(lod)).rgb;
    half3 b=panels.sample(lcd,st-du,nextLayer,level(lod)).rgb+
            panels.sample(lcd,st+du,nextLayer,level(lod)).rgb;
    rgb=mix(a,b,half(fract(tick/12.f)))*half(.5f*(.74f+.26f*facing));
    if(broken) {
        // Evaluate fractures in physical space BEFORE the orientation flip.
        GlassFault f=wreckGlass(q,wreck,gap,clamp(.54f*pixel,.00045f,.008f));
        float glare=(.003f+.21f*powr(1-facing,4.f))*(.31f+.93f*f.grain);
        if(blackout){
            rgb=half3((float3(.57f,.77f,1.f)*glare+float3(.59f,.8f,.91f)*f.glint)*f.cover);
        }else{
            float3 fluid=(float3(rgb)*f.dead+f.fault)*f.leak;
            fluid+=float3(.085f,.013f,.135f)*f.leak*(1.f-f.leak);
            rgb=half3((fluid+float3(.57f,.77f,1.f)*glare+float3(.59f,.8f,.91f)*f.glint)*f.cover);
        }
    }
    return true;
}

// Whether the sightline to an aperture passes where its glass has fallen out.
inline bool instrumentOpen(Chart s,uint face,float2 q,int column,constant float4 *p) {
    uint id=uint(s.image.w);
    uint word=((id==3?6u:(id>=72?id-68:id-44))*4+face)*2+uint(column)/32;
    if(!(as_type<uint>(p[24+word/4][word%4])&(1u<<uint(column%32))))return false;
    return wreckGap(q,panelWreck(word,uint(column),p))<0;
}

// The host bins fixed-surface strikes by block. The two packed words
// are two coordinates plus the next index, face, radius, depth and material.
inline uint pitHead(uint id,uint face,constant float4 *p){
    if(face>=4 || (id<32 && id!=3))return 0;
    uint block=id==3?YARD_COUNT:id-32;
    return as_type<uint>(p[204+block/4][block%4]);
}
inline void excavate(thread BayLight &l,thread Hit &h,float3 x,float3 d,uint face,
                     uint next,constant float4 *p){
    constant float *data=(constant float *)(p+215);
    float2 uv=face<2?x.zy:x.xy;
    float best=0;
    while(next!=0){
        uint at=(next-1)*2;
        uint word=as_type<uint>(data[at+1]);
        next=word&63;
        if(((word>>6)&3)!=face)continue;
        uint coords=as_type<uint>(data[at]);
        float2 q=uv-.001f*float2(int((coords&65535u)^32768u)-32768,
                                 int((coords>>16)^32768u)-32768);
        float radius=float((word>>8)&255)*.001f;
        if(dot(q,q)>=radius*radius)continue;
        bool steel=(word>>24)!=0;
        // Fractured aggregate and bent edges break up the circular cut.
        // Keep the axis intact so a central strike reaches full depth.
        float phi=atan2(q.y,q.x);
        float notch=.12f+.057f*sin(phi*7.f)+.024f*sin(phi*23.f)
                    +.041f*cos(phi*11.f)+.064f*hash21(floor(uv*419.f));
        radius*=1.f-notch*(steel?.41f:1.f);
        if(dot(q,q)>=radius*radius)continue;
        // Exit the spherical void through exposed aggregate or dented
        // sheet metal. Retain the deepest intersection on overlap.
        float depth=float((word>>16)&255)*.001f;
        float R=.5f*(radius*radius/depth+depth);
        float3 center=h.n*(R-depth)-(face<2?float3(0,q.y,q.x):float3(q,0));
        float b=dot(center,d);
        float travel=b+sqrt(max(0.f,b*b+R*R-dot(center,center)));
        if(travel<=best)continue;
        best=travel;
        float3 n=(center-travel*d)/R;
        float exposure=saturate(1.f+travel*dot(h.n,d)/depth);
        l.normal=n;
        l.surface.mat=steel?0:4;
        l.surface.rough=steel?.31f:.85f;
        l.surface.metallic=steel?.86f:0.f;
        l.surface.ao=.25f+.75f*exposure;
        l.surface.tint=(steel?float3(1.3f,1.2f,1.12f):float3(1.24f,1.11f,.97f))*l.surface.ao;
        l.surface.emission=0;
    }
    h.t+=best;
}

// A sample footprint of one means the stored field already has enough
// detail. Only decode both networks within the narrow transition band.
// Keep labels on one glyph set through the entire sightline.
inline float wallBlend(Chart chart,uint face,float distance,constant float4 *p) {
    uint id=uint(chart.image.w);
    if(id==2 || id==Beam || id==Pipe || id==28 || id==24)return 0.f;
    if(face<4){
        if(!(id==3 || id==8 || (id>=23 && id<=27) || id>=32))return 1.f;
        if(pitHead(id,face,p)!=0)return 0.f;
        if((id==3 || id>=32) && faceCircuits(int(id)-32,face,p)!=0u)return 0.f;
        if((id>=25 && id<=27) || id==42 || id==43 || id==50 || id==51)return 0.f;
    }else if(face==4 || id<32)return 1.f; // The tops of crates and walls follow.
    float pixel=distance*(1.52f/NEU_WORLD_WF)*(1.f-.24f*smoothstep(0.f,1.f,p[9].y));
    return smoothstep(.55f,1.f,pixel*chart.uv.z);
}

// Reflections read baked codes. Suppress failed lens images on these
// secondary rays as well, without dispatching another material network.
inline half circuitReflection(uint id,uint face,float3 x,constant float4 *p) {
    if(id==2){
        float2 center=yardGrid(x.xz);
        float2 q=x.xz-center;
        uint mask=bankOut(center,p);
        if((mask&(q.x<0?1u:2u)) && abs(abs(q.x)-.125f)<.113f && abs(q.y)<1.39f)return .014h;
    }else if((id==28 || id==24) && face==4){
        bool canopy=id==28;
        float2 uv=canopy?x.xz:x.zx;
        float s=canopy?2.27f:2.34f;
        float v=uv.y-(canopy?0.f:8.63f);
        int bit=int(round(v/s))+(canopy?11:x.z>0?4:1);
        float axis=canopy?-14.13f:copysign(2.26f,x.z);
        if(abs(uv.x-axis)<.115f && grid(v/s)<.41f && (as_type<uint>(p[203].x)&(1u<<bit)))return .014h;
    }else if((id==3 || id>=32) && face<4){
        int block=int(id)-32;
        uint circuit=faceCircuits(block,face,p);
        if(circuit!=0u){
            float2 uv=face<2?x.zy:x.xy;
            YardLamp lamp=wallLamp(block,face<2,face<2?x.x:x.z,uv.x);
            float2 q=abs(uv-lamp.center);
            if(lamp.vertical)q=q.yx;
            if(lampOut(circuit,lamp.slot) && q.x<lamp.extent && q.y<lamp.width)return .014h;
        }
    }
    return 1.h;
}

// Share of a baked surface's diffuse light that is left. Indirect light
// weighs as in the Hybrid shader and direct light as in the wall pass.
// Floors keep their own bank falloff and projected shadows, so only a dead
// wall strip changes them here. The lamp-aware field takes dead lamps as
// inputs of their own (lampsOut): then only the fighters count here, as a
// share of the light that the lamps still give.
inline float fieldShare(float3 x,float3 n,bool ground,constant float4 *p,
    texture3d<half> probes,texture3d<half> fixtures,texture3d<half> lost,uint fighters,bool lamps=false) {
    bool out=anyOutage(p);
    float dead=out?deadBankWeight(x,p):0.f;
    bool strips=out && !lamps,tubes=!lamps && !ground && dead>0;
    if(!strips && !tubes && fighters==0u)return 1.f;
    constexpr sampler interp(filter::linear,address::clamp_to_edge);
    float3 size=float3(2*yardX,yardH,2*yardZ),origin=float3(yardX,0,yardZ);
    float3 v=(x+.17f*n+origin)/size;
    v.z=.5f*(clamp(v.z,.004f,.996f)+p[2].x);
    float4 probe=float4(probes.sample(interp,v,level(0)));
    float3 now=relight(true,probes,probe,x+.17f*n,p,false,tubes,fighters).rgb;
    float3 luma=float3(.2126f,.7152f,.0722f);
    float before=BOUNCE_SCALE*dot(probe.rgb,luma),after=LIGHT_LEFT+BOUNCE_SCALE*dot(now,luma);
    // The grid has lost its dead strips. The field that knows nothing of dead
    // lamps still shows them.
    if(strips)before/=max(float(lost.sample(interp,v,level(0)).g),.01f);
    before+=LIGHT_LEFT;
    {
        float4 vis=fixtureVisibility(fixtures,x,n,p[2].x,dead);
        int2 base=int2(floor(x.xz/float2(5,6)-float2(.5f,0)));
        for(int j=0;j<4;j++){
            int2 ix=base+int2(j%2,j/2);
            float2 c=float2(ix)*float2(5,6)+float2(2.5f,0);
            if(abs(c.x)>yardX || abs(c.y)>yardZ)continue;
            float3 d=float3(c.x,5.26f,c.y)-x;
            float3 dir=normalize(d);
            float power=13.5f*vis[(ix.x&1)+2*(ix.y&1)]*fixtureEdge(d.xz)
                     *saturate(dir.y)*saturate(dot(n,dir))/(.45f+dot(d,d));
            if(lamps && dead>0)power*=bankPower(bankOut(c,p));
            before+=power;
            if(tubes)power*=bankPower(bankOut(c,p));
            if(fighters!=0u)power*=1.f-fighterShade(x,d,p,fighters);
            after+=power;
        }
    }
    return after/before;
}

// The lamp-aware field's inputs: the share of the ceiling-bank and of the
// wall-strip light at x that is out. Banks bring the direct light of the
// four nearest ones and the part of the bounce that isn't the strips'; the
// strips' own share is kept beside the grid (fieldRelight). Each share is what
// the dead lamps bring over what every lamp of the kind brings, in luminance.
// Without banks, only the strips' share, which the light-transfer field takes
// too.
inline half2 lampsOut(float3 x,float3 n,constant float4 *p,texture3d<half> probes,
                      texture3d<half> fixtures,texture3d<half> lost,bool banks=true) {
    float3 luma=float3(.2126f,.7152f,.0722f);
    float3 off=x+.17f*n;
    float dead=banks?deadBankWeight(x,p):0.f;
    constexpr sampler interp(filter::linear,address::clamp_to_edge);
    float3 v=(off+float3(yardX,0,yardZ))/float3(2*yardX,yardH,2*yardZ);
    v.z=.5f*(clamp(v.z,.004f,.996f)+p[2].x);
    float2 share=float2(0,lost.sample(interp,v,level(0)).r);
    if(dead>0){
        float4 grid=float4(probes.sample(interp,v,level(0)));
        float probe=dot(grid.rgb,luma);
        float bounced=(1.f-grid.a)*BOUNCE_SCALE*probe;
        float lost=(1.f-bankShare(off,p))*bounced,all=bounced;
        float4 vis=fixtureVisibility(fixtures,x,n,p[2].x,dead);
        int2 base=int2(floor(x.xz/float2(5,6)-float2(.5f,0)));
        for(int j=0;j<4;j++){
            int2 ix=base+int2(j%2,j/2);
            float2 c=float2(ix)*float2(5,6)+float2(2.5f,0);
            if(abs(c.x)>yardX || abs(c.y)>yardZ)continue;
            float3 d=float3(c.x,5.26f,c.y)-x;
            float3 dir=normalize(d);
            float power=13.5f*dot(fixtureLamp(c),luma)*vis[(ix.x&1)+2*(ix.y&1)]*fixtureEdge(d.xz)
                       *saturate(dir.y)*saturate(dot(n,dir))/(.45f+dot(d,d));
            all+=power;
            lost+=power*(1.f-bankPower(bankOut(c,p)));
        }
        share.x=lost/max(all,1e-4f);
    }
    return half2(saturate(share));
}

// The light-transfer field (NEUVOL05) sets the flag's y. Its codes give
// the colour with every lamp on. After them, a baked layer gives the share
// of that light each lamp group brings, eight bytes for every 4x4 samples of
// a chart: the four direct banks, then the ring and the strips per channel.
// Next to them, for walls and ceilings, lies the light that falls on them.
// The flag's zw hold where the layer's table of sheets starts.
inline bool transferField(constant half4 *weights) {
    return weights[241].y>0.h;
}
// The four texels of the layer around uv, counted from the first of their
// image, and how far uv lies between them. `texels` is what an image has.
struct LayerTaps {
    uint4 at;
    half2 f;
};
inline LayerTaps layerTaps(Chart s,float2 uv,thread uint &texels) {
    uint2 size=(uint2(s.image.xy)+3)/4;
    texels=size.x*size.y;
    float2 xy=clamp((uv-s.uv.xy)*s.uv.zw*.25f-.5f,float2(0),float2(size-1));
    uint2 a=uint2(xy),b=min(a+1,size-1);
    return {uint4(a.x,b.x,a.x,b.x)+size.x*uint4(a.y,a.y,b.y,b.y),half2(fract(xy))};
}
inline half4 layerMix(half4 a,half4 b,half4 c,half4 d,half2 f) {
    return mix(mix(a,b,f.x),mix(c,d,f.x),f.y);
}
// Keep the reference response separate. Training and validation use the
// unmodified source powers, while gameplay also reweights live lamps.
struct LightTransfer {
    half3 left;      // the reference lighting after circuit losses
    half3 exposure;  // relative power of the live sources
};
inline LightTransfer transferAt(device const uchar4 *codes,constant half4 *weights,Chart s,uint sheet,
                          float2 uv,half4 banks,half2 rest,constant float4 *p,half recovered=0.h) {
    uint start=as_type<uint>(codes[as_type<uint>(weights[241].zw)+sheet]);
    if(start==~0u)return {half3(1),half3(1)};
    uint texels;
    LayerTaps t=layerTaps(s,uv,texels);
    if(s.meta.w==2 && p[2].x==0)start+=2*texels;
    uint4 at=start+2*t.at;
    half4 direct=layerMix(half4(codes[at.x]),half4(codes[at.y]),half4(codes[at.z]),half4(codes[at.w]),t.f)*(1.h/255.h);
    at++;
    half4 other=layerMix(half4(codes[at.x]),half4(codes[at.y]),half4(codes[at.z]),half4(codes[at.w]),t.f)*(1.h/255.h);
    half3 left=max(1.h-dot(banks,direct)-rest.x*other.x-rest.y*other.yzw,0.h);
    // The transfer texels are measured independently. Normalise their live
    // shares before changing the power, leaving unassigned emission alone.
    half nearPower=dot(1.h-banks,direct),ring=(1.h-rest.x)*other.x;
    half3 strip=(1.h-rest.y)*other.yzw;
    half3 total=nearPower+ring+strip;
    // Restore only the surrounding banks' live contribution. The direct
    // banks, strips and self-emission have their own visibility.
    half3 change=nearPower*half(BANK_LEVEL-1.f)+ring*(half(RING_LEVEL)*(1.h+recovered)-1.h)+strip*half(STRIP_LEVEL-1.f);
    return {left,1.h+change/max(max(total,left),.001h)};
}
// The light that falls on a wall or ceiling at uv with every lamp on, as a
// white one would send it back. The layer holds it after the shares of all of
// a chart's images, a texel in four bytes: three mantissas and an exponent.
// Floors have none, for no network draws them.
inline float4 lightTexel(uchar4 texel) {
    return float4(texel)*exp2(float(texel.w)-136.f);
}
inline float3 surfaceLight(device const uchar4 *codes,constant half4 *weights,Chart s,uint sheet,
                           float2 uv,constant float4 *p) {
    uint start=as_type<uint>(codes[as_type<uint>(weights[241].zw)+sheet]);
    if(start==~0u || uint(s.image.w)==1 || uint(s.image.w)==22)return 0;
    uint texels;
    LayerTaps t=layerTaps(s,uv,texels);
    uint4 at=start+texels*(s.meta.w==2?(p[2].x==0?5:4):2)+t.at;
    float2 f=float2(t.f);
    return mix(mix(lightTexel(codes[at.x]),lightTexel(codes[at.y]),f.x),
               mix(lightTexel(codes[at.z]),lightTexel(codes[at.w]),f.x),f.y).xyz;
}

// The dead part of each lamp group of the light-transfer field at x: in
// banks the four banks that light x directly, by grid parity; then the
// others, of which those in bankShare's window at x+.17n stand for all; then
// the wall strips' share from lampsOut. These are the groups volumeTransfer
// took out one at a time. Bit tests only. False when every group is lit.
inline bool transferLoss(float3 x,float3 n,half strips,constant float4 *p,
                         thread half4 &banks,thread half2 &rest) {
    banks=0;
    rest=half2(0,strips);
    float3 off=x+.17f*n;
    if(any(as_type<uint4>(p[202])!=0u)){
        int2 base=int2(floor(x.xz/float2(5,6)-float2(.5f,0)));
        for(int j=0;j<4;j++){
            int2 ix=base+int2(j%2,j/2);
            float2 c=float2(ix)*float2(5,6)+float2(2.5f,0);
            if(abs(c.x)<=yardX && abs(c.y)<=yardZ)
                banks[(ix.x&1)+2*(ix.y&1)]=half(1.f-bankPower(bankOut(c,p)));
        }
        float lost=0,total=0;
        for(int z=-1;z<=2;z++)for(int j=-1;j<=2;j++){
            float2 c;
            float taper=bankWindow(off.xz,int2(j,z),c);
            int2 ix=int2(round((c-float2(2.5f,0))/float2(5,6)));
            if(taper<=0 || abs(c.x)>yardX || abs(c.y)>yardZ || (all(ix>=base) && all(ix<=base+1)))continue;
            float3 d=float3(c.x,4.96f,c.y)-off;
            float w=taper/(1+dot(d,d));
            total+=w;
            lost+=w*(1.f-bankPower(bankOut(c,p)));
        }
        rest.x=half(lost/max(total,1e-4f));
    }
    return any(banks!=0.h) || any(rest!=0.h);
}
// The light that falls on the wall at x with the lamps that still work.
inline float3 wallLight(device const uchar4 *codes,constant half4 *weights,Chart chart,uint sheet,float3 x,
                        constant float4 *p,texture3d<half> probes,texture3d<half> fixtures,texture3d<half> lost,
                        thread half3 &exposure) {
    exposure=1;
    if(!transferField(weights))return 0;
    uint face=sheet%6,axis=face<2?0:(face<4?2:1);
    float2 uv=axis==0?x.zy:(axis==2?x.xy:x.xz);
    float3 light=surfaceLight(codes,weights,chart,sheet,uv,p);
    half4 banks=0;
    half2 rest=0;
    float3 n=0;
    n[axis]=(face%2)?1.f:-1.f;
    if(anyOutage(p)){
        transferLoss(x,n,lampsOut(x,n,p,probes,fixtures,lost,false).y,p,banks,rest);
    }
    half recovered=(p[7].z>0 || p[252].z>0)?half(bounce(lost,x+.17f*n,p[2].x).b):0.h;
    LightTransfer power=transferAt(codes,weights,chart,sheet,uv,banks,rest,p,recovered);
    exposure=power.exposure;
    return light*float3(power.left);
}

// Single scattering in the air under the strips. Integrate to the actual
// first hit, in metres. The same visibility cells as the surface lights
// keep beams behind shutters and turn them off with their circuit.
inline half3 airLight(half3 rgb,Ray r,float distance,constant float4 *p,texture3d<half> fixtures) {
    float span=min(distance,18.f);
    float3 sum=0;
    for(int k=0;k<4;k++){
        float3 x=r.o+r.d*(span*(float(k)+.5f)*.25f);
        int2 ix=int2(floor(x.xz/float2(5,6)+float2(0,.5f)));
        float2 c=float2(ix)*float2(5,6)+float2(2.5f,0);
        if(abs(c.x)>yardX || abs(c.y)>yardZ)continue;
        float3 d=float3(c.x,5.26f,c.y)-x;
        d.z-=clamp(d.z,-1.34f,1.34f);
        float width=clamp(.34f+.42f*d.y,.34f,1.64f);
        if(d.y<=0.f || dot(d.xz,d.xz)>=width*width)continue;
        float beam=1.f-smoothstep(.12f*width,width,length(d.xz));
        float forward=saturate(dot(r.d,d)*rsqrt(.09f+dot(d,d)));
        float vis=float(bounce(fixtures,x,p[2].x)[(ix.x&1)+2*(ix.y&1)]);
        if(anyOutage(p))vis*=bankPower(bankOut(c,p));
        float energy=vis*beam*smoothstep(0.f,.35f,d.y);
        sum+=fixtureLamp(c)*energy*((.20f+.85f*forward*forward)/(.8f+.26f*d.y*d.y));
    }
    float transmission=exp2(-.023f*span);
    return half3(mix(.25f*sum,float3(rgb),transmission));
}

inline half4 sampleVolume(Ray rayIn,device const VolumeGrid &grid,device const Chart *sheets,
    device const uchar4 *codes,constant half4 *weights,constant float4 *p,
    texture2d<half> shadow,thread uchar &tag,bool camera,FieldPoint hit,
    texture2d_array<half> panels,texture3d<half> probes,texture3d<half> fixtures,texture3d<half> lost,
    texture2d<float> map,texture2d_array<float> colors,texture2d_array<float> detail,
    device const half4 *mirror,uint pixel,float travel=0) {
    float distance=travel;
    Ray r=rayIn;
    half3 result=0;
    bool lampAware=lampField(weights),transfer=transferField(weights);
    {
        Chart chart=sheets[hit.sheet];
        float3 x=r.o+r.d*hit.t;
        uint face=hit.sheet%6,axis=face<2?0:(face<4?2:1);
        uint id=uint(chart.image.w);
        float2 uv=axis==0?x.zy:(axis==2?x.xy:x.xz);
        float facing=abs(r.d[axis]);
        // Secondary rays see the two complete housings through the field's
        // original central tile. Primary rays shade the actual moving rotors.
        bool turbine=id==42 && axis==0 && x.y<2.f && abs(x.z)<1.59f;
        if(turbine && !camera){
            float2 q=turbinePoint(x.z,x.y);
            uv=float2(q.x,clamp(q.y+1.f,.1f,1.9f));
        }
        float edge=(1.f-facing)*(1.f-facing);
        float grazing=saturate(edge*edge/.65f);
        float contact=1;
        if((id==1 || id==22) && camera)contact=teamShadow(x.xz,p,shadow);
        // The field holds every lamp at full power in an empty room. Feed
        // what a fighter in the way removes through the shadow control,
        // which the decoder learned for contact shadows. The lamp-aware
        // field takes dead lamps as inputs of their own. The original one
        // takes them through the shadow control too, as an estimate.
        float3 n=0;
        n[axis]=(face%2)?1.f:-1.f;
        uint cast=camera?castersAt(x,n,p):0u;
        float share=1;
        half2 lamps=0;
        // Only secondary rays and the transition band also need the field
        // on a near wall. Apply the same light mix to the cube and mirror.
        bool field=!camera || wallBlend(chart,face,hit.t,p)>0.f;
        half3 left=1;
        if(field && transfer){
            half4 banks=0;
            half2 rest=0;
            if(anyOutage(p))transferLoss(x,n,lampsOut(x,n,p,probes,fixtures,lost,false).y,p,banks,rest);
            half recovered=(p[7].z>0 || p[252].z>0)?half(bounce(lost,x+.17f*n,p[2].x).b):0.h;
            LightTransfer power=transferAt(codes,weights,chart,hit.sheet,uv,banks,rest,p,recovered);
            left=power.left*power.exposure;
        }else if(lampAware && anyOutage(p))lamps=lampsOut(x,n,p,probes,fixtures,lost);
        uint shading=field?cast:0u;
        if(shading!=0u || (!lampAware && !transfer && anyOutage(p))){
            share=fieldShare(x,n,id==1 || id==22,p,probes,fixtures,lost,shading,lampAware || transfer);
            contact*=share;
        }
        half4 view=half4(grazing,saturate((hit.t+distance-3.f)/15.f),
                         saturate((1.f-contact)/.68f),p[2].z*saturate(1.f-hit.t*.32f)*facing);
        half3 rgb;
        if(chart.meta.w!=1 || abs(uv.y-1.51f)>.27f ||
           !instrumentLight(rgb,chart,face,uv,hit.t+distance,facing,p,panels)){
            rgb=0;
            if(field){
                float2 eye=axis==0?r.d.zy:(axis==2?r.d.xy:r.d.xz);
                half4 code=camera?codeSeen(codes,codeBook(weights),chart,uv,eye,facing,hit.t,pixel,p):
                                  latentAt(codes,codeBook(weights),chart,uv,p);
                rgb=fieldRadiance(code,view,lamps,weights)*left;
                // The control bottoms out at 0.32. Carry the rest directly.
                if(contact<.32f)rgb*=half(contact/.32f);
            }
        }
        if(as_type<uint>(p[203].y)!=0u){
            // The transfer layer holds light, not the lenses that give it.
            if(!camera || transfer)rgb*=circuitReflection(id,face,x,p);
            if(!lampAware && !transfer && (id==1 || id==22))rgb*=half(1.f-floorBankLoss(x.xz,p));
        }
        // The field stores intact cases. Apply the same liner in reflections
        // and across the transition to the close-range material pass.
        if(field && chart.meta.z!=0)
            rgb*=half(caseFinish(x,int(id)-32,p,clamp(hit.t*.0007f,.0003f,.024f)));
        result=rgb;
        distance=hit.t;
        bool live=pitHead(id,face,p)!=0 || id==1 || id==22 || id==8 || id==23 || chart.meta.z!=0 ||
                  (chart.meta.w==1 && max(abs(x.y-1.51f),abs(fract(uv.x*.922f)-.5f)/.922f)<.44f);
        // A fighter's shadow on a wall moves, like the one on the floor.
        tag=live || turbine || cast!=0u?uchar(0):uchar(id*3+axis);
        if(id==1 && camera){
            // Restore the scanned grain and add the live specular lobes.
            FloorFinish polish=floorFinish(x,hit.t,facing,map,colors,detail);
            result=rgb*half3(polish.detail)+half3(floorGloss(x,polish.normal,-r.d,polish.rough,p,fixtures)*(BANK_LEVEL*contact));
            result=mix(result,mirrorAt(mirror,pixel,worldRaster(p)),half(radianceSheen(polish.tex,facing)));
        }
        // The treads of the gallery's deck are too fine for the field as well.
        float tread=floorPixel(hit.t,facing);
        if(id==22 && camera && tread<FLOOR_SPACING)result=rgb*half3(deckDetail(x,tread,colors));
        if(camera && (field || chart.meta.w==1))result=airLight(result,r,distance,p,fixtures);
    }
    return half4(result,half(distance));
}

// Preserve the exact point for every world ray through the material pass.
// 8x4 tiles keep rays that meet the same things in the same SIMD group.
inline uint fieldTile(uint i){
    uint tile=i/32, lane=i%32;
    uint x=(tile%NEU_WORLD_W8)*8+lane%8, y=(tile/NEU_WORLD_W8)*4+lane/8;
    return y*NEU_WORLD_W+x;
}
// The sheet of a point that the arena's own trace has found. The solids have the
// numbers that find_regions() gives them: the shell, the ramps, the blocks, the
// two gates, what hangs over the floor, and a beam with two pipes seven times.
inline uint sheetOf(float3 x,Hit h) {
    float3 a=abs(h.n);
    uint face=a.x>a.y && a.x>a.z?uint(h.n.x>0):(a.z>a.y?2u+uint(h.n.z>0):4u+uint(h.n.y>0));
    uint solid=1,far=uint(x.z>0)*4;
    if(h.id>=32)solid=uint(h.id)-29;
    else if(h.id==22)return 2*6+5;
    else if(h.id==8)solid=YARD_COUNT+3;
    else if(h.id==23)solid=YARD_COUNT+4;
    else if(h.id==24)solid=YARD_COUNT+5+far;
    else if(h.id==25)solid=YARD_COUNT+6+far+uint(x.x>0);
    else if(h.id==26)solid=YARD_COUNT+8+far;
    else if(h.id==27)solid=YARD_COUNT+13+uint(x.x<-3.f);
    else if(h.id==28)solid=YARD_COUNT+15;
    else if(h.id==Beam)solid=YARD_COUNT+16+3*uint(round((x.z-2.42f)/6.f)+3.f);
    else if(h.id==Pipe){
        float at=x.x-.52f,row=round(at*.2f);
        solid=YARD_COUNT+17+3*uint(row+3.f)+uint(at>=5.f*row);
    }
    return solid*6+face;
}
// The floor's reflection at half the world's width and height. Each thread
// takes a 2x2 block of pixels, mirrors the ray of its first ground-floor
// pixel as floorRay bends it, and shades what that ray meets with the field.
// A block without floor stores a negative distance. Tiles of 8x4 blocks keep
// neighbouring rays in one SIMD group.
kernel void volumeMirror(device half4 *mirror,device const FieldPoint *hits,
    device const VolumeGrid &grid,device const Chart *sheets,device const uchar4 *codes,
    constant half4 *weights,constant float4 *p,
    texture2d<float> map [[texture(0)]],texture3d<half> probes [[texture(1)]],
    texture2d<half> shadow [[texture(2)]],texture3d<half> fixtures [[texture(3)]],
    texture2d_array<float> colors [[texture(5)]],texture2d_array<float> detail [[texture(6)]],
    texture2d_array<half> panels [[texture(8)]],texture3d<half> lost [[texture(9)]],uint i [[thread_position_in_grid]]) {
    uint tile=i/32,lane=i%32;
    uint2 block=uint2((tile%(NEU_WORLD_W2/8))*8+lane%8,(tile/(NEU_WORLD_W2/8))*4+lane/8);
    if(any(block*2>=worldRaster(p)))return;
    uint pixel=~0u;
    for(uint k=0;k<4 && pixel==~0u;k++){
        uint at=(block.y*2+k/2)*NEU_WORLD_W+block.x*2+k%2;
        if(uint(sheets[hits[at].sheet].image.w)==1)pixel=at;
    }
    half4 seen=half4(0,0,0,-1);
    if(pixel!=~0u){
        Ray r=bayRay(pixel,p,rasterOffset(pixel,p));
        FieldPoint hit=hits[pixel];
        float3 x=r.o+r.d*hit.t;
        Ray m=ray(x+float3(0,.002f,0),floorBend(x,r.d,hit.t,map));
        // The boxes in it are plain blocks: it is too blurred to show their shape.
        Hit h=yardArchitecture(m,p);
        FieldPoint seenAt={h.t,sheetOf(m.o+h.t*m.d,h)};
        uchar tag;
        half4 hdr=sampleVolume(m,grid,sheets,codes,weights,p,shadow,tag,false,seenAt,
                               panels,probes,fixtures,lost,map,colors,detail,mirror,0,hit.t);
        seen=half4(min(hdr.rgb,half3(4.h)),1);
    }
    mirror[block.y*NEU_WORLD_W2+block.x]=seen;
}

// What the camera sees. Every pixel of Neural Shading takes the same way.
kernel void volumeRender(device FieldPoint *hits,constant float4 *p,uint i [[thread_position_in_grid]]) {
    i=fieldTile(i);
    if(outsideRaster(i,p))return;
    Ray r=bayRay(i,p,rasterOffset(i,p));
    Hit h;
    int past=-1;
    // A ray that passes over the edge of a box goes on behind it.
    #pragma clang loop unroll(disable)
    for(int walk=0;;walk++){
        h=yardArchitecture(r,p,past);
        if(walk==1 || !boxKit(h) || boxRefine(r,h))break;
        past=h.id-32;
    }
    hits[i]={h.t,sheetOf(r.o+h.t*r.d,h)};
}

kernel void volumeShade(device half4 *dst,device half *depth,device uchar *surface,
    device const FieldPoint *hits,device const VolumeGrid &grid,device const Chart *sheets,
    device const uchar4 *codes,constant half4 *weights,device const half4 *mirror,constant float4 *p,
    texture2d<float> map [[texture(0)]],texture3d<half> probes [[texture(1)]],
    texture2d<half> shadow [[texture(2)]],texture3d<half> fixtures [[texture(3)]],
    texture2d_array<float> colors [[texture(5)]],texture2d_array<float> detail [[texture(6)]],
    texturecube<half,access::write> cube [[texture(7)]],texture2d_array<half> panels [[texture(8)]],texture3d<half> lost [[texture(9)]],
    uint i [[thread_position_in_grid]]) {
    uchar tag=0;
    if(i<NEU_WORLD_W*NEU_WORLD_H){
        // Adjacent floor reflections also traverse the grid together.
        i=fieldTile(i);
        if(outsideRaster(i,p))return;
        half4 hdr=sampleVolume(bayRay(i,p,rasterOffset(i,p)),grid,sheets,codes,weights,p,shadow,tag,true,
                               hits[i],panels,probes,fixtures,lost,map,colors,detail,mirror,i);
        surface[i]=tag;
        dst[i]=hdr;
        depth[i]=hdr.w;
    } else {
        uint j=i-NEU_WORLD_W*NEU_WORLD_H, w=cube.get_width(),face=j/(w*w);
        uint2 xy=uint2(j%w,j/w%w);
        float2 q=(float2(xy)+.5f)*(2.f/float(w))-1.f;
        float3 d=face==0?float3(1,-q.y,-q.x):face==1?float3(-1,-q.y,q.x):
                 face==2?float3(q.x,1,q.y):face==3?float3(q.x,-1,-q.y):
                 face==4?float3(q.x,-q.y,1):float3(-q.x,-q.y,-1);
        Ray r=ray(float3(p[0].x,1.5f+cameraFloor(p),p[0].y),normalize(d));
        cube.write(sampleVolume(r,grid,sheets,codes,weights,p,shadow,tag,false,
                                fieldPoint(r,grid,sheets,p),panels,probes,fixtures,lost,map,colors,detail,mirror,0),xy,face);
    }
}

// At close range a single stored wall sample spans many pixels. Evaluate
// the original neural material response at the exact primary hit instead.
// Reuse visibility, depth, motion tags, reflections and the animated LCDs.
// The inside of a monitor that has lost its glass is lit here at any range.
kernel void volumeWalls(device half4 *dst,device const FieldPoint *hits,
    device const Chart *sheets,device const uchar4 *codes,constant half4 *field,constant half4 *weights,
    device half *depth,device const LensMap &lenses,constant float4 *p,
    texture2d<float> map [[texture(0)]],texture3d<half> probes [[texture(1)]],
    texture3d<half> fixtures [[texture(3)]],texture2d<float> finish [[texture(4)]],
    texture2d_array<float> colors [[texture(5)]],texture2d_array<float> detail [[texture(6)]],
    texture3d<half> lost [[texture(9)]],uint i [[thread_position_in_grid]]) {
    i=fieldTile(i);
    if(outsideRaster(i,p))return;
    FieldPoint hit=hits[i];
    uint face=hit.sheet%6;
    Chart chart=sheets[hit.sheet];
    float blend=wallBlend(chart,face,hit.t,p);
    if(blend>=1.f && (chart.meta.w!=1 || p[23].z==0))return;
    int id=int(chart.image.w);
    Ray r=bayRay(i,p,rasterOffset(i,p));
    float3 x=r.o+hit.t*r.d;
    if(chart.meta.w==1 && abs(x.y-1.51f)<=.27f){
        float2 q;
        int column;
        if(instrumentAperture(chart,face,face<2?x.zy:x.xy,q,column)){
            if(!instrumentOpen(chart,face,q,column,p))return;
            blend=0;
        }
    }
    if(blend>=1.f)return;
    float3 n=0;
    n[face<2?0:(face<4?2:1)]=(face%2)?1.f:-1.f;
    if(id==Pipe)n=float3(normalize(x.xy-pipeProfile(x.x).xy),0);
    Hit h={hit.t,n,id};
    float4 tex;
    BayLight l=yardLight<false>(r,h,p,map,probes,finish,colors,detail,0,tex,false,0.f,false);
    uint next=pitHead(uint(id),face,p);
    if(next!=0){
        excavate(l,h,x,r.d,face,next,p);
        depth[i]=half(h.t);
    }
    float3 diffuse,spec;
    float open=frontIncident(x,n,-r.d,l,p,fixtures,diffuse,spec);
    float3 luma=float3(.2126f,.7152f,.0722f);
    MapFeatures f={};
    frontPrimary(f,l,h,diffuse,spec,l.surface.emission+l.accents*l.surface.ao,1.f);
    // The network takes the bounce as baked under the ceiling's tubes. Dead
    // ones take their share out of the result, weighted against the direct
    // light that is left, as fieldShare does for the field, and against what
    // the surface gives off by itself.
    float left=1;
    if(anyOutage(p) && deadBankNear(x+.17f*n,p)){
        // The accents hold what metal sends on of the bounce, and any flash.
        float3 metal=l.surface.metallic*frontF0(l.surface),sent=metal*BOUNCE_SCALE*l.indirect;
        float albedo=dot(frontDiffuse(l.surface)+metal,luma);
        // Above 0: no light at all comes into the deepest gaps of a box, and
        // nothing by nothing is no number (relight_stays_finite looks).
        float rest=1e-5f+albedo*(LIGHT_LEFT+dot(diffuse,luma))+dot(l.surface.emission+max(l.accents-sent,0.f),luma);
        float bounced=albedo*BOUNCE_SCALE*dot(l.indirect,luma);
        float keep=mix(bankShare(x+.17f*n,p),1.f,l.spec);
        left=(rest+keep*bounced)/(rest+bounced);
    }
    // The light that falls on the wall has lost it already.
    half3 exposure;
    float3 light=wallLight(codes,field,chart,hit.sheet,x,p,probes,fixtures,lost,exposure);
    f.x[5]=rootFeature(wallColor(l,light,diffuse,open)/left,0.f);
    float3 shine=lensShine(x,n,l.normal,-r.d,l.surface.rough,frontF0(l.surface),lenses,p);
    f.x[6]=rootFeature(shine,0.f);
    half3 root=fieldTarget(f,weights);
    half3 rgb=root*root*half(left);
    // Keep the input in the training range. Scale the reflected part once
    // the network has resolved the material, leaving self-lit pixels alone.
    half3 selfLit=min(rgb,half3(l.surface.emission));
    rgb=selfLit+(rgb-selfLit)*exposure;
    // A small hot reflection can exceed the decoder's range.
    float polish=1.f-smoothstep(.32f,.86f,l.surface.rough);
    float3 highlight=min(BANK_LEVEL*spec+STRIP_LEVEL*shine,4.f)*l.surface.ao;
    rgb+=half3((.16f+.66f*polish)*max(highlight-float3(rgb),0.f));
    if(chart.meta.z!=0)
        rgb*=half(caseFinish(x,id-32,p,clamp(h.t*.0007f,.0003f,.024f)));
    rgb=airLight(rgb,r,h.t,p,fixtures);
    if(blend>0.f)rgb=mix(rgb,dst[i].xyz,half(blend));
    dst[i]=half4(rgb,half(h.t));
}
