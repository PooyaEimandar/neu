// The layers of the arena's two arrays: eight scans, in the order of
// examples/pack_materials.c, then the four tiles of the boxes.
enum YardTile : uint { CastWall, WornFloor, SheetSteel, TreadPlate, PaintedWall, Shutter,
                       Clad, CoatedSteel, CaseSides, CaseTops, TallSides, Machines };
// How the scans are used. A scan gives the change of colour around its mean,
// which `gain` takes to 1, so the paint of the arena keeps its hue. `grain` is
// how much of that change counts and `hue` how much of it in the scan's own
// colours: a red sheet under blue paint has none. `relief` scales the slopes
// and `sheen` the change of roughness around `rough`, the scan's mean.
struct ScanLook {
    float metres,grain,hue,relief,rough,sheen,metal;
    float3 gain;
};
constant ScanLook scanLooks[]={
    {2.2f,1.2f,1.f,1.4f,.774f,1.6f,0,float3(3.876f,4.444f,6.369f)},  // CastWall
    {3.f,.86f,.8f,.36f,.772f,1.9f,0,float3(29.24f,33.22f,37.45f)},   // WornFloor
    {2.f,.8f,1.f,1.2f,.659f,.7f,.74f,float3(11.06f,14.86f,20.45f)},  // SheetSteel
    {1.f,.9f,.33f,1.3f,.589f,1.f,.93f,float3(20.16f,29.41f,79.37f)}, // TreadPlate
    {2.5f,1.5f,.6f,1.3f,.505f,1.6f,0,float3(10.79f,11.56f,13.61f)},  // PaintedWall
    {2.5f,1.f,.7f,1.f,.633f,1.f,0,float3(4.587f,4.318f,4.12f)},      // Shutter
    {2.5f,1.2f,0,1.f,.446f,1.2f,0,float3(6.901f,52.08f,113.6f)},     // Clad
    {2.f,.9f,0,2.5f,.285f,1.2f,0,float3(42.55f,20.24f,13.57f)},      // CoatedSteel
    // The kit's tiles are the material as it is: only their size counts.
    {2.56f,0,0,0,0,0,0,float3(1)},
    {2.56f,0,0,0,0,0,0,float3(1)},
    {3.2f,0,0,0,0,0,0,float3(1)},
    {3.2f,0,0,0,0,0,0,float3(1)},
};
inline float3 scanTint(float3 color,uint layer) {
    constant ScanLook &k=scanLooks[layer];
    float3 ratio=color*k.gain;
    ratio=mix(float3(dot(ratio,float3(.25f,.55f,.20f))),ratio,k.hue);
    return clamp(1.f+k.grain*(ratio-1.f),.16f,2.2f);
}

// The mip of a scan where a pixel covers `footprint` repeats of it. How large
// the arrays are depends on the tier and on the packages, so ask them.
inline float scanLod(float footprint,texture2d_array<float> scans) {
    return log2(max(1.f,footprint*float(scans.get_width())));
}

// The scan of the ground floor at x: which, and where in it. The floor is
// poured in slabs of 2 m, and each shows another part of the scan, so no
// repeat shows. The bays in the west are painted, and the rest is bare. The
// floor is drawn here and in reflect.metal, and fighters and debris fade
// their reflections by it.
struct FloorScan {
    float2 at;
    uint layer;
};
constant float2 SLAB_SHIFT=float2(7.3f,3.7f);
inline float slabSeed(float2 xz) {
    return hash21(floor(xz*.5f));
}
inline FloorScan floorScan(float2 xz,float seed) {
    uint layer=xz.x<-6.f && abs(xz.y)<12.f?PaintedWall:WornFloor;
    return {float2(xz.x,-xz.y)/scanLooks[layer].metres+seed*SLAB_SHIFT,layer};
}
inline FloorScan floorScan(float2 xz) {
    return floorScan(xz,slabSeed(xz));
}
// The same for the deck of the gallery, whose plates are 1.26 m by 1.89 m. On
// the ramps the pattern runs along the incline.
inline float deckSeed(float2 xz) {
    return hash21(floor(xz*float2(.795f,.53f)));
}
inline FloorScan deckScan(float2 xz) {
    float slope=rise/(rampEnd-landingZ),stretch=sqrt(1.f+slope*slope);
    float2 seed=deckSeed(xz)*SLAB_SHIFT;
    float past=max(0.f,abs(xz.y)-landingZ);
    xz.y+=copysign(past*(stretch-1.f),xz.y);
    return {float2(xz.x,-xz.y)/scanLooks[TreadPlate].metres+seed,TreadPlate};
}
// How much rougher than its mean the scan of the floor is at a point. The
// reflections fade by it.
inline float floorAbrasion(float rough,uint layer) {
    return clamp((rough-scanLooks[layer].rough)*scanLooks[layer].sheen,-.19f,.26f);
}
// The roughness of the scan under a reflected fighter or piece of debris.
inline float floorAbrasion(float2 xz,float footprint,texture2d_array<float> colors) {
    constexpr sampler tile(filter::linear,mip_filter::linear,address::repeat);
    FloorScan scan=floorScan(xz);
    float rough=colors.sample(tile,scan.at,scan.layer,level(scanLod(footprint/scanLooks[scan.layer].metres,colors))).a;
    return floorAbrasion(rough,scan.layer);
}

// Where a point of a box lies in a tile of the kit (frontline_boxes.metal): the
// place in the layer and which way the tile's normal turns in the frame of the
// face. A `turned` tile lies across.
struct BoxSpot {
    float2 st,direction;
    bool turned;
};

// The share of paint in the colour of a tile of the kit. The last channel of its
// detail says what it shows: 0 is paint, which takes the colour of the box and
// has a mean of .125, .5 rubber, print and primer as they are, and 1 bare metal.
// Where paint meets something else, a texel is a mix of the two: take the grey of
// the paint out of it, or a pale line runs round every fitting.
inline float3 kitPaint(float3 color,float kind) {
    float other=saturate(2.f*kind);
    return min(color,(1.f-other)*mix(color,float3(.125f),saturate(8.f*other)));
}

// What a pixel covers of a surface, in metres along its two axes: as much
// `across` the view as on a wall seen straight on, and more `along` it the
// flatter the view is. One mip level for both would be blurred near by, or blink
// far away. `eye` is the view in those axes.
struct Footprint {
    float2 across,along;
};
inline Footprint footprintOn(float2 eye,float facing,float pixel) {
    // A quarter more is still sharp, and does not shimmer when the view turns.
    pixel*=1.25f;
    float2 to=eye*rsqrt(max(1.e-8f,dot(eye,eye)));
    return {pixel*float2(-to.y,to.x),pixel/max(.02f,facing)*to};
}

// What a surface is of. yardLight() says how it is built and painted, and
// chooses the scan, in `layer` with `shift` in metres. Two mip-filtered samples
// of that scan give it relief, wear and sheen. They are taken at one place for
// all layers. `kit` marks what frontline_boxes.metal draws, at `box` in its tile.
inline void applyYardTile(thread Surface &s,Hit h,float2 uv,uint layer,float2 shift,Footprint foot,bool kit,BoxSpot box,
                          texture2d_array<float> colors,texture2d_array<float> detail,
                          thread float4 &floorTex) {
    if((s.mat!=0 && s.mat!=4) || s.rough<=.15f || (h.id>=25 && h.id<=27))return;
    // The ramp UV follows projected distance, so stretch its Z coordinate by
    // the incline.
    if(layer==TreadPlate){
        float landing=copysign(landingZ,uv.y);
        uv.y=landing+(uv.y-landing)/h.n.y;
    }
    float metres=scanLooks[layer].metres;
    // GL tangent Y is up. The JPG rows run downwards.
    float2 st=float2(uv.x,-uv.y)/metres+shift;
    float2 direction=1;
    if(kit){
        st=box.st;
        direction=box.direction;
    }
    float2 across=float2(1,-1)/metres*direction,along=across*foot.along;
    across*=foot.across;
    if(kit && box.turned){
        across=across.yx;
        along=along.yx;
    }
    gradient2d pixel(across,along);
    constexpr sampler tile(filter::linear,mip_filter::linear,address::repeat,max_anisotropy(4));
    float4 base=colors.sample(tile,st,layer,pixel);
    float4 data=detail.sample(tile,st,layer,pixel);
    float2 slope=direction*(data.rg*2.f-1.f);
    slope*=rsqrt(max(.16f,1.f-dot(slope,slope)));
    s.ao*=data.b;
    if(kit){
        float3 paint=kitPaint(base.rgb,data.a);
        s.tint=(base.rgb-paint)/float3(.085f,.115f,.16f)+8.f*s.tint*paint;
        s.tilt=box.turned?slope.yx:slope;
        s.rough=base.a;
        s.metallic=saturate(2.f*data.a-1.f);
        return;
    }
    constant ScanLook &k=scanLooks[layer];
    s.tint*=scanTint(base.rgb,layer);
    s.tilt+=slope*k.relief;
    s.rough=clamp(s.rough+(base.a-k.rough)*k.sheen,.2f,.9f);
    s.metallic=data.a*k.metal;
    if(layer==PaintedWall){
        // Where the paint has come off, the scan turns orange.
        float chip=saturate((base.r-1.7f*base.b)*14.f);
        s.tint=mix(s.tint,float3(1.12f,.98f,.84f)*(h.id==1?.45f:1.f),chip);
    }else if(layer==Clad){
        // Most of the light on the high walls and the ceiling comes from all
        // sides. Give the ribs a lit flank and a dark one all the same.
        s.tint*=max(.35f,1.f+.42f*slope.x);
    }else if(layer==CoatedSteel){
        // Scratches are the rough lines in smooth paint. They show the metal.
        float bare=smoothstep(.40f,.62f,base.a);
        s.tint=mix(s.tint,float3(2.4f,1.92f,1.5f)*(s.mat==0?1.f:.35f),bare*.6f);
        s.metallic=.6f*bare;
    }
    if(h.id==1 && s.mat==4){
        // What the scan says of the surface goes on to the secondary ray. The
        // relief of a trowelled slab is too shallow to bend it.
        floorTex.rg=mix(floorTex.rg,.5f,.72f);
        floorTex.a=saturate(floorTex.a-floorAbrasion(base.a,layer));
    }
}

inline float3 frontDiffuse(Surface s){
    return bayBase(s)*(1-s.metallic);
}
inline float3 frontF0(Surface s){
    return mix(float3(.04f),clamp(bayBase(s)/max(.01f,s.ao),.04f,.94f),s.metallic);
}
// GGX with Schlick Fresnel and correlated Smith visibility. The caller
// supplies N.L and the fixture intensity in Lambertian units (pi cancels).
inline float3 frontGloss(float3 n,float3 eye,float3 light,float rough,float3 f0){
    float3 halfway=normalize(eye+light);
    float nv=max(.035f,dot(eye,n)),nl=saturate(dot(light,n));
    float nh=saturate(dot(halfway,n)),vh=saturate(dot(halfway,eye));
    float a=max(.09f,rough*rough),a2=a*a;
    float d=1.f+nh*nh*(a2-1.f);
    float vis=.5f/max(.001f,nl*sqrt(nv*nv*(1-a2)+a2)+nv*sqrt(nl*nl*(1-a2)+a2));
    float edge=1.f-vh;
    float3 fresnel=f0+(1-f0)*((edge*edge)*(edge*edge)*edge);
    return fresnel*(a2*vis/(d*d));
}
