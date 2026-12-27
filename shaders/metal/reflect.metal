// The polished ground floor in Neural Radiance. The field stores its light at
// 60 samples a metre with no highlight of its own (volumeTransfer leaves
// it out), so at close range it is soft, and it never shows the ceiling banks'
// gloss. Both are restored here from the textures and lamps that the
// Frontline floor uses (yardLight, applyYardTile and frontTrace).

// The field's floor spacing, in metres, as practice/volume.c lays it out.
constant float FLOOR_SPACING=1.f/60.f;

// The share of light left by the slab seams, filtered over `width` metres.
// At width zero this is yardLight's profile. Wider filters spread the same
// darkening over a wider, shallower band.
inline float seamShade(float2 xz,float width) {
    float2 joint=2.f*float2(grid(xz.x*.5f),grid(xz.y*.5f));
    float core=.006f+.5f*width,edge=.005f+.25f*width;
    return 1.f-.63f*(.006f/core)*(1.f-smoothstep(core-edge,core+edge,min(joint.x,joint.y)));
}

// A pixel's footprint on the floor, as applyYardTile takes it.
inline float floorPixel(float distance,float incidence) {
    return distance*(1.52f/NEU_WORLD_WF)*rsqrt(max(.12f,incidence));
}
// The slope of the scan's normal map.
inline float2 floorBump(FloorScan scan,float pixel,texture2d_array<float> detail) {
    constexpr sampler tile(filter::linear,mip_filter::linear,address::repeat);
    constant ScanLook &k=scanLooks[scan.layer];
    float2 normal=detail.sample(tile,scan.at,scan.layer,level(scanLod(pixel/k.metres,detail))).rg*2.f-1.f;
    return normal*(k.relief*rsqrt(max(.16f,1.f-dot(normal,normal))));
}

// The floor's reflected direction for a camera ray `dir` that meets it at x,
// bent by the paving as yardLight and floorRay bend it.
inline float3 floorBend(float3 x,float3 dir,float distance,texture2d<float> map) {
    float2 rg=mix(paving(map,x.xz,distance).rg,.5f,.72f);
    float4 low=paving(map,x.xz*.46f,6.f*distance);
    float3 d=float3(dir.x,-dir.y,dir.z);
    d.xz+=.042f*(low.rg-.5f)+.031f*(rg-.5f);
    return normalize(d);
}

// The floor's reflection at full resolution from volumeMirror's half-width
// grid: bilinear over the blocks with floor in them. A floor pixel's own
// block always has floor, so the weights never all vanish.
inline half3 mirrorAt(device const half4 *mirror,uint pixel) {
    float2 u=float2(pixel%NEU_WORLD_W,pixel/NEU_WORLD_W)*.5f-.25f;
    int2 a=int2(floor(u));
    half2 f=half2(u-float2(a));
    half4 sum=0;
    for(int k=0;k<4;k++){
        int2 q=clamp(a+int2(k%2,k/2),int2(0),int2(NEU_WORLD_W2-1,NEU_WORLD_H2-1));
        half4 s=mirror[q.y*NEU_WORLD_W2+q.x];
        half w=(k%2?f.x:1.h-f.x)*(k/2?f.y:1.h-f.y)*half(s.w>0.h);
        sum+=half4(s.rgb*w,w);
    }
    return sum.rgb/max(sum.w,half(.0001h));
}

// What the scan at a floor point adds to the field, where a pixel is finer than
// the field's own spacing: the albedo at the pixel over that at the spacing.
inline float3 scanDetail(FloorScan at,float3 base,float scan,texture2d_array<float> colors) {
    constexpr sampler tile(filter::linear,mip_filter::linear,address::repeat);
    float scanField=scanLod(FLOOR_SPACING/scanLooks[at.layer].metres,colors);
    float4 baseField=colors.sample(tile,at.at,at.layer,level(max(scan,scanField)));
    return scanTint(base,at.layer)/scanTint(baseField.rgb,at.layer);
}
// The same for the deck of the gallery. A block of its own costs less than a
// second kind of floor in floorFinish().
inline float3 deckDetail(float3 x,float pixel,texture2d_array<float> colors) {
    constexpr sampler tile(filter::linear,mip_filter::linear,address::repeat);
    FloorScan at=deckScan(x.xz);
    float scan=scanLod(pixel/scanLooks[TreadPlate].metres,colors);
    return clamp(scanDetail(at,colors.sample(tile,at.at,at.layer,level(scan)).rgb,scan,colors),.2f,3.f);
}

// The floor's paving and worn-floor scan at the pixel's footprint and, at
// close range, at the field's spacing.
struct FloorFinish {
    float3 detail;  // albedo at the pixel over albedo at the field's spacing
    float3 normal;
    float rough;
    float4 tex;     // the paving sample whose alpha sets the sheen
};

inline FloorFinish floorFinish(float3 x,float distance,float incidence,texture2d<float> map,
                               texture2d_array<float> colors,texture2d_array<float> detail) {
    constexpr sampler tile(filter::linear,mip_filter::linear,address::repeat);
    float pixel=floorPixel(distance,incidence);
    FloorScan at=floorScan(x.xz);
    float scan=scanLod(pixel/scanLooks[at.layer].metres,colors);
    float4 tex=paving(map,x.xz,distance);
    float4 base=colors.sample(tile,at.at,at.layer,level(scan));
    float2 slope=(tex.rg-.5f)*.059f;
    FloorFinish f;
    f.detail=1;
    // Within the field's own spacing, every finer layer adds what the
    // field could not hold. Beyond it the field has it all.
    if(pixel<FLOOR_SPACING){
        // The relief has faded to nothing where the field takes over.
        slope+=(1.f-smoothstep(.5f,1.f,pixel/FLOOR_SPACING))*floorBump(at,pixel,detail);
        float2 joint=2.f*float2(grid(x.x*.5f),grid(x.z*.5f));
        slope+=.17f*(1.f-smoothstep(.001f,.008f+pixel,joint))*(.007f/(.007f+pixel));
        f.detail=clamp(scanDetail(at,base.rgb,scan,colors)*(seamShade(x.xz,pixel)/seamShade(x.xz,FLOOR_SPACING)),.2f,3.f);
    }
    float abrasion=floorAbrasion(base.a,at.layer);
    f.rough=clamp(.50f-.16f*smoothstep(.2f,.8f,tex.a)+abrasion,.24f,.81f);
    f.normal=normalize(float3(slope.x,1,slope.y));
    tex.a=saturate(tex.a-abrasion);
    f.tex=tex;
    return f;
}

// The ceiling banks' gloss on the floor, as frontTrace's bankSample adds it:
// GGX over the two tubes of each of the four nearest banks, at their present
// power and fixture visibility. Two Gauss-Legendre points along the 2.68 m
// bank hold the tube integral to within 0.6% at the 90th percentile over
// floor roughness .24 to .81 (frontGloss clamps the lobe to a = .09), and
// the 41 cm across the pair of tubes stays well inside the lobe.
inline float3 floorGloss(float3 x,float3 n,float3 eye,float rough,constant float4 *p,
                         texture3d<half> fixtures) {
    float4 vis=fixtureVisibility(fixtures,x,float3(0,1,0),p[2].x,deadBankWeight(x,p));
    int2 base=int2(floor(x.xz/float2(5,6)-float2(.5f,0)));
    float3 sum=0;
    for(int j=0;j<4;j++){
        int2 ix=base+int2(j%2,j/2);
        float2 c=float2(ix)*float2(5,6)+float2(2.5f,0);
        float power=vis[(ix.x&1)+2*(ix.y&1)]*bankPower(bankOut(c,p));
        if(abs(c.x)>yardX || abs(c.y)>yardZ || power<=0)continue;
        float edge=fixtureEdge(c-x.xz);
        float g=0;
        for(int k=0;k<2;k++){
            float3 d=float3(c.x,5.26f,c.y+(k?.77365f:-.77365f))-x;
            float dd=dot(d,d);
            float3 dir=d*rsqrt(dd);
            float w=min(13.5f*edge*dir.y*saturate(dot(n,dir))/max(.08f,dd),8.f);
            g+=w*frontGloss(n,eye,dir,rough,float3(.04f)).x;
        }
        sum+=fixtureLamp(c)*(power*.5f*g);
    }
    return sum;
}
