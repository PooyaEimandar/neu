// The light grid of Neural Radiance, decoded once at load. Horizontal slices
// in X, Z, Y order. Each half of the field contains both interlock states.
inline uint3 fieldPosition(uint i,uint3 size) {
    uint cells=size.x*size.y*size.z;
    return uint3(i%size.x,(i%cells)/(size.x*size.z),i/size.x%size.z+(i/cells)*size.z);
}

kernel void fieldResolve(device const ushort4 *values,
                         texture3d<half,access::write> bounceGrid [[texture(0)]],
                         texture3d<half,access::write> fixtureGrid [[texture(1)]],
                         uint i [[thread_position_in_grid]]) {
    uint3 size=uint3(bounceGrid.get_width(),bounceGrid.get_height(),bounceGrid.get_depth()/2);
    uint n=size.x*size.y*size.z*2;
    uint3 pos=fieldPosition(i,size);
    for(uint k=0;k<2;k++){
        uint4 c=uint4(values[i+k*n]);
        half4 light=half4(c.x+c.y-255,c.x,c.x+c.z-255,c.w)/255.h;
        if(k) fixtureGrid.write(light,pos);
        else bounceGrid.write(light,pos);
    }
}

// Whether x is inside a block, the ramp or the deck, or outside the room.
inline bool fieldSolid(float3 x,constant float4 *p) {
    if(abs(x.x)>yardX || abs(x.z)>yardZ || x.y>yardH || x.y<deckHeight(x.xz))return true;
    uint2 masks=blocksNear(lensTiles,x);
    for(int group=0;group<2;group++){
        for(uint mask=masks[group];mask!=0u;mask&=mask-1u){
            int id=group*32+int(ctz(mask));
            float4 b=yardBoxes[id];
            if(all(x.xz>b.xy) && all(x.xz<b.zw) && x.y<yardTops[id] && !missingCase(id,p))return true;
        }
    }
    return false;
}
// Whether a lamp that is out can light the cell at x, from tests of bits. The
// cell may take the light of a point .6 m away.
inline bool deadLensNear(float3 x,constant float4 *p) {
    constexpr float reach=LENS_REACH+.6f;
    if(as_type<uint>(p[203].x)!=0u && ((abs(x.x+14.13f)<reach && abs(x.z)<12.3f+reach) ||
        (abs(x.x-8.63f)<3.4f+reach && abs(x.z)<2.4f+reach)))return true;
    float2 gap=float2(yardX,yardZ)-abs(x.xz);
    if(min(gap.x,gap.y)<reach && any(as_type<uint4>(p[116+YARD_COUNT])!=0u))return true;
    uint2 masks=blocksNear(lensTiles,x);
    for(int group=0;group<2;group++){
        for(uint mask=masks[group];mask!=0u;mask&=mask-1u){
            if(any(as_type<uint4>(p[116+group*32+int(ctz(mask))])!=0u))return true;
        }
    }
    return false;
}
// The probe teacher saw no cargo. Approximate the blocked part of the diffuse
// hemisphere by the projected area of each visible case, fading to zero at
// 1.5 m. Allow for light reflected by the case itself. The surface teacher
// saw intact cargo except under it, so it needs only the recovered fraction.
inline float2 caseBounce(float3 x,constant float4 *p) {
    float intact=1,live=1;
    for(int i=0;i<CASE_COUNT;i++){
        int id=yardCases[i];
        float4 b=yardBoxes[id];
        float3 lo=float3(b.x,0,b.y),hi=float3(b.z,yardTops[id],b.w);
        float3 d=clamp(x,lo,hi)-x;
        float dd=dot(d,d);
        if(dd<=0.f || dd>=2.25f)continue;
        if(yardHidden(x,d*.98f,p))continue;
        float3 span=hi-lo;
        float area=dot(abs(d)*rsqrt(dd),span.yzx*span.zxy);
        float keep=1.f-.28f*area/(area+3.141593f*dd)*(1.f-smoothstep(.25f,2.25f,dd));
        intact*=keep;
        if(!missingCase(id,p))live*=keep;
    }
    live=max(.6f,live);
    return float2(live,live/max(.6f,intact)-1.f);
}

// Update the light of cases and lamps once when they change,
// and keep the share of the strips' light that is out and the part of all the
// light that is left. p[14] holds the first cell and p[15] the size of the
// box to fill, as integers, and p[2].x the gate state.
kernel void fieldRelight(constant float4 *p [[buffer(0)]],
                         texture3d<half,access::read> stored [[texture(0)]],
                         texture3d<half,access::write> live [[texture(1)]],
                         texture3d<half,access::write> lost [[texture(2)]],
                         uint i [[thread_position_in_grid]]) {
    uint3 first=as_type<uint4>(p[14]).xyz,box=as_type<uint4>(p[15]).xyz;
    if(i>=box.x*box.y*box.z)return;
    uint3 q=first+uint3(i%box.x,i/box.x%box.y,i/(box.x*box.y));
    uint3 size=uint3(stored.get_width(),stored.get_height(),stored.get_depth()/2);
    float3 x=(float3(q)+.5f)/float3(size)*float3(2*yardX,yardH,2*yardZ)-float3(yardX,0,yardZ);
    q.z+=uint(p[2].x)*size.z;
    half4 light=stored.read(q);
    float2 cover=caseBounce(x,p);
    float out=0;
    if(any(light.rgb>0) && deadLensNear(x,p)){
        // Surfaces look their light up .17 m off themselves. Take a cell
        // closer to one, or inside it, as that point, or a lens on the same
        // wall would shine on it edge on.
        // The teacher's cells are the surface's up to .2 m off it, and none of
        // it from .55 m on.
        constexpr float OFF=.17f;
        float3 at=x;
        float4 off=0;
        bool solid=fieldSolid(x,p);
        for(float t=.04f;t<(solid?.5f:.55f);t+=.04f){
            bool found=false;
            for(int k=0;k<6 && !found;k++){
                float3 n=0;
                n[k/2]=(k&1)?1.f:-1.f;
                found=fieldSolid(x+t*n,p)!=solid;
                if(!found)continue;
                if(solid || t<OFF)at=x+(solid?t+OFF:t-OFF)*n;
                off=solid?float4(OFF*n,1):float4(-max(t,OFF)*n,1-smoothstep(.2f,.55f,t));
            }
            if(found)break;
        }
        out=stripShare<true>(at,p,0u,off);
    }
    if(out<=0 && cover.x==1.f){
        live.write(light,q);
        lost.write(half4(0,1,half(cover.y),0),q);
        return;
    }
    float strips=float(light.a),left=1.f-strips*out;
    float3 v=float3(light.rgb);
    v=select(powr((v+.055f)/1.055f,2.4f),v/12.92f,v<=.04045f)*(left*cover.x);
    v=select(1.055f*powr(v,1.f/2.4f)-.055f,12.92f*v,v<=.0031308f);
    live.write(half4(half3(v),half(strips*(1.f-out)/max(left,1e-4f))),q);
    lost.write(half4(half(out),half(left),half(cover.y),0),q);
}

#ifdef FRONTLINE_TEACHER
kernel void fieldVerify(device uchar4 *dst,
                        texture3d<half,access::read> bounceGrid [[texture(0)]],
                        texture3d<half,access::read> fixtureGrid [[texture(1)]],
                        uint i [[thread_position_in_grid]]) {
    uint3 size=uint3(bounceGrid.get_width(),bounceGrid.get_height(),bounceGrid.get_depth()/2);
    uint n=size.x*size.y*size.z*2;
    uint3 pos=fieldPosition(i,size);
    dst[i]=uchar4(round(bounceGrid.read(pos)*255.h));
    dst[i+n]=uchar4(round(fixtureGrid.read(pos)*255.h));
}
#endif
