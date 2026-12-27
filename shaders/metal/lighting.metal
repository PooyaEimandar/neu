// Procedural cast concrete, prepared once. The two slopes, pigmentation and
// aggregate mask share a mip chain so small defects integrate into the finish.
inline float hash21(float2 q) {
    float3 a=fract(q.xyx*.1031f);
    a+=dot(a,a.yzx+33.33f);
    return fract((a.x+a.y)*a.z);
}
inline float periodic(float2 uv,float scale) {
    float2 point=uv*scale,f=fract(point);
    float2 a=fract(floor(point)/scale)*scale,b=fract((floor(point)+1)/scale)*scale;
    f=f*f*(3.f-2.f*f);
    return mix(mix(hash21(a),hash21(float2(b.x,a.y)),f.x),
               mix(hash21(float2(a.x,b.y)),hash21(b),f.x),f.y);
}
inline float stone(float2 uv) {
    return .22f*periodic(uv,32)+.28f*periodic(uv,128)+.30f*periodic(uv,512)
          +.20f*periodic(uv,1024);
}
kernel void aggregateMap(texture2d<float,access::write> dst [[texture(0)]],
                         uint i [[thread_position_in_grid]]) {
    uint2 p=uint2(i%2048,i/2048);
    float2 uv=float2(p)/2048.f;
    float z=stone(uv);
    float2 slope=float2(stone(uv+float2(1.f/2048,0)),stone(uv+float2(0,1.f/2048)))-z;
    float broad=.4f*periodic(uv,4)+.32f*periodic(uv,8)+.28f*periodic(uv,16);
    float chip=periodic(uv,256);
    float grit=hash21(float2(p));
    float pits=smoothstep(.76f,.89f,chip+.12f*(grit-.5f));
    float pigment=.5f+.7f*(broad-.5f)+.92f*(z-.5f)+.22f*(grit-.5f)-.28f*pits;
    dst.write(float4(.5f+slope*2.5f,pigment,.62f*broad+.38f*chip),p);
}

// One tile of milled grain, hairline scratches, run-off and patchy oxidation.
// Bake at startup. Each channel is a coverage mask, filtered down with the mip chain.
kernel void finishMap(texture2d<float,access::write> dst [[texture(0)]],
                      uint i [[thread_position_in_grid]]) {
    uint2 px=uint2(i%dst.get_width(),i/dst.get_width());
    float2 uv=(float2(px)+.5f)/float(dst.get_width());
    float brush=.57f*periodic(uv*float2(1,32),32)+.43f*periodic(uv*float2(1,16),16);
    float nick=0;
    // Stagger three periodic grids. Each short score has its own direction
    // and fades to a point before reaching the edge of its cell.
    for(int k=0;k<3;k++){
        float scale=float(8<<k);
        float2 q=uv*scale+float2(.39f,.63f)*k;
        float2 cell=fract(floor(q)/scale)*scale;
        float seed=hash21(cell+k*317);
        float2 d=rotate2(fract(q)-.5f,hash21(cell+56)*3.14159f);
        float w=abs(d.y)+d.x*d.x*.13f;
        nick=max(nick,smoothstep(.65f,.92f,seed)*(1-smoothstep(.001f,.009f+k*.005f,w)));
    }
    float wash=.57f*periodic(uv*float2(16,1),8)+.43f*periodic(uv*float2(8,1),32);
    float patina=.44f*periodic(uv,4)+.26f*periodic(uv,16)+.18f*periodic(uv,64)
                +.12f*periodic(uv,256);
    dst.write(float4(brush,nick,wash,patina),px);
}

inline float3 lampColor(float z) {
    return z<0 ? float3(.73f,.91f,1.08f) : float3(1.14f,.92f,.69f);
}
inline float watts(float3 lamp) {
    return abs(lamp.z)<2 ? (lamp.x*lamp.z<0?1.5f:3.7f) : (lamp.x*lamp.z<0?10.f:5.1f);
}
// Two grids hold the light of the room. Neural Shading bakes its own at load:
// the light of the banks around each cell, one bounce and the strips nearby,
// and in alpha how much of the banks a cell sees. The one of Neural Radiance
// (frontline.neus) is path traced: all light but what the four nearest banks
// bring straight, as radiance over BOUNCE_SCALE, and in alpha how much of it
// the lamps on walls, gantries and canopy bring. The size tells them apart.
constant float BOUNCE_SCALE=2.8f;
// Keep a pool of light at each strip, with enough ceiling bounce to model
// the unlit side of a moving rig. The field, floor and gear share this mix.
constant float BANK_LEVEL=.9f, RING_LEVEL=.82f, STRIP_LEVEL=2.38f;
inline bool tracedGrid(texture3d<half> probes) {
    return probes.get_width()==144u; // NEU_FIELD_X
}
// Deterministic equal-area samples on the sphere. Trace to the first diffuse
// surface, shade that patch with shadowed ceiling lights and store its bounce.
// This volume is static for each shutter state. Dynamic actors never enter it.
inline float4 bounce(texture3d<half> lut,float3 pos,float open) {
    constexpr sampler s(filter::linear,address::clamp_to_edge);
    float3 uv=(pos+float3(yardX,0,yardZ))/float3(2*yardX,yardH,2*yardZ);
    float guard=1.f/float(lut.get_depth());
    uv.z=.5f*(clamp(uv.z,guard,1.f-guard)+open);
    return float4(lut.sample(s,uv,level(0)));
}
// Match the shadow camera to a smooth blend of the adjacent ceiling banks.
inline float2 shadowCoord(float3 v,float2 root) {
    float2 slope=float2(.44f*tanh(root.x*.75f),.35f*tanh(root.y*.81f));
    return (v.xz-root+v.y*slope)/1.85f;
}
