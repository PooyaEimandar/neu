// Bullet marks on walls, cases and lenses (fire.metal) paint fixed colors
// tuned for the lit arena. Under a lamp outage scale them by the share of
// light the arena keeps at the mark, as the weapon and the armor see it:
// relight's ratio for dead strips and banks over the baked probe. The traced
// grid has lost its dead strips, and `lost` knows what they brought. A mark
// under a dead bank no longer glows on the dark wall. Exactly one without
// an outage.
inline float markLight(float3 x,constant float4 *p,constant float4 *room,texture3d<half> probes,texture3d<half> lost) {
    if(!anyOutage(room))return 1;
    constexpr float3 luma=float3(.2126f,.7152f,.0722f);
    float4 probe=bounce(probes,x,p[2].x);
    float lit=dot(probe.rgb,luma);
    float left=tracedGrid(probes)?float(bounce(lost,x,p[2].x).g):1.f;
    return lit>1.e-4f?saturate(left*dot(relight(probes,probe,x,room,0u).rgb,luma)/lit):left;
}
