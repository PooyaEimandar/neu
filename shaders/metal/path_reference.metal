// Offline only. Random numbers and cosine samples for the path-traced
// teachers. The engine never evaluates them while playing.
inline uint ptHash(uint a) {
    a ^= a >> 16; a *= 0x7feb352du;
    a ^= a >> 15; a *= 0x846ca68bu;
    return a ^ (a >> 16);
}
inline float ptRand(thread uint &state) {
    state += 0x9e3779b9u;
    return float(ptHash(state) >> 8) * (1.f / 16777216.f);
}
inline float2 ptPair(thread uint &state) {
    float a=ptRand(state);
    return float2(a,ptRand(state));
}
inline float3 ptCosine(float3 n,float2 u) {
    float3 t=normalize(cross(abs(n.y)<.99f?float3(0,1,0):float3(1,0,0),n));
    float2 disk=rotate2(float2(sqrt(u.x),0),6.2831853f*u.y);
    return t*disk.x + cross(n,t)*disk.y + n*sqrt(1.f-u.x);
}
