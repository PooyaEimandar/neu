// Offline only. Compare the actual recurrent result with a four-ray rotated
// grid reference at the same instant. One sample per 8x8 cell.
struct TemporalPair {
    half4 features[2], spatial, candidate, target, resolved;
};
kernel void temporalCapture(device TemporalPair *pairs,device const half4 *now,
    device const half4 *prev,device const half4 *resolved,device const half4 *s0,
    device const half4 *s1,device const half4 *s2,device const half4 *s3,
    device const uchar *tags,device const uchar *stored,
    constant float4 *p,uint n [[thread_position_in_grid]]) {
    if(n>=NEU_WORLD_W8*NEU_WORLD_H8)return;
    uint seed=n*1664525u+1013904223u+uint(p[30].z)*22695477u;
    uint i=8*(n%NEU_WORLD_W8)+((seed>>15)&7)+NEU_WORLD_W*(8*(n/NEU_WORLD_W8)+((seed>>21)&7));
    HistorySample h=p[30].w>0?historySample<true>(i,now,prev,p,tags,stored)
                              :historySample(i,now,prev,p);
    TemporalPair pair;
    pair.features[0]=h.features[0];
    pair.features[1]=h.features[1];
    pair.spatial=now[i];
    pair.candidate=half4(h.color,h.limit);
    pair.target=half4((s0[i].rgb+s1[i].rgb+s2[i].rgb+s3[i].rgb)*.25h,0.h);
    pair.resolved=resolved[i];
    pairs[n]=pair;
}
