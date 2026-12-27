// Persist only neural world radiance and its surface address. Never copy the
// resolved display image or the output of the long-term gate into an anchor.
kernel void rememberLight(device half4 *light,device uchar *surface,
                          device const half4 *now,device const uchar *tags,
                          uint i [[thread_position_in_grid]]) {
    uchar tag=tags[i];
    // Keep the decoder's 3x3 footprint clear of moving and mixed surfaces.
    if(i<NEU_WORLD_W || i>=NEU_WORLD_W*NEU_WORLD_LAST_Y || i%NEU_WORLD_W==0 || i%NEU_WORLD_W==NEU_WORLD_LAST_X)tag=0;
    if(tag){
        for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++)
            if(tags[int(i)+x+NEU_WORLD_W*y]!=tag)tag=0;
    }
    surface[i]=tag;
    light[i]=tag?now[i]:half4(0);
}

kernel void recallLight(device half4 *out,device const half4 *now,device const half4 *record,
                        device const uchar *tags,device const uchar *surface,
                        constant half *weights,constant float4 *p,uint i [[thread_position_in_grid]]) {
    HistorySample h=historySample<true>(i,now,record,p,tags,surface);
    half4 value=now[i];
    if(h.limit>0.h)value.rgb+=historyTrust(h,weights)*(h.color-value.rgb);
    out[i]=value;
}
