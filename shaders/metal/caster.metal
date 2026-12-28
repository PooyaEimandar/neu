// The fighters' shadows on the floor. Each has a tile of the caster atlas
// with the share of all light every point of floor around it keeps; the
// world only reads it (teamShadow).
//
// A standing fighter's comes from a network that answers per light how much
// of that light a point still sees. neu/render/caster.h makes its first
// layer from the pose.

// The light a fighter stands in: for each of the four ceiling banks around
// it, the way there along the floor and its strength past the walls, then
// the room's bounced light.
struct CasterLight {
    float3 bank[4];
    float ambient;
};
inline CasterLight casterLight(constant float4 *p,constant float4 *room,texture3d<half> probes,texture3d<half> fixtures) {
    float3 x=float3(p[1].x,botFloor(p)+.3f,p[1].y);
    constexpr sampler smooth(filter::linear,address::clamp_to_edge);
    float3 uv=(x+float3(yardX,0,yardZ))/float3(2*yardX,yardH,2*yardZ);
    uv.z=.5f*(clamp(uv.z,.0032f,.9968f)+p[2].x);
    float4 vis=float4(fixtures.sample(smooth,uv,level(0)));
    int2 cell=int2(floor(x.xz/float2(5,6)-float2(.5f,0)));
    CasterLight l;
    for(int j=0;j<4;j++){
        int2 ix=cell+int2(j%2,j/2);
        float2 center=float2(ix)*float2(5,6)+float2(2.5f,0);
        l.bank[j]=float3(center-x.xz,
            vis[(ix.x&1)+2*(ix.y&1)]*bankPower(bankOut(center,room))*dot(fixtureLamp(center),PART_LUMA));
    }
    // Scaled so that the .9 below makes it the light of a white floor.
    l.ambient=partProbe(x,6,p,room,probes)*(tracedGrid(probes)?BOUNCE_SCALE/.9f:1.f);
    return l;
}

struct CasterRow {
    float4 x[4], z[4], one[4], shift[4];
};
struct CasterNet {
    float4 mix[16][4];
    float4 last[4];
    float4 bias;
};
inline half4 casterBend(half4 x) {return max(x,x*.0625h);}

// The share `at` metres from a standing fighter, `height` below the banks.
inline float casterStanding(float2 at,float height,CasterLight l,constant CasterRow *rows,constant CasterNet &net) {
    float kept=1e-6f,all=1e-6f; // no light, no shadow
    for(int j=0;j<5;j++){
        // What this light brings to the floor (gearLamp). The two scales are
        // train_caster.py's.
        float light=.9f*l.ambient;
        if(j<4){
            float2 d=l.bank[j].xy-at;
            float reach=dot(d,d)+height*height;
            light=13.75f*l.bank[j].z*fixtureEdge(d)*height*height/(reach*reach);
        }
        if(light<=0)continue;
        constant CasterRow &row=rows[j];
        half4 near[4];
        for(int k=0;k<4;k++)near[k]=casterBend(half4(row.x[k]*at.x+row.z[k]*at.y+row.one[k]));
        half seen=half(net.bias.x);
        for(int k=0;k<4;k++){
            half4 sum=half4(row.shift[k]);
            for(int i=0;i<16;i++)sum+=near[i/4][i%4]*half4(net.mix[i][k]);
            seen+=dot(casterBend(sum),half4(net.last[k]));
        }
        kept+=light*float(1.h/(1.h+exp(-clamp(seen,-10.h,10.h))));
        all+=light;
    }
    return mix(kept/all,1.f,smoothstep(.8f*CASTER_REACH,CASTER_REACH,length(at)));
}

// A fallen one still casts its mesh, projected into the matching tile of
// `depth`. Clamp the taps inside the tile to avoid neighbor bleed.
inline float casterFallen(float2 at,float2 root,int slot,depth2d<float> depth) {
    constexpr sampler s(filter::linear,address::clamp_to_edge,compare_func::less_equal);
    float2 x=root+at,pos=.5f+float2(.5f,-.5f)*shadowCoord(float3(x.x,0,x.y),root);
    if(any(pos<0) || any(pos>1))return 1;
    // Two staggered rings follow the actual silhouette, including detached
    // parts. Fade at the tile edge instead of cutting off extended limbs.
    float lit=0;
    for(int j=0;j<12;j++){
        float2 offset=rotate2(float2(j%2==0?.011f:.035f,0),float(j)*.523599f);
        lit+=depth.sample_compare(s,(float2(slot%3,slot/3)+clamp(pos+offset,.008f,.992f))*float2(85,128)/256.f,.997f);
    }
    return mix(.22f+.78f*lit/12,1.f,smoothstep(.91f,1.f,2*max(abs(pos.x-.5f),abs(pos.y-.5f))));
}

// One tile. p is the Actor, room the world's arguments. args: the fighter's
// slot, and whether it has fallen.
kernel void casterTile(constant int2 &args [[buffer(0)]],constant CasterRow *rows [[buffer(4)]],
                       constant CasterNet &net [[buffer(5)]],constant float4 *p [[buffer(8)]],
                       constant float4 *room [[buffer(9)]],
                       texture3d<half> probes [[texture(0)]],texture3d<half> fixtures [[texture(1)]],
                       texture2d<half,access::write> out [[texture(2)]],depth2d<float> depth [[texture(3)]],
                       uint2 group [[threadgroup_position_in_grid]],uint lid [[thread_index_in_threadgroup]]) {
    threadgroup CasterLight light;
    if(lid==0 && args.y==0)light=casterLight(p,room,probes,fixtures);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint2 texel=group*uint2(16,8)+uint2(lid%16,lid/16);
    uint side=out.get_height()/2;
    float2 at=((float2(texel)+.5f)/float(side)*2-1)*CASTER_REACH,root=p[1].xy;
    float floor=deckHeight(root),share=1;
    // Walls cut the shadow off here, once per texel, not per pixel of floor.
    if(dot(at,at)<CASTER_REACH*CASTER_REACH &&
       !yardHidden(float3(root.x,floor+.16f,root.y),float3(at.x,deckHeight(root+at)-floor,at.y),room))
        share=args.y==0?casterStanding(at,5.26f-floor,light,rows,net):casterFallen(at,root,args.x,depth);
    out.write(half4(half(share)),texel+uint2(args.x%3,args.x/3)*side);
}
