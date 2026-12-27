// The light network of the weapon and the fighters, once per rigid part and
// frame. It reads the pose and the light of the part, in its own bind axes:
// what shades a point of a part turns with the part, so directions there say
// which side of it the lamps, the camera and the brighter wall are on.
constant uint GEAR_PARTS=16;
constant uint PART_INPUTS=36;
constant uint PART_PROBES=7;
constant float3 PART_LUMA=float3(.2126f,.7152f,.0722f);

// Where a part is and how it is turned. `p` is the camera for the weapon and
// the Actor for a fighter; `centre` the mean bind position of the part.
struct PartPose {
    float3 x;
    float3x3 axes;
};
inline PartPose partPose(uint part,bool weapon,float3 centre,constant float4 *p) {
    KitePose k=kitePose(p);
    float3 x=0;
    float3x3 axes;
    for(int a=0;a<3;a++){
        float3 n=0;
        n[a]=1;
        if(weapon){
            x=kiteWorld(kiteRotate(centre,k)+k.offset,p);
            axes[a]=eyeToWorldDir(kiteRotate(n,k),p);
        }else{
            VMVertex src={};
            src.bind=float4(centre,float(part));
            src.normal=n;
            kilnSkin(src,p,x,n);
            axes[a]=n;
        }
    }
    return {x,axes};
}
// The room's bounced light half a metre off the part along each world axis,
// both ways, and at the part itself.
inline float partProbe(float3 x,uint i,constant float4 *p,constant float4 *room,texture3d<half> probes) {
    if(i<6)x[i%3]+=i<3?.5f:-.5f;
    float light=dot(relight(probes,bounce(probes,x,p[2].x),x,room,0u).rgb,PART_LUMA);
    // The network never saw a place as dark as the traced grid has.
    return tracedGrid(probes)?max(light,.037f):light;
}
inline void partInputs(PartPose pose,bool weapon,thread const float *around,constant float4 *p,constant float4 *room,
                       texture3d<half> fixtures,thread float *f) {
    KitePose k=kitePose(p);
    float3 x=pose.x;
    float3x3 axes=pose.axes;
    float3 eye=float3(p[0].x,1.5f+cameraFloor(p),p[0].y);
    // The four ceiling banks around the part, as gearTerms sums them.
    constexpr sampler smooth(filter::linear,address::clamp_to_edge);
    float3 uv=(x+float3(yardX,0,yardZ))/float3(2*yardX,yardH,2*yardZ);
    uv.z=.5f*(clamp(uv.z,.0032f,.9968f)+p[2].x);
    float4 vis=float4(fixtures.sample(smooth,uv,level(0)));
    int2 cell=int2(floor(x.xz/float2(5,6)-float2(.5f,0)));
    float3 lamps=0,above=0,below=0;
    float energy=0;
    for(int j=0;j<4;j++){
        int2 ix=cell+int2(j%2,j/2);
        float2 center=float2(ix)*float2(5,6)+float2(2.5f,0);
        float3 d=float3(center.x,5.26f,center.y)-x;
        float inv=rsqrt(.45f+dot(d,d));
        float e=vis[(ix.x&1)+2*(ix.y&1)]*fixtureEdge(d.xz)*bankPower(bankOut(center,room))*dot(fixtureLamp(center),PART_LUMA)
               *39.f*inv*inv*inv*d.y;
        d=normalize(d);
        lamps+=e*d;
        energy+=e;
        // What reaches each of the part's six sides.
        above+=e*max(d*axes,0.f);
        below+=e*max(-d*axes,0.f);
    }
    // Which way the room's bounced light grows, over a metre.
    float here=around[6];
    float3 grow=float3(around[0],around[1],around[2])-float3(around[3],around[4],around[5]);
    // World to the part's bind axes: the axes are orthonormal.
    float3 up=float3(0,1,0)*axes,view=normalize(eye-x)*axes;
    float3 lamp=lamps/max(energy,1e-4f)*axes,side=grow/max(here,1e-4f)*axes;
    float common[14]={up.x,up.y,up.z,view.x,view.y,view.z,lamp.x,lamp.y,lamp.z,side.x,side.y,side.z,
        log2(energy+.01f)*.25f,log2(here+.01f)*.25f};
    for(int i=0;i<14;i++)f[i]=common[i];
    for(int i=14;i<24;i++)f[i]=0;
    // The same in the body's axes: the rest of the body stands in the way.
    float2 yaw=weapon?p[0].zw:p[1].zw;
    float3 from=lamps/max(energy,1e-4f),to_eye=normalize(eye-x);
    above=log2(above+.01f)*.25f;
    below=log2(below+.01f)*.25f;
    float sides[12]={above.x,above.y,above.z,below.x,below.y,below.z,
        from.x*yaw.y-from.z*yaw.x,from.x*yaw.x+from.z*yaw.y,
        to_eye.x*yaw.y-to_eye.z*yaw.x,to_eye.y,to_eye.x*yaw.x+to_eye.z*yaw.y,
        x.y-(weapon?eye.y:botFloor(p))};
    for(int i=0;i<12;i++)f[24+i]=sides[i];
    if(weapon){
        // A reload ends where it starts, so its time goes in as waves that
        // close, or the light would jump there.
        float moves[]={k.ads,k.cant,sin(M_PI_F*k.time),smoothstep(0.f,1.f,p[9].w)*(1-smoothstep(1.f,6.f,p[9].w)),
                      smoothstep(0.f,.82f,p[7].w),k.angles.x,k.angles.y,k.angles.z,sin(2*M_PI_F*k.time)};
        for(int i=0;i<9;i++)f[14+i]=moves[i];
    }else if(p[10].z<0){
        f[14]=1;
    }else{
        float moves[]={p[10].x,p[10].y,p[10].z,p[9].z,p[13].x,p[11].z,p[11].w,p[12].z,p[12].w};
        for(int i=0;i<9;i++)f[15+i]=moves[i];
    }
}

// The weapon's network, then the fighters' (struct neu_gear_light_net).
constant uint GEAR_HIDDEN=8; // float4s
struct GearNet {
    float4 first[2][PART_INPUTS][GEAR_HIDDEN];
    float4 part[2*GEAR_PARTS][GEAR_HIDDEN];
    float4 mix[2][4*GEAR_HIDDEN][GEAR_HIDDEN];
    float4 mixBias[2][GEAR_HIDDEN];
    float4 last[2][4*GEAR_HIDDEN][3];
    float4 lastBias[2][3];
};

// One dispatch per rig: four groups of four parts, eight threads a part. A
// thread owns four of the part's 32 hidden values, so the network's long sums
// run side by side; one thread per part left the GPU waiting for 0.4 ms.
// args: 0 the weapon or 1 a fighter, then the rig's place in `out`, one every
// NEU_LIGHT_STEP bytes: three coefficients and a constant for each term of
// gearLight, which gearResponse reads.
kernel void gearLights(constant float4 *centres [[buffer(0)]],constant GearNet &net [[buffer(1)]],
                       device half4 *out [[buffer(7)]],constant int2 &args [[buffer(2)]],
                       constant float4 *p [[buffer(8)]],constant float4 *room [[buffer(9)]],
                       texture3d<half> probes [[texture(0)]],texture3d<half> fixtures [[texture(1)]],
                       uint group [[threadgroup_position_in_grid]],uint lid [[thread_index_in_threadgroup]]) {
    threadgroup float light[4][GEAR_HIDDEN];
    threadgroup float4 hidden[4][GEAR_HIDDEN],mixed[4][GEAR_HIDDEN];
    uint rig=uint(args.x),slot=lid/GEAR_HIDDEN,j=lid%GEAR_HIDDEN,part=4*group+slot;
    PartPose pose=partPose(part,rig==0,centres[part].xyz,p);
    light[slot][j]=j<PART_PROBES?partProbe(pose.x,j,p,room,probes):0.f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float around[PART_PROBES],f[PART_INPUTS];
    for(uint i=0;i<PART_PROBES;i++)around[i]=light[slot][i];
    partInputs(pose,rig==0,around,p,room,fixtures,f);
    float4 sum=net.part[rig*GEAR_PARTS+part][j];
    for(uint i=0;i<PART_INPUTS;i++)sum+=f[i]*net.first[rig][i][j];
    hidden[slot][j]=max(sum,0.f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum=net.mixBias[rig][j];
    for(uint i=0;i<4*GEAR_HIDDEN;i++)sum+=hidden[slot][i/4][i%4]*net.mix[rig][i][j];
    mixed[slot][j]=max(sum,0.f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(j>=3)return;
    sum=net.lastBias[rig][j];
    for(uint i=0;i<4*GEAR_HIDDEN;i++)sum+=mixed[slot][i/4][i%4]*net.last[rig][i][j];
    out[uint(args.y)*(NEU_LIGHT_STEP/8)+3*part+j]=half4(sum);
}
