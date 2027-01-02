// Kiln-04 bind space is in metres, facing +Z. A single palette serves both
// LODs and the mirrored instance. The joints are numbered as in neu/render/mesh.h.
inline void pivotX(thread float3 &v,thread float3 &n,float2 yz,float angle) {
    v.yz=rotate2(v.yz-yz,angle)+yz;
    n.yz=rotate2(n.yz,angle);
}
inline void pivotY(thread float3 &v,thread float3 &n,float2 zx,float angle) {
    v.zx=rotate2(v.zx-zx,angle)+zx;
    n.zx=rotate2(n.zx,angle);
}
// Both hand targets move with the carbine. Bend each elbow toward an
// outward pole on the circle common to the two 320 mm arm links.
inline void carbine(thread float3 &v,thread float3 &n,float pitch,float yaw,float kick) {
    pivotX(v,n,float2(1.493f,.13f),pitch);
    pivotY(v,n,float2(.13f,.092f),yaw);
    v.z-=.031f*kick;
}
inline void armPose(thread float3 &v,thread float3 &n,uint joint,float pitch,float yaw,float kick) {
    bool right=joint>=11;
    float side=right?1.f:-1.f;
    float3 shoulder=float3(.258f*side,1.474f,0);
    float3 wrist=right?float3(.149f,1.385f,.30f):float3(.035f,1.426f,.536f);
    float3 unused=float3(0);
    carbine(wrist,unused,pitch,yaw,kick);
    float3 span=wrist-shoulder;
    float3 axis=normalize(span);
    float3 pole=float3(.62f*side,-1,-.24f);
    float3 bend=normalize(pole-dot(axis,pole)*axis);
    float3 elbow=shoulder+.5f*span+bend*sqrt(max(0.f,.32f*.32f-.25f*dot(span,span)));
    bool lower=(joint==10 || joint==12);
    float3 up=normalize(lower?elbow-wrist:shoulder-elbow);
    float3 across=normalize(cross(up,float3(0,0,1)));
    float3x3 basis=float3x3(across,up,cross(across,up));
    float3 bind=shoulder-float3(0,lower?.32f:0,0);
    v=(lower?elbow:shoulder)+basis*(v-bind);
    n=basis*n;
}
inline void kilnPose(thread float3 &v,thread float3 &n,uint joint,constant float4 *p) {
    float gait=p[10].x, turn=p[10].y, aim=p[10].z, drop=p[10].w-.980f;
    float kick=p[13].x, roll=p[13].y, scan=p[13].z, sway=p[13].w;
    float run=p[9].z, lean=p[9].w;
    if(joint>=3 && joint<=8) {
        uint leg=(joint-3)/3, link=(joint-3)%3;
        float4 step=p[11+leg];
        float lateral=p[14][2+leg];
        if(link==2) {
            // Let the toes trail the rising heel and level the sole before contact.
            float pitch=run*clamp(-step.x*1.65f,-.24f,.61f)*saturate(step.y*4.5f);
            pivotX(v,n,float2(.124f,0),pitch);
            v.x+=lateral;
            v.yz+=step.yx;
        } else {
            if(link==1) pivotX(v,n,float2(.548f,0),step.z-step.w);
            pivotX(v,n,float2(.98f,0),-step.z);
            if(abs(lateral)>.000001f) {
                float2 axis=normalize(float2(p[10].w-.124f-step.y,lateral));
                float2 pivot=float2(leg?.116f:-.116f,.98f);
                float2x2 roll=float2x2(axis,float2(-axis.y,axis.x));
                v.xy=pivot+roll*(v.xy-pivot);
                n.xy=roll*n.xy;
            }
            v.y+=drop;
        }
    } else {
        if(joint==2) {
            v.y-=.026f;
            v.z+=.019f+.019f*aim;
            v.x+=.042f*aim;
            pivotY(v,n,float2(0),(.31f*turn+.17f*scan)*(1-aim));
            pivotX(v,n,float2(1.63f,0),.042f*scan+.047f*aim-.112f*lean*(1-.8f*aim));
        }
        if(joint>=9) {
            float low=1-aim;
            float pitch=(.39f+(.048f+.045f*run)*gait-.10f*lean)*low+p[14].y-.081f*kick;
            float yaw=(-.64f-(.061f+.05f*run)*sway)*low-atan(.092f/max(p[14].x,.8f))*aim;
            if(joint>=13)carbine(v,n,pitch,yaw,kick);
            else armPose(v,n,joint,pitch,yaw,kick);
        }
        if(joint!=0) {
            pivotY(v,n,float2(0),((.12f+.065f*run)*gait+.17f*turn)*(1-aim));
            pivotX(v,n,float2(1.03f,0),.038f+.056f*aim-.11f*kick+.18f*lean*(1-aim));
            v.xy=rotate2(v.xy-float2(0,1.03f),-roll)+float2(0,1.03f);
            n.xy=rotate2(n.xy,-roll);
            v.x+=.024f*sway;
        }
        v.y+=drop;
    }
    float s=p[1].z,c=p[1].w;
    v.y+=botFloor(p);
    v.xz=float2(c*v.x+s*v.z,c*v.z-s*v.x)+p[1].xy;
    n.xz=float2(c*n.x+s*n.z,c*n.z-s*n.x);
}
inline void kilnSkin(VMVertex src,constant float4 *p,thread float3 &v,thread float3 &n) {
    uint joint=uint(src.bind.w);
    v=src.bind.xyz;n=src.normal;
    // Curve the outer shield in head space before animating the rig.
    if(src.finish.x==7)n=normalize(n+float3(v.x*2.7f,(v.y-1.76f)*2.45f,0));
    if(p[10].z<0){
        // The scars live in bind space. Take the deepest displaced
        // surface where craters overlap, keeping repeated hits bounded.
        float best=0.f;
        float3 offset=0,gradient=0;
        for(int j=0;j<4;j++){
            float4 at=j==0?p[13]:p[62+j];
            if(at.w!=float(joint))continue;
            float4 dent=p[66+j];
            float3 delta=v-at.xyz;
            float w=max(0.f,1.f-dot(delta,delta)*dent.w);
            float3 shift=dent.xyz*(w*w*w);
            float depth2=dot(shift,shift);
            if(depth2>best){
                best=depth2;
                offset=shift;
                gradient=delta*(6.f*w*w*dent.w*dot(dent.xyz,n));
            }
        }
        if(best>0.f){
            v-=offset;
            n=normalize(n-gradient);
        }
        // The CPU solver emits the same rigid transforms for all three passes.
        constant float4 *m=p+15+joint*3;
        float4 q=float4(v,1);
        v=float3(dot(m[0],q),dot(m[1],q),dot(m[2],q));
        n=float3(dot(m[0].xyz,n),dot(m[1].xyz,n),dot(m[2].xyz,n));
    }else kilnPose(v,n,joint,p);
}

vertex RigDepth kilnDepth(uint i [[vertex_id]],device const uint2 *mesh [[buffer(0)]],
                          constant float4 *p [[buffer(1)]],constant RigLight &light [[buffer(2)]]) {
    float3 v,n;
    kilnSkin(vmVertex(mesh,i),p,v,n);
    return {rigClip(v,light)};
}

vertex VMOut kilnVertex(uint i [[vertex_id]],device const uint2 *mesh [[buffer(0)]],
                        constant float4 *p [[buffer(1)]],constant uint &mirror [[buffer(2)]],
                        device const uint *codes [[buffer(5)]],device const half4 *light [[buffer(6)]]) {
    VMVertex src=vmVertex(mesh,i);
    uint joint=uint(src.bind.w);
    float3 v,n;
    kilnSkin(src,p,v,n);
    VMOut o;
    o.eye=v; // unmirrored world position, including for cover and lighting
    if(mirror==1) v.y=-v.y;
    float3 d=v-float3(p[0].x,1.5f+cameraFloor(p),p[0].y);
    float f=dot(d.xz,p[0].zw);
    float3 eye=float3(dot(d.xz,float2(p[0].w,-p[0].z)),
                     d.y*p[3].y-f*p[3].x,d.y*p[3].x+f*p[3].y);
    float zoom=1-.24f*smoothstep(0.f,1.f,p[9].y);
    o.position=float4(eye.xy/(float2(.76f,.4275f)*zoom),eye.z-.05f,eye.z);
    if(mirror==2) {
        v.y-=botFloor(p);
        // Keep contact under resting limbs. Only raised parts cast sideways.
        float depth=1-v.y/3.f;
        if(p[10].z<0)v.y=max(0.f,v.y-.35f);
        o.position=float4(shadowCoord(v,p[1].xy),depth,1);
    }
    o.local=src.bind.xyz;
    o.rest=src.normal;
    o.normal=n;
    o.response=gearResponse(src,codes[i],light);
    o.uv=src.uv;
    o.finish=float4(src.grain,src.finish.x,float(joint+32*mirror));
    return o;
}

// Mask the actual mesh against the same wall and shutter bounds as the
// simulation. Both visible and mirrored rays cross the same XZ blockers.
inline bool kilnOccluded(float3 camera,float3 world,constant float4 *p,bool mesh=false) {
    Ray sight=ray(camera,world-camera);
    // Particle rays can leave the rig bounds after ignition.
    if(!mesh)return yardHidden(camera,world-camera,p);
    uint4 blocks=uint4(p[5]);
    for(uint i=0;i<(YARD_COUNT+15)/16;i++){
        for(uint mask=blocks[i];mask;mask&=mask-1){
            uint k=i*16+ctz(mask);
            if(yardBlocks(sight,k,p))return true;
        }
    }
    return gateOrRamp(sight,p);
}

// Reject covered geometry before invoking the material shader.
// Use precisely the same animated vertex and MSAA sample positions in both passes.
fragment void kilnCoverage(VMOut in [[stage_in]],constant float4 *p [[buffer(0)]]) {
    float3 cam=float3(p[0].x,1.5f+cameraFloor(p),p[0].y);
    // A barrel can extend farther than the collision hull. Clip its far end
    // at the obstacle even when the camera is on the other side of the wall.
    bool down=p[10].z<0;
    float3 torso=float3(p[1].x,(down?.22f:p[10].w+.33f)+botFloor(p),p[1].y);
    if(down && in.eye.y<deckHeight(in.eye.xz))discard_fragment();
    bool mirror=in.finish.w>=32;
    float3 view=cam;
    if(mirror) {
        // Split the reflected ray at the floor so low guards mask both legs.
        view=mix(cam,in.eye*float3(1,-1,1),cam.y/(cam.y+in.eye.y));
        if(deckHeight(view.xz)>.001f || kilnOccluded(cam,view,p,true)) discard_fragment();
    }
    // Released parts have independent motion. A wall between the limb
    // and its former owner must not hide it on the camera's side.
    uint joint=uint(in.finish.w)%32;
    bool detached=down && (uint(p[11].w)&(1u<<joint))!=0;
    if(kilnOccluded(view,in.eye,p,true)||(!detached && kilnOccluded(torso,in.eye,p,true)))discard_fragment();
}

// The fighter's surface before any light. The atlas marks the paint of the
// teams, whose colour there is only how much brighter or darker than PAINT the
// place is. Without a team it stays as it is. The offline gear tracer shades
// this same surface.
constant float PAINT=.18f;
struct KilnSurface {
    GearMaterial m;
    float3 view, stripe;
};
inline KilnSurface kilnSurface(VMOut in,constant float4 *p,texture2d_array<float> grains,
                               texture2d<float> colors,texture2d<float> details) {
    float3 cam=float3(p[0].x,1.5f+cameraFloor(p),p[0].y);
    bool mirror=in.finish.w>=32;
    uint joint=uint(in.finish.w)%32;
    // Reflected highlights must use the virtual camera below the deck.
    float3 v=normalize(float3(cam.x,mirror?-cam.y:cam.y,cam.z)-in.eye);
    float team=p[2].y;
    float3 stripe=team>0?float3(.009f,.235f,.433f):float3(.412f,.025f,.008f);
    GearMaterial m=gearMaterial(in.uv,in.eye,in.normal,in.finish.xy,colors,details,grains);
    m.paint*=float(team!=0);
    m.base=mix(m.base,stripe*(m.base.g/PAINT),m.paint);
    if(team==0 && joint==1 && in.rest.z<-.94f && in.local.z<-.218f) {
        float2 q=(in.local.xy-float2(0,1.294f))/.019f;
        if(segmentDigit(q+float2(.7f,0),0)||segmentDigit(q-float2(.7f,0),4))
            m.base=float3(.73f,.71f,.61f);
    }
    return {m,v,stripe};
}
inline float markLight(float3 x,constant float4 *p,constant float4 *room,texture3d<half> probes,
                       texture3d<half> lost); // decals.metal
// How lit painted trim is against its fixed lift: the outage's share of the
// bank light here, times how much of the light the learned look
// (gear_response.neug) lets reach this point, against the mean of all trim.
constant float TRIM_LIGHT=.44f;
inline float kilnTrimShade(GearTerms t,VMOut in,constant float4 *p,constant float4 *room,texture3d<half> probes,
                           texture3d<half> lost) {
    constexpr float3 luma=float3(.2126f,.7152f,.0722f);
    float learned=dot(gearLight(t,in.response),luma)/max(TRIM_LIGHT*dot(gearLight(t),luma),1e-5f);
    return markLight(in.eye,p,room,probes,lost)*clamp(learned,0.f,2.f);
}
// Light the fighter does not receive from the room: the visor, beacons, team
// marks, strike scars, its own muzzle flash and the floor's reflection of it.
// Painted trim and scars take their light from the shaded paint (`shade`).
inline float3 kilnFinish(float3 c,KilnSurface s,VMOut in,constant float4 *p,texturecube<half> cube,
                         texture2d<half> scene,texture2d<float> surfaces,texture2d_array<float> floorColor,
                         texture2d_array<half> markColor,texture2d_array<half> markSurface,uint4 scars,float shade,bool traced=false) {
    float3 cam=float3(p[0].x,1.5f+cameraFloor(p),p[0].y);
    bool down=p[10].z<0;
    float age=-1.f-p[10].z;
    bool mirror=in.finish.w>=32;
    uint joint=uint(in.finish.w)%32;
    float3 v=s.view,an=abs(in.rest),stripe=s.stripe;
    GearMaterial m=s.m;
    constexpr sampler tile(filter::linear,mip_filter::linear,address::repeat);
    float mask=in.finish.z;
    float team=p[2].y;
    if(joint==2) {
        float d=length(in.local-float3(clamp(in.local.x,-.06f,.06f),1.763f,.135f));
        if(mask==7) {
            float sky=smoothstep(1.725f,1.80f,in.local.y);
            float3 ref=reflect(-v,m.normal);
            c+=float3(.012f,.03f,.047f)*sky;
            c+=float3(.12f,.20f,.25f)*float3(cube.sample(tile,ref,level(.68f)).rgb);
        }
        c+=float3(1,.105f,.009f)*.167f*exp(-d*87);
    }
    if(mask==4 || mask==5) c+=m.base*(mask==4?2.6f:4.f);
    if(team!=0){
        c+=m.base*(.042f*shade*m.paint);
        if(mask==4 || mask==5)c=mix(c,stripe*3.26f,.96f);
        if(joint==1 && in.rest.z<-.94f && in.local.z<-.218f){
            float2 digit=(in.local.xy-float2(0,1.294f))/.023f;
            if(segmentDigit(digit,int(abs(team)))) c=float3(2.45f);
        }
    }
    if(down){
        // Heat is local to the strike. The visor and other indicators die
        // out within a fraction of a second, leaving painted team markings.
        if(mask==4 || mask==5)c=mix(c,float3(.018f,.024f,.026f),smoothstep(0.f,8.f,age));
        // Three cold scars follow 15 pose vectors and 16 rigid transforms.
        // Draw the latest strike last. Its heat clock never relights the visor.
        for(int i=3;i>=0;--i){
            float4 strike=i==0?p[13]:p[62+i];
            if(float(joint)!=strike.w)continue;
            float3 d=in.local-strike.xyz;
            float radius=length(d);
            // The strike's tile from the baked library (marks.h), turned
            // and sized by its code: the part's plane axes know nothing of
            // the shot. The disc is .55 of damage_blender.py's HALF: the bare
            // metal around a rifle's hit is the width of two fingers.
            uint code=scars[i];
            float size=.047f*(.88f+.016f*float((code>>17)&15u));
            if(radius<size){
                float flip=(code&256u)!=0?-1.f:1.f;
                // Polar about the strike: the angle from the part's plane, the
                // distance in 3D, so a scar wraps over an edge unstretched.
                float2 plane=gearPlane(d,an);
                float2 st=rotate2(plane*(radius/max(length(plane),1e-5f)),6.283185f*float((code>>9)&255u)/256.f)/size;
                st.y*=flip;
                constexpr sampler tileSampler(filter::linear,mip_filter::linear,address::clamp_to_zero);
                float2 at=float2(.5f+.5f*st.x,.5f-.5f*st.y);
                half4 ta=markColor.sample(tileSampler,at,code&255u);
                half4 tb=markSurface.sample(tileSampler,at,code&255u);
                float cover=float(ta.a),metal=float(tb.w),ao=float(tb.z);
                float2 n=float2(tb.xy)*2-1;
                float nz=sqrt(saturate(1-dot(n,n)));
                // Light the damage as the paint around it is lit, so it
                // darkens with the robot and under an outage. Dark paint
                // shines about as much as a colour of .05 would. Torn metal
                // facing the eye catches the lamps.
                constexpr float3 luma=float3(.2126f,.7152f,.0722f);
                float lit=min(dot(c,luma)/(dot(m.base,luma)+.05f),4.f);
                float relief=ao*(.6f+.4f*nz);
                float glint=metal*ao*cover*.35f*powr(nz,24.f);
                float bare=metal*cover;
                float3 albedo=float3(ta.rgb);
                float soot=saturate(cover-dot(albedo,luma)/.05f)*(1-metal);
                c=c*(1-cover)+(albedo*relief+glint)*lit;
                // A short flash cools into a dull torn edge, then bare steel.
                // Only the gouge's lip holds the heat.
                float hot=1-smoothstep(.12f,.35f,radius/size);
                if(i==0)c+=float3(1.f,.215f,.032f)*hot*(bare*1.63f*exp(-p[12].w*.086f)
                   +6.5f*soot*exp(-p[12].w*.57f));
            }
        }
    }
    if(p[2].w>0) {
        float3 toLight=float3(.092f,1.493f,.87f)-in.local;
        float side=saturate(dot(in.rest,normalize(toLight))+.14f);
        c+=float3(2.9f,.92f,.19f)*(m.base+.04f*(1-m.metal))*side/(.27f+dot(toLight,toLight)*3);
    }
    if(mirror) {
        constexpr sampler floorSampler(filter::linear,address::clamp_to_edge);
        float2 screen=in.position.xy/float2(NEU_FRAME_W,NEU_FRAME_H);
        float3 surface=float3(scene.sample(floorSampler,screen).xyz);
        float3 toFloor=in.eye*float3(1,-1,1)-cam;
        float3 spot=cam-toFloor*(cam.y/toFloor.y);
        float4 stoneTex=paving(surfaces,spot.xz,length(spot-cam));
        float incidence=-normalize(toFloor).y;
        // Match the floor scan and mip footprint of the world ray.
        float footprint=length(spot-cam)*(1.52f/NEU_WORLD_WF)*rsqrt(max(.12f,incidence));
        stoneTex.a=saturate(stoneTex.a-floorAbrasion(spot.xz,footprint,floorColor));
        float amount=traced?radianceSheen(stoneTex,incidence):sheen(stoneTex,incidence);
        c=mix(surface,min(c,traced?4.f:1.48f),amount);
    }
    return c;
}
fragment half4 kilnFragment(VMOut in [[stage_in]],constant float4 *p [[buffer(0)]],
                            texture2d_array<float> grains [[texture(0)]],
                            texture2d<half> scene [[texture(1)]],
                            texture3d<half> probes [[texture(2)]],
                            texture2d<float> surfaces [[texture(3)]],
                            texture2d<float> colors [[texture(4)]],
                            texture2d<float> details [[texture(5)]],
                            texture3d<half> fixtures [[texture(6)]],
                            texturecube<half> cube [[texture(7)]],
                            texture2d_array<float> floorColor [[texture(8)]],
                            constant RigLight &light [[buffer(1)]],depth2d<float> atlas [[texture(9)]],
                            constant float4 *room [[buffer(8)]],texture2d_array<half> markColor [[texture(12)]],
                            texture2d_array<half> markSurface [[texture(13)]],texture3d<half> lost [[texture(14)]],
                            constant uint4 &scars [[buffer(20)]]) {
    KilnSurface s=kilnSurface(in,p,grains,colors,details);
    float lit=rigVisibility(atlas,light,in.eye,normalize(in.normal));
    GearTerms t=gearTerms(s.m,s.view,in.eye,p,probes,fixtures,cube,lit,room);
    float3 c=gearLight(t,in.response);
    c*=.46f+.54f*smoothstep(.02f,.58f,in.eye.y-botFloor(p));
    float shade=kilnTrimShade(t,in,p,room,probes,lost);
    return half4(half3(kilnFinish(c,s,in,p,cube,scene,surfaces,floorColor,markColor,markSurface,scars,shade,tracedGrid(probes))),1.h);
}
