// One burst = 32 camera-facing quads. Evaluate their trajectories from the
// frozen firing pose, so a camera turn or a skipped frame never drags the smoke.
struct FireOut {
    float4 position [[position]];
    float2 uv;
    float3 style [[flat]]; // type, strength, seed
    float age [[flat]];
    float distance;
    float3 mark [[flat]]; // a surface mark's position, for markLight
    // A mark's baked tile: the tile's X axis across the quad, the look's
    // code (marks.h) and the quad's up axis against the world's.
    float4 tile [[flat]];
    // Four world pixels on the wall just outside a mark (~0u if off screen)
    // and the range each should hold. The fragment reads them: a vertex
    // read of the world would hold every vertex in the encoder until the
    // world is written.
    uint4 ring [[flat]];
    float4 range [[flat]];
};
inline float3 toEyeDir(float3 d,constant float4 *p) {
    float f=dot(d.xz,p[0].zw);
    return float3(d.x*p[0].w-d.z*p[0].z,d.y*p[3].y-f*p[3].x,d.y*p[3].x+f*p[3].y);
}
// Glancing hits carry momentum along the plate. The normal component
// throws fragments clear of it, even for a perpendicular shot.
inline float3 impactVelocity(float3 incoming,float3 normal,float3 radial,float a,float b) {
    float3 skim=incoming-normal*dot(incoming,normal);
    return radial*(.75f+3.7f*b*b)+normal*(.6f+2.55f*a)+skim*(1.4f+3.1f*b);
}

// Make the streak follow the projected velocity. The bright end points
// forward. A spark travelling towards the eye collapses to a small dot.
inline float2 sparkOffset(float2 uv,float3 eye,float3 velocity,float age,float seed) {
    float2 tangent=velocity.xy-eye.xy*(velocity.z/eye.z);
    float speed=length(tangent);
    float2 axis=speed>.0001f ? tangent/speed : float2(1.f,0.f);
    float width=max(.003f+.002f*seed,eye.z*.00082f);
    float trail=min(.115f,speed*(.006f+.006f*seed)*min(1.f,(age+.47f)*.55f));
    return axis*(uv.x*(width+trail)-trail*.54f)+float2(-axis.y,axis.x)*(uv.y*width);
}
vertex FireOut fireVertex(uint vid [[vertex_id]],constant float4 *p [[buffer(1)]],
                          constant float4 *shot [[buffer(3)]]) {
    constexpr float2 quad[]={{-1,-1},{1,-1},{-1,1},{-1,1},{1,-1},{1,1}};
    uint id=vid/6;
    float age=shot[15].x;
    bool bot=shot[15].y>0;
    uint seed=uint(shot[15].z)+1871;
    float a=vmNoise(uint2(seed,id)), b=vmNoise(uint2(seed,id+91)), c=vmNoise(uint2(seed,id+173));
    float t=(age+.47f)/60.f;
    FireOut o={float4(0,0,-1,1),float2(0),float3(0),age,0,float3(0),float4(0),uint4(~0u),float4(0)};
    bool smoke=id<5, spark=id>=16;
    float3 camera=float3(p[0].x,1.5f+cameraFloor(p),p[0].y);
    if(shot[15].y==-2){
        float3 normal=normalize(shot[12].xyz);
        float3 origin=shot[11].xyz+normal*.003f;
        float2 uv=quad[vid%6];
        float zoom=1-.24f*smoothstep(0.f,1.f,p[9].y);
        float2 field=float2(.76f,.4275f)*zoom;
        bool glass=shot[11].w>0;
        bool steel=shot[13].w>0, electric=shot[14].x>0;
        bool breach=shot[12].w>0;
        float3 side=normalize(cross(abs(normal.y)>.94f?float3(0,0,1):float3(0,1,0),normal));
        float3 up=cross(normal,side);
        if(id==0){
            // Plane-aligned divot. Project the corners separately so the mark
            // stays foreshortened and fixed to the surface through camera turns.
            // Lamps and monitors (z) draw their damage in their own material.
            if(shot[14].z>0 || breach || dot(camera-origin,normal)<=0 || yardHidden(camera,origin-camera,p))return o;
            // A bullet stops at the block. What is drawn of a box lies behind.
            int block=int(shot[14].w);
            float inset=block<YARD_COUNT && boxShaped(block)?boxInset(block,origin,normal):0.f;
            origin-=normal*inset;
            // The library's tiles span these radii (damage_blender.py HALF).
            uint code=uint(shot[15].w);
            float radius=steel?.05f:.095f;
            radius*=(1.f+.35f*shot[14].y)*(.88f+.016f*float((code>>17)&15u));
            // The chip field stretches along a glancing strike.
            float3 path=origin-shot[13].xyz;
            float3 skim=path-normal*dot(normal,path);
            float3 offset=uv.x*side+uv.y*up;
            offset+=skim*dot(skim,offset)*(.58f/max(dot(path,path),.01f));
            float3 point=origin+radius*offset;
            float3 eye=toEyeDir(point-camera,p);
            if(eye.z<.05f)return o;
            o.position=float4(eye.xy/field,eye.z-.05f,eye.z);
            o.uv=uv;
            o.style=float3(steel?7.f:4.f,1.f,b);
            // The rail beside a panel is nearer than the mark, but still under it.
            o.distance=length(eye)-inset;
            o.mark=origin;
            // The tile's X axis runs along the shot's travel across the quad,
            // within 25 degrees on a glancing shot; a head-on one turns freely.
            float2 across=float2(dot(skim,side),dot(skim,up));
            float travel=length(across);
            float2 dir=travel>1e-4f?across/travel:float2(1,0);
            float turn=float((code>>9)&255u)/256.f;
            float glance=smoothstep(.3f,.7f,travel/max(length(path),1e-4f));
            dir=rotate2(dir,6.283185f*mix(turn,.14f*(turn-.5f),glance));
            // The surface just outside the mark, where the fragment reads
            // the world's own light on it.
            for(int k=0;k<4;k++){
                float2 at=float2(k<2?(k==0?1:-1):0,k<2?0:(k==2?1:-1))*(.9f*radius);
                float3 ring=toEyeDir(origin+at.x*side+at.y*up-camera,p);
                if(ring.z<.05f)continue;
                float2 ndc=ring.xy/(field*ring.z);
                if(abs(ndc.x)>1 || abs(ndc.y)>1)continue;
                uint2 px=min(uint2((ndc*float2(.5f,-.5f)+.5f)*float2(NEU_FRAME_W,NEU_FRAME_H)*NEU_WORLD_PER_OUTPUT),
                             uint2(NEU_WORLD_LAST_X,NEU_WORLD_LAST_Y));
                o.ring[k]=px.x+px.y*NEU_WORLD_W;
                o.range[k]=length(ring);
            }
            o.tile=float4(dir,float(code),saturate(up.y));
            return o;
        }
        if(id==1){
            // A one-tick streak stops at the first solid. Shorten it near
            // the eye to avoid drawing across the weapon or the near plane.
            if(age>0 || yardHidden(camera,origin-camera,p))return o;
            float3 start=shot[13].xyz;
            if(distance(start,camera)<.20f)start=camera+eyeToWorldDir(float3(.088f,-.098f,.74f),p);
            float3 a0=toEyeDir(mix(start,origin,.48f)-camera,p);
            float3 b0=toEyeDir(origin-camera,p);
            if(min(a0.z,b0.z)<.15f || length(start-origin)<.8f)return o;
            float2 dir=b0.xy/b0.z-a0.xy/a0.z;
            float3 eye=uv.x<0?a0:b0;
            eye.xy+=uv.y*float2(-dir.y,dir.x)/max(length(dir),1e-6f)*(.0014f+.00046f*eye.z);
            o.position=float4(eye.xy/field,eye.z-.05f,eye.z);
            o.uv=uv;
            o.style=float3(3,.89f,b);
            o.distance=length(eye);
            return o;
        }
        bool flash=id==2;
        bool dust=id<(steel||glass?5:11) && !flash;
        bool chip=!dust && id>=3 && (breach || id<(electric?19:glass?32:steel?10:29));
        if(age>(flash?(electric?7.f:2.f):(breach?39.f:23.f)*(b*.46f+.54f)))return o;
        float phi=6.283185f*c;
        float3 radial=side*cos(phi)+up*sin(phi);
        float3 path=origin-shot[13].xyz;
        float3 incoming=path/max(length(path),.0001f);
        float3 v=impactVelocity(incoming,normal,radial,a,b);
        if(chip || dust)v*=(steel || glass) ? .79f : .60f;
        if(breach)v.y+=2.23f;
        float3 center=origin+(electric?.047f:0.f)*normal;
        if(dust)center+=v*(.057f*(1.f-exp(-t*6.f)))+float3(0,.33f*t,0);
        else if(!flash)center+=v*t-float3(0,4.905f*t*t,0);
        if(breach && chip)center+=float3((a-.5f)*.61f,b*.36f,(c-.5f)*.75f);
        // Shards lose energy on their first bounce. Project the floor
        // contact analytically, preserving the trajectory across skipped ticks.
        float floorY=deckHeight(center.xz)+.004f;
        if(chip && center.y<floorY){
            float tHit=(v.y+sqrt(max(0.f,v.y*v.y+19.62f*(origin.y-floorY))))/9.81f;
            float dt=max(0.f,t-tHit);
            center.y=floorY+max(0.f,(.31f*(9.81f*tHit-v.y)-4.905f*dt)*dt);
            center.xz-=v.xz*.42f*dt;
        }
        if(center.y<=deckHeight(center.xz)||yardHidden(camera,center-camera,p))return o;
        float3 eye=toEyeDir(center-camera,p);
        if(eye.z<.08f)return o;
        float2 size=flash?float2(.105f):dust?float2((.043f+.32f*t)*(breach?3.4f:1.f)):
            float2(.004f+.011f*c,.002f+.006f*b)*(breach?1.65f:1.f);
        if(!flash && !dust && !chip) {
            float3 dir=toEyeDir(v-float3(0,9.81f*t,0),p);
            eye.xy+=sparkOffset(uv,eye,dir,age,c);
        } else {
            if(electric && flash)size=float2(.26f,.19f);
            eye.xy+=rotate2(uv*size,phi+t*(16.f*a-8.f));
        }
        o.position=float4(eye.xy/field,eye.z-.05f,eye.z);
        o.distance=length(eye);
        o.style=float3(flash?8.f:dust?12.f:chip?(glass?6.f:5.f):11.f,
            flash?(steel?5.4f:2.4f)*exp(-1.65f*age):dust?(breach?.68f:.32f)*exp(-4.f*t):
            chip?.89f:(steel?4.6f:1.5f)*exp(-.20f*age),b);
        if(electric && !dust && !chip){
            o.style.x=flash?9.f:10.f;
            o.style.y=flash?10.f*exp(-age*1.26f)+3.7f*exp(-abs(age-4.f)*1.75f):
                (2.6f+2.25f*c)*exp(-.18f*age);
        }
        o.uv=uv;
        return o;
    }
    if(shot[15].y<0){
        if(age>(id==0?3.f:6.f+15.f*b))return o;
        float3 origin=shot[11].xyz;
        if(kilnOccluded(camera,origin,p))return o;
        float3 forward=-shot[12].xyz;
        float angle=6.283185f*c;
        float3 center=origin, axis=float3(cos(angle),sin(angle),0);
        float2 radius;
        float strength,kind;
        // Contact data is frozen in world space. Use a second reference
        // axis for nearly horizontal plates, including straight-down hits.
        float3 n=shot[14].yzw;
        float3 normal=dot(n,n)>.5f ? n : forward;
        float3 side=normalize(cross(abs(normal.y)>.94f ? float3(0,0,1) : float3(0,1,0),normal));
        float3 fan=side*cos(angle)+cross(normal,side)*sin(angle);
        float3 v=impactVelocity(-forward,normal,fan,a,b);
        bool flash=id==0, haze=id>0 && id<=3, chip=id>=4 && id<=7;
        if(chip)v*=.58f;
        if(flash) {
            center+=normal*.023f+forward*.016f;
            radius=float2(.163f,.127f);
            strength=7.4f*exp(-age*1.24f);
            kind=8.f;
        } else if(haze) {
            center+=v*(.032f*(1.f-exp(-t*9.f)))+float3(0,.28f*t,0);
            radius=float2(.078f+.29f*t);
            strength=.21f*(1.f-smoothstep(1.f,17.f,age));
            kind=12.f;
        } else {
            center+=v*t-float3(0,4.905f*t*t,0);
            // A single inelastic bounce. Solve from the launch time so a
            // skipped frame cannot change the point where the spark lands.
            float floorY=deckHeight(center.xz)+.004f;
            float energy=1.f;
            axis=v-float3(0,9.81f*t,0);
            if(center.y<floorY) {
                if(origin.y<floorY)return o;
                float speed=sqrt(v.y*v.y+19.62f*(origin.y-floorY));
                float dt=max(0.f,t-(v.y+speed)/9.81f);
                float rise=.31f*speed-4.905f*dt;
                if(rise<=0.f)return o;
                center.y=floorY+rise*dt;
                center.xz-=v.xz*(.42f*dt);
                axis=float3(.58f*v.x,rise-4.905f*dt,.58f*v.z);
                energy=.44f;
            }
            radius=float2(.005f+.007f*c,.003f+.003f*b);
            float fade=1.f-smoothstep(4.f+15.f*b,6.f+15.f*b,age);
            strength=fade*(chip ? .86f : energy*(3.4f+4.6f*a)*exp(-age*.172f));
            kind=chip ? 5.f : 11.f;
        }
        if(kilnOccluded(camera,center,p)||kilnOccluded(origin,center,p))return o;
        float3 eye=toEyeDir(center-camera,p);
        if(eye.z<.08f)return o;
        float3 dir=toEyeDir(axis,p);
        float2 tangent=dir.xy-dir.z*eye.xy/eye.z;
        float span=length(tangent);
        tangent=span>.0001f?tangent/span:float2(1,0);
        float2 uv=quad[vid%6];
        if(kind==11.f)eye.xy+=sparkOffset(uv,eye,dir,age,c);
        else eye.xy+=tangent*(uv.x*radius.x)+float2(-tangent.y,tangent.x)*(uv.y*radius.y);
        float zoom=1-.24f*smoothstep(0.f,1.f,p[9].y);
        o.position=float4(eye.xy/(float2(.76f,.4275f)*zoom),eye.z-.05f,eye.z);
        o.style=float3(kind,strength,b);
        o.uv=uv;
        return o;
    }
    if((spark && age>4+6*b) || (!smoke && !spark && age>2)) return o;
    float3 origin,forward;
    if(bot) {
        origin=float3(.092f,1.493f,.856f);
        forward=float3(0,0,1);
        kilnPose(origin,forward,13,shot);
        float3 torso=float3(shot[1].x,shot[10].w+.33f+botFloor(shot),shot[1].y);
        if(kilnOccluded(torso,origin,shot) || kilnOccluded(camera,origin,p)) return o;
    } else {
        KitePose k=kitePose(shot);
        float3 eye=kiteRotate(float3(0,0,.954f),k)+k.offset;
        origin=float3(shot[0].x,1.5f+cameraFloor(shot),shot[0].y)+eyeToWorldDir(eye,shot);
        forward=eyeToWorldDir(kiteRotate(float3(0,0,1),k),shot);
    }
    float3 right=normalize(cross(float3(0,1,0),forward));
    float3 up=cross(forward,right);
    float angle=6.283185f*(.125f*float(id)+.077f*a+vmNoise(uint2(seed,737)));
    float3 radial=cos(angle)*right+sin(angle)*up;
    float3 center=origin, axis=radial;
    float2 radius;
    float strength=exp(-age*1.46f);
    float kind=0;
    if(smoke) {
        // Successive packets entrain air, slow down, curl and rise.
        float spread=1-exp(-t*8.f);
        center+=forward*((.10f+.40f*b)*spread)+radial*(.022f+.075f*c)*spread;
        center.y+=t*(.22f+.25f*a);
        center.x+=t*(.11f+.09f*sin(12*t+b*6));
        radius=float2(.86f,1.14f)*(.027f+(.13f+.09f*c)*spread);
        strength=(.16f+.06f*b)*(1-smoothstep(1.f,28.f,age))*(1-.48f*p[9].y);
        if(age>=28) return o;
    } else if(spark) {
        kind=3;
        float3 velocity=forward*(1+4*c)+radial*(.85f+3.6f*a);
        center+=velocity*t;
        center.y-=4.905f*t*t;
        axis=velocity-float3(0,9.81f*t,0);
        strength=(1.4f+4*c)*(1-smoothstep(.5f,4+6*b,age));
        radius=float2(.0032f*length(axis),.00095f+.0008f*c);
    } else if(id==5) {
        kind=1;
        center+=.053f*forward;
        radius=float2(.235f);
    } else {
        // A dense white-hot core plus asymmetric jets of cooling gas.
        kind=2;
        float spread=.91f+.23f*age;
        float reach=(.035f+.085f*c)*spread;
        axis=radial*(.6f+.45f*b)+forward*(.74f+1.4f*a);
        center+=axis*(reach*.54f);
        radius=float2(reach*.87f,(.017f+.024f*b)*spread);
        if(id<8) {
            center=origin+forward*(.055f+.113f*(id-6)+age*.037f);
            axis=forward;
            radius=float2(.083f,.051f)*spread;
            strength*=2.25f;
        }
    }
    float3 eye=toEyeDir(center-camera,p);
    if(eye.z<.16f) return o;
    if((bot || age>2) && (kilnOccluded(camera,center,p) || kilnOccluded(origin,center,p))) return o;
    float3 dir=toEyeDir(axis,p);
    float2 tangent=dir.xy-dir.z*eye.xy/eye.z;
    float foreshorten=length(tangent);
    tangent=foreshorten>.0001f?tangent/foreshorten:float2(1,0);
    if(spark) radius.x=max(radius.y,.0032f*foreshorten);
    if(kind==2) radius.x=max(radius.y,radius.x*min(1.f,foreshorten));
    float2 uv=quad[vid%6];
    eye.xy+=(tangent*(uv.x*radius.x)+float2(-tangent.y,tangent.x)*(uv.y*radius.y));
    float zoom=1-.24f*smoothstep(0.f,1.f,p[9].y);
    o.position=float4(eye.xy/(float2(.76f,.4275f)*zoom),eye.z-(bot?.05f:.045f),eye.z);
    o.uv=uv;
    o.style=float3(kind,strength,b);
    return o;
}

// The material map contains independent, tileable noise channels. Sample
// different spatial frequencies with coherent advection across each packet.
fragment half4 fireFragment(FireOut in [[stage_in]],texture2d<float> map [[texture(0)]], device const half4 *scene [[buffer(4)]],
                            constant float4 *p [[buffer(0)]],texture3d<half> probes [[texture(2)]],
                            constant float4 *room [[buffer(8)]],texture2d_array<half> markColor [[texture(12)]],
                            texture2d_array<half> markSurface [[texture(13)]],texture3d<half> lost [[texture(14)]]) {
    float2 q=in.uv;
    float r2=dot(q,q), kind=in.style.x, power=in.style.y;
    float edge=saturate(1-r2);
    if(in.distance>0){
        uint2 px=min(uint2(in.position.xy*NEU_WORLD_PER_OUTPUT),uint2(NEU_WORLD_LAST_X,NEU_WORLD_LAST_Y));
        float depth=float(scene[px.x+px.y*NEU_WORLD_W].w);
        if(in.distance>depth+.016f+.003f*depth)discard_fragment();
        if(kind==8)power*=smoothstep(-.016f-.003f*depth,.019f,depth-in.distance);
        if(kind==12)power*=smoothstep(-.006f,.068f,depth-in.distance);
        // Nothing of a mark hangs in the air past the edge of a box.
        if((kind==4 || kind==7) && depth>in.distance+.14f+.02f*depth)discard_fragment();
    }
    if(kind==4 || kind==7){
        // The event's tile from the baked library (marks.h), turned so
        // its X axis runs along in.tile.xy and mirrored across it.
        uint code=uint(in.tile.z);
        float mirror=(code&256u)!=0?-1.f:1.f;
        float2 dir=in.tile.xy;
        float2 st=float2(dot(q,dir),mirror*(q.y*dir.x-q.x*dir.y));
        constexpr sampler tileSampler(filter::linear,mip_filter::linear,address::clamp_to_zero);
        float2 at=float2(.5f+.5f*st.x,.5f-.5f*st.y);
        half4 a=markColor.sample(tileSampler,at,code&255u);
        half4 b=markSurface.sample(tileSampler,at,code&255u);
        float cover=float(a.a);
        float2 n=float2(b.xy)*2-1;
        n.y*=mirror;
        n=n.x*dir+n.y*float2(-dir.y,dir.x);
        float3 normal=float3(n,sqrt(saturate(1-dot(n,n))));
        // Ceiling light: from above and in front on a wall, overhead on a
        // floor. The relief shades against the flat wall it sits on, and
        // bare metal catches the lamps toward the eye, which faces the wall.
        float upward=in.tile.w;
        float3 l=normalize(float3(0,.75f*upward,.66f+.34f*(1-upward)));
        float ao=float(b.z);
        float shade=ao*(.55f+.45f*saturate(dot(normal,l))/l.z);
        float glint=float(b.w)*ao*cover*1.6f*powr(saturate(dot(normal,normalize(l+float3(0,0,1)))),24.f);
        // The wall's light around the mark over the albedo of the surface
        // the tile was baked on: lamps, outages and the Neural Radiance field
        // alike. Samples that land on another surface do not count. Without
        // a view of the wall, or with a reading that is no light (negative
        // or NaN), fall back to the lit arena, dimmed under an outage.
        float lit=0,seen=0;
        for(int k=0;k<4;k++){
            if(in.ring[k]==~0u)continue;
            half4 world=scene[in.ring[k]];
            if(abs(float(world.w)-in.range[k])>.04f+.02f*in.range[k])continue;
            lit+=dot(float3(world.rgb),float3(.2126f,.7152f,.0722f));
            seen+=1;
        }
        float base=kind==7?.0485f:.309f;
        float wall=seen>0?lit/seen:-1.f;
        float light=wall>=0?wall/base:.55f*markLight(in.mark,p,room,probes,lost);
        float3 color=(float3(a.rgb)*shade+glint)*light;
        return half4(half3(color),half(cover));
    }
    if(kind==5 || kind==6){
        float shard=step(abs(q.x*.38f+q.y),.64f-.33f*q.x)*step(q.x,-q.y+.74f);
        float flash=step(.87f,sin(in.age*.64f+in.style.z*88));
        float3 tint=kind==6?float3(.42f,.78f,.94f):float3(.22f,.19f,.15f);
        float3 col=tint*(.13f+in.style.z*.56f+flash*1.17f);
        return half4(half3(col*power*shard),half(power*shard));
    }
    if(kind==9 || kind==10){
        float core=kind==9?edge*edge/(1.f+19.f*r2):edge*saturate(1.f-abs(q.y)*1.35f);
        return half4(half3(mix(float3(.16f,.52f,1.f),float3(1.f),core)*power*core),0.h);
    }
    if(kind==8.f) {
        // The contact is hotter than the short, uneven flare around it.
        float flare=max(0.f,1.f-abs(q.y+.17f*q.x)*10.f)*(1.f+.55f*q.x);
        float core=edge*edge/(1.f+33.f*r2);
        float light=power*(core+.24f*flare*flare*edge);
        return half4(half3(mix(float3(1.f,.20f,.023f),float3(1.f,.88f,.64f),edge*edge*edge)*light),0.h);
    }
    if(kind==11.f) {
        float across=q.y*(1.8f-.7f*q.x);
        float core=max(0.f,1.f-across*across)*edge*(.7f+.65f*q.x);
        float heat=saturate((.65f+.35f*q.x)*exp(-.095f*in.age));
        float3 hot=mix(float3(1.f,.115f,.009f),float3(1.f,.88f,.53f),heat);
        return half4(half3(hot*power*(core*core+.11f*edge*edge)),0.h);
    }
    if(kind==1) return half4(half3(float3(.93f,.27f,.037f)*power*edge*edge/(1+17*r2)),0.h);
    if(kind==3) {
        float d=abs(q.y)*(1.5f-.4f*q.x);
        float heat=saturate(1-d)*edge*(1+.55f*q.x);
        return half4(half3(power*heat*float3(1,.21f+.4f*heat,.035f+.12f*heat)),0.h);
    }
    constexpr sampler noise(filter::linear,address::repeat);
    float2 uv=q*2.4f+in.style.z*127+float2(-.054f,-.081f)*in.age;
    float2 warp=map.sample(noise,uv/2048.f,level(0)).rg-.5f;
    float n=.53f*warp.x+.27f*map.sample(noise,(uv+warp*.49f)*.0014f,level(0)).g
                       +.14f*map.sample(noise,uv*.0033f,level(0)).r
                       +.06f*map.sample(noise,uv*.008f,level(0)).g-.235f;
    float gas=saturate(edge+n*1.62f-.19f)*edge;
    if(kind==12) {
        float3 shade=float3(.24f,.22f,.19f)+float3(.64f,.32f,.10f)*exp(-in.age*.73f);
        return half4(half3(shade*power*gas),half(power*gas));
    }
    if(kind==0) {
        float alpha=power*gas;
        float3 shade=float3(.34f,.38f,.42f)*(.82f+n)+float3(2.8f,.75f,.13f)*exp(-in.age*1.12f);
        return half4(half3(shade*alpha),half(alpha));
    }
    float heat=gas*(1-.43f*q.x);
    float3 color=mix(float3(2.65f,.30f,.018f),float3(6,3.9f,1.38f),smoothstep(.27f,1.f,heat));
    return half4(half3(power*color*heat),0.h);
}
