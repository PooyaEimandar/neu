#version 300 es
precision highp float;
layout(location=0) in vec4 bindPose;
layout(location=1) in vec4 rest;
layout(location=2) in vec3 finish;
layout(location=3) in float texV;
uniform vec4 p[15];
// Rigid transforms, three previous scar positions, four dents.
uniform vec4 bones[55];
uniform bool weapon;
out vec2 uv;
out vec3 point, normal, toEye, local;
flat out int surface;

// p has the same pose, IK and recoil channels as fighters.metal and
// viewmodel.metal. Use the CPU solver's rigid palette for fallen actors.
mat2 rot(float a) { return mat2(cos(a),sin(a),-sin(a),cos(a)); }
void pivot(inout vec2 q, inout vec2 n, vec2 center, float a) {
    mat2 r = rot(a);
    q = center + r*(q-center);
    n = r*n;
}

void carbine(inout vec3 v, inout vec3 n, vec2 aim) {
    pivot(v.yz,n.yz,vec2(1.493,.13),aim.x);
    pivot(v.zx,n.zx,vec2(.13,.092),aim.y);
    v.z -= .031*p[13].x;
}

void arm(inout vec3 v, inout vec3 n, int joint, vec2 aim) {
    float side = joint >= 11 ? 1.0 : -1.0;
    vec3 shoulder = vec3(.258*side,1.474,0);
    vec3 wrist = joint >= 11 ? vec3(.149,1.385,.30) : vec3(.035,1.426,.536);
    vec3 unused = vec3(0);
    carbine(wrist,unused,aim);
    vec3 span = wrist-shoulder;
    vec3 axis = normalize(span);
    vec3 pole = vec3(.62*side,-1,-.24);
    vec3 bend = normalize(pole-dot(axis,pole)*axis);
    vec3 elbow = shoulder+.5*span+bend*sqrt(max(0.0,.1024-.25*dot(span,span)));
    bool lower = joint==10 || joint==12;
    vec3 up = normalize(lower ? elbow-wrist : shoulder-elbow);
    vec3 across = normalize(cross(up,vec3(0,0,1)));
    mat3 basis = mat3(across,up,cross(across,up));
    v = (lower ? elbow : shoulder)+basis*(v-shoulder+vec3(0,lower ? .32 : 0.0,0));
    n = basis*n;
}

void kiln(inout vec3 v, inout vec3 n, int joint) {
    float aim = p[10].z;
    if (aim < 0.0) {
        // The scars live in bind space. Take the deepest displaced
        // surface where craters overlap, keeping repeated hits bounded.
        float best=0.0;
        vec3 offset=vec3(0),gradient=vec3(0);
        for(int j=0;j<4;j++){
            vec4 at=j==0?p[13]:bones[47+j];
            if(at.w!=float(joint))continue;
            vec4 dent=bones[51+j];
            vec3 delta=v-at.xyz;
            float w=max(0.0,1.0-dot(delta,delta)*dent.w);
            vec3 shift=dent.xyz*(w*w*w);
            float depth2=dot(shift,shift);
            if(depth2>best){
                best=depth2;
                offset=shift;
                gradient=delta*(6.0*w*w*dent.w*dot(dent.xyz,n));
            }
        }
        if(best>0.0){
            v-=offset;
            n=normalize(n-gradient);
        }
        int i = joint*3;
        mat3 m = transpose(mat3(bones[i].xyz,bones[i+1].xyz,bones[i+2].xyz));
        v = m*v+vec3(bones[i].w,bones[i+1].w,bones[i+2].w);
        n = m*n;
        return;
    }
    float drop = p[10].w-.98;
    float gait = p[10].x, run = p[9].z, lean = p[9].w;
    if (joint>=3 && joint<=8) {
        int leg = (joint-3)/3, link = (joint-3)%3;
        vec4 foot = p[11+leg];
        float lateral = p[14][2+leg];
        if (link==2) {
            pivot(v.yz,n.yz,vec2(.124,0),run*clamp(-foot.x*1.65,-.24,.61)*clamp(foot.y*4.5,0.0,1.0));
            v += vec3(lateral,foot.yx);
        } else {
            if (link==1) pivot(v.yz,n.yz,vec2(.548,0),foot.z-foot.w);
            pivot(v.yz,n.yz,vec2(.98,0),-foot.z);
            pivot(v.xy,n.xy,vec2(leg==1 ? .116 : -.116,.98),atan(lateral,p[10].w-.124-foot.y));
            v.y += drop;
        }
    } else {
        float low = 1.0-aim;
        if (joint==2) {
            v += vec3(.042*aim,-.026,.019+.019*aim);
            pivot(v.zx,n.zx,vec2(0),(.31*p[10].y+.17*p[13].z)*low);
            pivot(v.yz,n.yz,vec2(1.63,0),.042*p[13].z+.047*aim-.112*lean*(1.0-.8*aim));
        }
        if (joint>=9) {
            vec2 angles = vec2((.39+(.048+.045*run)*gait-.1*lean)*low+p[14].y-.081*p[13].x,
                (-.64-(.061+.05*run)*p[13].w)*low-atan(.092/max(p[14].x,.8))*aim);
            // tag_gloves splits joints 14 and 15 from the rifle for ragdolls.
            // Until release both grips follow the same transform as joint 13.
            if (joint>=13) carbine(v,n,angles);
            else arm(v,n,joint,angles);
        }
        if (joint!=0) {
            pivot(v.zx,n.zx,vec2(0),((.12+.065*run)*gait+.17*p[10].y)*low);
            pivot(v.yz,n.yz,vec2(1.03,0),.038+.056*aim-.11*p[13].x+.18*lean*low);
            pivot(v.xy,n.xy,vec2(0,1.03),-p[13].y);
            v.x += .024*p[13].w;
        }
        v.y += drop;
    }
    mat2 r = mat2(p[1].w,-p[1].z,p[1].z,p[1].w);
    v.xz = r*v.xz+p[1].xy;
    v.y += p[4].w;
    n.xz = r*n.xz;
}

// A shared weapon transform keeps the bore, both wrists and the shot origin
// together. Sway trails the camera only at the hip. ADS stays on the aim ray.
struct KitePose {
    vec3 angles, offset;
    float time, ads, cant;
};
KitePose kitePose() {
    float t=1.0-p[3].w, age=p[9].w, walk=p[3].z, stride=p[9].z;
    float ads=smoothstep(0.,1.,p[9].y), hip=1.0-ads;
    float cant=smoothstep(.015,.265,t)*(1.0-smoothstep(.715,.995,t));
    float seat=smoothstep(.65,.70,t)*(1.0-smoothstep(.70,.78,t));
    float kick=(.48+.52*smoothstep(0.,1.,age))*(1.0-smoothstep(1.,6.,age));
    float recover=smoothstep(4.,6.,age)*(1.0-smoothstep(6.,10.,age));
    float bob=stride*sin(walk), sway=stride*sin(2.0*walk);
    float breath=p[13].y;
    vec2 lag=p[14].zw;
    float roll=(.029+.014*bob-.029*lag.x)*hip-.685*cant+.018*seat-.014*kick;
    float yaw=(-.142-.018*lag.x+.004*bob)*hip-.186*cant+.0035*kick;
    float pitch=(.056-.016*lag.y+.003*sway)*hip+.09*cant+.014*seat
              +(.032*kick-.005*recover)*(1.0-.7*ads);
    vec3 offset=mix(vec3(.217-.008*bob-.003*lag.x,
                      -.216-.0045*sway+.0024*breath-.003*lag.y,.132+.002*sway),
                      vec3(0.0,-.118,.113),ads);
    offset+=vec3(.06,.138,.091)*cant+vec3(-.004,.009,.003)*seat;
    offset+=vec3(-.002,.003,-.031)*kick+vec3(0.0,-.001,.003)*recover;
    if(p[7].w>0.0){
        float down=smoothstep(0.,.82,p[7].w);
        roll-=down*.75;
        pitch-=down*.41;
        offset+=vec3(.15,-.55,-.06)*down;
    }
    return KitePose(vec3(roll,pitch,yaw),offset,t,ads,cant);
}
vec3 kiteRotate(vec3 v,KitePose k) {
    v.xy=rotate2(v.xy,k.angles.x);
    v.zy=rotate2(v.zy,k.angles.y);
    v.zx=rotate2(v.zx,k.angles.z);
    return v;
}

// Bend the finger tips before the knuckles, using the rest position for the weights.
void supportPose(inout vec3 v,inout vec3 n,int part,float t,float recoil) {
    float grip=smoothstep(.072,.286,t)*(1.0-smoothstep(.735,.954,t));
    float pull=smoothstep(.30,.49,t)*(1.0-smoothstep(.53,.70,t));
    float reach=part==3?smoothstep(.185,.448,v.z):1.;
    if(part!=1) {
        float release=4.0*grip*(1.0-grip);
        if(part>=5) {
            float i=float(part-5), x=v.x;
            float lag=.008*i;
            // Release from the little finger out. Close the index first.
            float openAmount=smoothstep(.019+lag,.128+lag,t)*(1.0-smoothstep(.196-lag,.288-lag,t))
                      +smoothstep(.713+lag,.783+lag,t)*(1.0-smoothstep(.882-lag,.985-lag,t));
            float extend=openAmount*(.92+.045*i)-.026*recoil*(1.0-grip);
            pivot(v.xy,n.xy,vec2(.029,-.046),-.72*extend*smoothstep(.016,.040,x));
            pivot(v.xy,n.xy,vec2(-.024,-.057),-.41*extend*smoothstep(-.035,-.012,x));
            pivot(v.xy,n.xy,vec2(-.063,-.047),-.29*extend*smoothstep(-.076,-.052,x));
            // A narrow fan when the fingers are free. Neither the magazine
            // nor the hand can slide relative to the other during the pull.
            v.z+=(i-1.5)*.0038*openAmount*smoothstep(-.059,.042,x);
        } else if(part==4) {
            float z=v.z;
            float lift=release-.025*recoil*(1.0-grip);
            pivot(v.xy,n.xy,vec2(-.053,.036),.46*lift*smoothstep(.566,.596,z));
            pivot(v.xy,n.xy,vec2(-.081,-.009),.69*lift*smoothstep(.482,.540,z));
            pivot(v.zx,n.zx,vec2(.514,-.071),-.24*release*smoothstep(.490,.535,z));
        }
        // Move outside the receiver before turning the palm under it.
        float angle=1.39*grip*reach;
        pivot(v.zy,n.zy,vec2(.58,-.03),angle);
        v+=reach*(vec3(-.001,-.136,-.123)*grip+vec3(-.074,-.053,.009)*release);
    }
    float weight=pull*reach;
    float angle=-.23*weight*weight;
    pivot(v.xy,n.xy,vec2(0.0,-.166),angle);
    v+=weight*vec3(-.033,-.256,-.052);
}

void kite(inout vec3 v,inout vec3 n,int part,float roundIndex) {
    KitePose k=kitePose();
    float bindZ=v.z;
    float age=p[9].w;
    float recoil=1.0-smoothstep(1.,6.,age);
    // Collapse absent rounds before skinning so they disappear from both
    // the color and shadow passes. The housing and inset remain untouched.
    if(part==1 && roundIndex>magazineRounds(p[3].w,p[9].x)) v=vec3(0.0,-.166,.432);
    if(part==1 || (part>=3 && part<=8)) supportPose(v,n,part,k.time,recoil);
    if(part==2) v.z-=.048*(1.0-smoothstep(0.,3.,age))+.052*exp(-pow(abs((k.time-.79)/.047),2.));
    if(part==10 || part==11) {
        float squeeze=1.0-smoothstep(1.,5.,age);
        if(part==11) {
            float a=-.38*squeeze;
            pivot(v.zy,n.zy,vec2(.323,-.071),a);
        } else {
            // Index clears the trigger as the wrist rolls. The pad follows
            // the trigger's pivot at ignition and releases over four ticks.
            vec3 restPoint=v;
            float curl=k.cant;
            float tip=(1.0-smoothstep(.008,.024,restPoint.x))*smoothstep(.319,.335,restPoint.z);
            float mid=smoothstep(.309,.338,restPoint.z);
            pivot(v.zx,n.zx,vec2(.343,.014),.53*curl*tip);
            pivot(v.zx,n.zx,vec2(.315,.043),(.77*curl-.10*squeeze)*mid);
            pivot(v.zx,n.zx,vec2(.285,.051),(.29*curl-.026*squeeze)*smoothstep(.282,.302,restPoint.z));
            v.y+=.021*curl*smoothstep(.283,.337,restPoint.z);
            v.z-=.006*squeeze*mid;
        }
    } else if(part>=13 && part<=15){
        float i=float(part-13), lag=i*.42;
        float tight=(.036+.008*i)*(1.0-smoothstep(.8+lag,5.+lag,age))
                   +.025*k.cant+.022*smoothstep(.65,.70,k.time)*(1.0-smoothstep(.70,.79,k.time));
        float z=.306-i*.005;
        float x=v.x;
        pivot(v.zx,n.zx,vec2(z-.004,-.014),-tight*(1.0-smoothstep(-.022,-.005,x)));
        pivot(v.zx,n.zx,vec2(z-.006,.027),-tight*(1.0-smoothstep(.012,.037,x)));
    }
    vec3 eye=kiteRotate(v,k)+k.offset;
    if(part==3) {
        float elbow=1.0-smoothstep(.21,.45,bindZ);
        eye.xy-=vec2(.18,.54)*elbow*k.cant;
    }
    v=eye;
    n=kiteRotate(n,k);
}

vec3 worldDir(vec3 d) {
    float f=d.z*p[3].y-d.y*p[3].x;
    return vec3(d.x*p[0].w+f*p[0].z,d.y*p[3].y+d.z*p[3].x,f*p[0].w-d.x*p[0].z);
}

#ifdef LIGHT_PASS
// gear_light.metal runs one network for each rigid part. A point per
// part and transform feedback provide the same 3 x vec4 to the draw.
uniform highp sampler2D net;
uniform highp sampler3D probes, visibility;
uniform highp uvec4 banks;
uniform vec4 centres[16];
out vec4 roomWeight, specWeight, lampWeight;

vec4 coeff(int i) { return texelFetch(net,ivec2(i,0),0); }

vec3 grid(vec3 x) {
    vec3 uv=(x.xzy+vec3(18,21,0))/vec3(36,42,5.4);
    uv.z=.5*(clamp(uv.z,.5/24.0,1.0-.5/24.0)+p[2].x);
    return uv;
}

const vec3 luma=vec3(.2126,.7152,.0722);
float probe(vec3 x) {
    return max(.037,dot(luma,poweredProbe(textureLod(probes,grid(x),0.0),grid(x),x,banks).rgb));
}

void main() {
    int part=gl_VertexID, rig=weapon ? 0 : 1;
    KitePose k=kitePose();
    vec3 eye=vec3(p[0].x,1.5+p[4].z,p[0].y),x=vec3(0);
    mat3 axes=mat3(1);
    for(int i=0;i<3;i++) {
        vec3 n=axes[i];
        x=centres[part].xyz;
        if(weapon) {
            x=kiteRotate(x,k)+k.offset;
            n=kiteRotate(n,k);
            x=eye+worldDir(x);
            n=worldDir(n);
        } else kiln(x,n,part);
        axes[i]=n;
    }
    vec4 vis=textureLod(visibility,grid(x),0.0);
    ivec2 cell=ivec2(floor(x.xz/vec2(5,6)-vec2(.5,0)));
    vec3 lamps=vec3(0),above=vec3(0),below=vec3(0);
    float energy=0.0;
    for(int j=0;j<4;j++) {
        ivec2 ix=cell+ivec2(j%2,j/2);
        vec2 c=vec2(ix)*vec2(5,6)+vec2(2.5,0);
        vec3 d=vec3(c.x,5.26,c.y)-x;
        float inv=inversesqrt(.45+dot(d,d));
        float e=bankEnergy(d.xz,ix,vis,banks)*dot(lampColor(c),luma)*39.0*inv*inv*inv*d.y;
        d=normalize(d);
        lamps+=e*d;
        energy+=e;
        above+=e*max(d*axes,vec3(0));
        below+=e*max(-d*axes,vec3(0));
    }
    float here=probe(x);
    vec3 grow=vec3(0);
    for(int i=0;i<3;i++){
        vec3 n=vec3(0); n[i]=.5;
        grow[i]=probe(x+n)-probe(x-n);
    }
    vec3 from=lamps/max(energy,.0001),toEye=normalize(eye-x);
    vec3 up=vec3(0,1,0)*axes,view=toEye*axes;
    vec3 lamp=from*axes,side=(grow/here)*axes;
    vec2 yaw=weapon ? p[0].zw : p[1].zw;
    above=.25*log2(above+.01);
    below=.25*log2(below+.01);
    vec4 f[9];
    f[0]=vec4(up,view.x);
    f[1]=vec4(view.yz,lamp.xy);
    f[2]=vec4(lamp.z,side);
    f[3]=vec4(.25*log2(vec2(energy,here)+.01),0,0);
    f[4]=f[5]=vec4(0);
    if(weapon) {
        f[3].zw=vec2(k.ads,k.cant);
        f[4]=vec4(sin(3.14159265*k.time),smoothstep(0.0,1.0,p[9].w)*(1.0-smoothstep(1.0,6.0,p[9].w)),
                  smoothstep(0.0,.82,p[7].w),k.angles.x);
        f[5]=vec4(k.angles.yz,sin(6.2831853*k.time),0);
    } else if(p[10].z<0.0) f[3].z=1.0;
    else {
        f[3].w=p[10].x;
        f[4]=vec4(p[10].yz,p[9].z,p[13].x);
        f[5]=vec4(p[11].zw,p[12].zw);
    }
    vec2 right=vec2(yaw.y,-yaw.x);
    f[6]=vec4(above,below.x);
    f[7]=vec4(below.yz,dot(from.xz,right),dot(from.xz,yaw));
    f[8]=vec4(dot(toEye.xz,right),toEye.y,dot(toEye.xz,yaw),x.y-(weapon ? eye.y : p[4].w));

    // Packed struct neu_gear_light_net, in units of four floats.
    vec4 hidden[8],mixed[8];
    for(int j=0;j<8;j++) {
        vec4 sum=coeff(576+8*(rig*16+part)+j);
        for(int i=0;i<36;i++) sum+=f[i/4][i%4]*coeff(288*rig+8*i+j);
        hidden[j]=max(sum,vec4(0));
    }
    for(int j=0;j<8;j++) {
        vec4 sum=coeff(1344+8*rig+j);
        for(int i=0;i<32;i++) sum+=hidden[i/4][i%4]*coeff(832+256*rig+8*i+j);
        mixed[j]=max(sum,vec4(0));
    }
    vec4 result[3];
    for(int j=0;j<3;j++) {
        vec4 sum=coeff(1552+3*rig+j);
        for(int i=0;i<32;i++) sum+=mixed[i/4][i%4]*coeff(1360+96*rig+3*i+j);
        result[j]=sum;
    }
    roomWeight=result[0];
    specWeight=result[1];
    lampWeight=result[2];
    gl_Position=vec4(0,0,0,1);
    gl_PointSize=1.0;
}
#elif defined(DEPTH_PASS)
uniform bool floorCast;
void main() {
    vec3 v=bindPose.xyz,n=rest.xyz;
    if(weapon) {
        kite(v,n,int(bindPose.w),finish.z);
        v=worldDir(v)+vec3(p[0].x,1.5+p[4].z,p[0].y);
    } else kiln(v,n,int(bindPose.w));
    if(floorCast) {
        v.y-=p[4].w;
        // Match the fallen mesh projection in fighters.metal.
        float depth=1.-2.*v.y/3.;
        v.y=max(0.,v.y-.35);
        gl_Position=vec4(shadowCoord(v,p[1].xy)*vec2(1,-1),depth,1.);
    } else {
        vec3 clip=rigClip(v);
        gl_Position=vec4(clip.x,-clip.y,2.*clip.z-1.,1.);
    }
}
#elif defined(FIRE_PASS)
// p is the pose frozen at ignition. camera is the current observer.
uniform vec4 camera[10], burst;
flat out vec4 heat;
void main() {
    const vec2 quad[6]=vec2[6](vec2(-1,-1),vec2(1,-1),vec2(-1,1),vec2(-1,1),vec2(1,-1),vec2(1,1));
    int id=gl_VertexID/6,seed=int(burst.z)+1871;
    float age=burst.x,t=(age+.47)/60.0;
    float a=vmNoise(ivec2(seed,id)),b=vmNoise(ivec2(seed,id+91)),c=vmNoise(ivec2(seed,id+173));
    bool smoke=id<5,spark=id>=16,hit=burst.y<0.0;
    gl_Position=vec4(2,2,2,1);
    uv=quad[gl_VertexID%6];
    vec3 cam=vec3(camera[0].x,1.5+camera[4].z,camera[0].y);
    vec3 origin,forward;
    if(hit) {
        if(age>(id==0 ? 3.0 : 6.0+15.0*b))return;
        origin=p[11].xyz;
        if(occluded(cam,origin-cam))return;
        forward=-p[12].xyz;
    } else {
        if((spark && age>4.0+6.0*b) || (smoke && age>=28.0) || (!smoke && !spark && age>2.0)) return;
        forward=vec3(0,0,1);
        if(burst.y>0.0) {
            origin=vec3(.092,1.493,.856);
            kiln(origin,forward,13);
            vec3 torso=vec3(p[1].x,p[10].w+.33+p[4].w,p[1].y);
            if(occluded(torso,origin-torso) || occluded(cam,origin-cam))return;
        } else {
            origin=vec3(0,0,.954);
            KitePose k=kitePose();
            origin=kiteRotate(origin,k)+k.offset;
            forward=kiteRotate(forward,k);
            origin=vec3(p[0].x,1.5+p[4].z,p[0].y)+worldDir(origin);
            forward=worldDir(forward);
        }
    }
    vec3 right=hit ? vec3(1,0,0) : normalize(cross(vec3(0,1,0),forward));
    vec3 up=cross(forward,right);
    float angle=6.283185*(hit ? c : .125*float(id)+.077*a+vmNoise(ivec2(seed,737)));
    vec3 radial=cos(angle)*right+sin(angle)*up;
    vec3 center=origin,axis=radial;
    vec2 radius;
    float strength=exp(-age*1.46),kind=0.0;
    if(hit) {
        // Contact data is frozen in world space. Use a second reference
        // axis for nearly horizontal plates, including straight-down hits.
        axis=vec3(cos(angle),sin(angle),0);
        vec3 n=p[14].yzw;
        vec3 normal=dot(n,n)>.5 ? n : forward;
        vec3 side=normalize(cross(abs(normal.y)>.94 ? vec3(0,0,1) : vec3(0,1,0),normal));
        vec3 fan=side*cos(angle)+cross(normal,side)*sin(angle);
        vec3 v=impactVelocity(-forward,normal,fan,a,b);
        if(burst.w>0.)v*=clamp(impactSpeed(abs(dot(forward,normal)),.86,b),.36,1.36);
        bool flash=id==0, haze=id>0 && id<=3, chip=id>=4 && id<=7;
        if(chip)v*=.58;
        if(flash) {
            center+=normal*.023+forward*.016;
            radius=vec2(.163,.127);
            strength=7.4*exp(-age*1.24);
            kind=8.;
        } else if(haze) {
            center+=v*(.032*(1.-exp(-t*9.)))+vec3(0,.28*t,0);
            radius=vec2(.078+.29*t);
            strength=.21*(1.-smoothstep(1.,17.,age));
            kind=12.;
        } else {
            center+=v*t-vec3(0,4.905*t*t,0);
            // A single inelastic bounce. Solve from the launch time so a
            // skipped frame cannot change the point where the spark lands.
            float floorY=deckHeight(center.xz)+.004;
            float energy=1.;
            axis=v-vec3(0,9.81*t,0);
            if(center.y<floorY) {
                if(origin.y<floorY)return;
                float speed=sqrt(v.y*v.y+19.62*(origin.y-floorY));
                float dt=max(0.,t-(v.y+speed)/9.81);
                float rise=.31*speed-4.905*dt;
                if(rise<=0.)return;
                center.y=floorY+rise*dt;
                center.xz-=v.xz*(.42*dt);
                axis=vec3(.58*v.x,rise-4.905*dt,.58*v.z);
                energy=.44;
            }
            radius=vec2(.005+.007*c,.003+.003*b);
            float fade=1.-smoothstep(4.+15.*b,6.+15.*b,age);
            strength=fade*(chip ? .86 : energy*(3.4+4.6*a)*exp(-age*.172));
            kind=chip ? 5. : 11.;
        }
    } else if(smoke) {
        float spread=1.0-exp(-t*8.0);
        center+=forward*((.10+.40*b)*spread)+radial*(.022+.075*c)*spread;
        center.y+=t*(.22+.25*a);
        center.x+=t*(.11+.09*sin(12.0*t+b*6.0));
        radius=vec2(.86,1.14)*(.027+(.13+.09*c)*spread);
        strength=(.16+.06*b)*(1.0-smoothstep(1.0,28.0,age))*(1.0-.48*camera[9].y);
    } else if(spark) {
        kind=3.0;
        axis=forward*(1.0+4.0*c)+radial*(.85+3.6*a);
        center+=axis*t;
        center.y-=4.905*t*t;
        axis.y-=9.81*t;
        strength=(1.4+4.0*c)*(1.0-smoothstep(.5,4.0+6.0*b,age));
        radius=vec2(.0032*length(axis),.00095+.0008*c);
    } else if(id==5) {
        kind=1.0;
        center+=.053*forward;
        radius=vec2(.235);
    } else {
        kind=2.0;
        float spread=.91+.23*age,reach=(.035+.085*c)*spread;
        axis=radial*(.6+.45*b)+forward*(.74+1.4*a);
        center+=axis*(reach*.54);
        radius=vec2(reach*.87,(.017+.024*b)*spread);
        if(id<8) {
            center=origin+forward*(.055+.113*float(id-6)+age*.037);
            axis=forward;
            radius=vec2(.083,.051)*spread;
            strength*=2.25;
        }
    }
    vec3 eye=eyeDir(center-cam,camera[0].zw,camera[3].xy);
    if(eye.z<(hit ? .08 : .16))return;
    if((burst.y!=0. || age>2.) && (occluded(cam,center-cam) || occluded(origin,center-origin)))return;
    vec3 dir=eyeDir(axis,camera[0].zw,camera[3].xy);
    vec2 tangent=dir.xy-dir.z*eye.xy/eye.z;
    float span=length(tangent);
    tangent=span>.0001 ? tangent/span : vec2(1,0);
    if(!hit && spark) radius.x=max(radius.y,.0032*span);
    if(kind==2.0) radius.x=max(radius.y,radius.x*min(1.0,span));
    if(kind==11.)eye.xy+=sparkOffset(uv,eye,dir,age,c);
    else eye.xy+=tangent*(uv.x*radius.x)+vec2(-tangent.y,tangent.x)*(uv.y*radius.y);
    gl_Position=projectEye(eye,camera[9].y);
    heat=vec4(kind,strength,b,age);
}
#else
layout(location=4) in float responseCode;
layout(location=5) in vec4 latent;
layout(std140) uniform PartLight { vec4 weights[48]; };
uniform bool mirrored;
out vec3 response, restNormal;
flat out int part;
void main() {
    vec3 v=bindPose.xyz, n=rest.xyz, eye;
    int joint=int(bindPose.w);
    float ads=smoothstep(0.0,1.0,p[9].y);
    if (weapon) {
        kite(v,n,joint,finish.z);
        eye=v;
        v=worldDir(v);
        n=worldDir(n);
        toEye=-v;
        v+=vec3(p[0].x,1.5+p[4].z,p[0].y);
    } else {
        kiln(v,n,joint);
        vec3 cam=vec3(p[0].x,1.5+p[4].z,p[0].y);
        vec3 flip=vec3(1,mirrored?-1.:1.,1);
        toEye=cam*flip-v;
        eye=eyeDir(-toEye*flip,p[0].zw,p[3].xy);
    }
    uv=vec2(rest.w,texV);
    uint code=uint(responseCode);
    vec3 q=vec3(uvec3(code,code>>8u,code>>16u)&255u);
    int j=joint*3;
    vec3 adjustment=vec3(dot(latent,weights[j]),dot(latent,weights[j+1]),dot(latent,weights[j+2]));
    response=exp(clamp((q-192.0)*(.69314718/24.0)+adjustment,-6.0,3.0));
    normal=n;
    part=joint;
    restNormal=rest.xyz;
    point=v;
    local=bindPose.xyz;
    surface=weapon && joint==12 ? 12 : int(finish.y);
    gl_Position=vec4(eye.xy/(vec2(.76,.4275)*(1.0-.24*ads)),eye.z-.09,eye.z);
}
#endif
