#version 300 es
// Last five vectors of the same fireVertex record as the other backends.
layout(location=0) in vec4 contact;
layout(location=1) in vec4 face;
layout(location=2) in vec4 source;
layout(location=3) in vec4 damage;
layout(location=4) in vec4 clockSeed;
layout(location=5) in vec4 cavity;
flat out vec3 markNormal;
out vec3 fromCenter;
uniform vec4 p[15];
out vec2 uv;
flat out vec4 tile;
flat out vec3 style;
flat out vec3 origin;
flat out float age;
flat out vec3 ring[4];
out float rangeToEye;

void main() {
    const vec2 quad[6]=vec2[6](vec2(-1,-1),vec2(1,-1),vec2(-1,1),vec2(-1,1),vec2(1,-1),vec2(1,1));
    gl_Position=vec4(2,2,2,1);
    uv=quad[gl_VertexID%6];
    int id=gl_VertexID/6;
    age=clockSeed.x;
    rangeToEye=0.;
    vec3 camera=vec3(p[0].x,1.5+p[4].z,p[0].y);
    vec3 normal=normalize(face.xyz);
    origin=contact.xyz+normal*.003;
    bool glass=contact.w>0.0,steel=source.w>0.0,electric=damage.x>0.0,breach=face.w>0.0;
    vec3 side=normalize(cross(abs(normal.y)>.94 ? vec3(0,0,1) : vec3(0,1,0),normal));
    vec3 up=cross(normal,side);
    tile=vec4(0);
    markNormal=normal;
    fromCenter=vec3(0);
    if(id==0) {
        if(damage.z>0.0 || breach || dot(camera-origin,normal)<=0.0 || occluded(camera,origin-camera))return;
        uint code=uint(clockSeed.w);
        float radius=(steel ? .05 : .095)*(1.0+.35*damage.y)*(.88+.016*float((code>>17)&15u));
        vec3 path=origin-source.xyz;
        vec3 skim=path-normal*dot(normal,path);
        vec3 offset=uv.x*side+uv.y*up;
        offset+=skim*dot(skim,offset)*(.58/max(dot(path,path),.01));
        vec3 eye=eyeDir(origin+radius*offset-camera,p[0].zw,p[3].xy);
        if(eye.z<.05)return;
        rangeToEye=length(eye);
        gl_Position=projectEye(eye,p[9].y);
        vec2 across=vec2(dot(skim,side),dot(skim,up));
        float travel=length(across);
        vec2 dir=travel>1e-4 ? across/travel : vec2(1,0);
        float turn=float((code>>9)&255u)/256.0;
        float glance=smoothstep(.3,.7,travel/max(length(path),1e-4));
        dir=rotate2(dir,6.283185*mix(turn,.14*(turn-.5),glance));
        tile=vec4(dir,clockSeed.w,clamp(up.y,0.,1.));
        // Four locations immediately around the dent on the same plane.
        for(int k=0;k<4;k++) {
            vec3 axis=k<2 ? side : up;
            vec3 at=origin+axis*((k%2==0 ? .9 : -.9)*radius);
            ring[k]=eyeDir(at-camera,p[0].zw,p[3].xy);
        }
        style=vec3(steel ? 7 : 4,cavity.xy);
        fromCenter=radius*offset;
        return;
    }
    if(id==1) {
        if(age>0.0 || occluded(camera,origin-camera))return;
        vec3 start=source.xyz;
        vec3 fromEye=eyeDir(start-camera,p[0].zw,p[3].xy);
        if(length(fromEye)<.2)fromEye=vec3(.088,-.098,.74);
        vec3 b0=eyeDir(origin-camera,p[0].zw,p[3].xy);
        vec3 a0=mix(fromEye,b0,.48);
        if(min(a0.z,b0.z)<.15 || length(fromEye-b0)<.8) return;
        vec2 dir=b0.xy/b0.z-a0.xy/a0.z;
        vec3 eye=uv.x<0.0 ? a0 : b0;
        eye.xy+=uv.y*vec2(-dir.y,dir.x)/max(length(dir),1e-6)*(.0014+.00046*eye.z);
        rangeToEye=length(eye);
        gl_Position=projectEye(eye,p[9].y);
        style=vec3(3,.89,0);
        return;
    }
    int seed=int(clockSeed.z)+1871;
    float a=vmNoise(ivec2(seed,id)), b=vmNoise(ivec2(seed,id+91)), c=vmNoise(ivec2(seed,id+173));
    float t=(age+.47)/60.0;
    bool flash=id==2;
    bool dust=id<(steel||glass?5:11) && !flash;
    bool chip=!dust && id>=3 && (breach || id<(electric?19:glass?32:steel?10:29));
    if(age>(flash?(electric?7.0:2.0):(breach?39.0:23.0)*(b*.46+.54)))return;
    float phi=6.283185*c;
    vec3 radial=side*cos(phi)+up*sin(phi);
    vec3 path=origin-source.xyz;
    vec3 incoming=path/max(length(path),.0001);
    vec3 v=impactVelocity(incoming,normal,radial,a,b);
    if(cavity.z>0.)v*=clamp(impactSpeed(abs(dot(incoming,normal)),steel?1.:glass?.48:.12,b),.36,1.36);
    if(chip || dust)v*=(steel || glass) ? .79 : .60;
    if(breach)v.y+=2.23;
    vec3 center=origin+(electric?.047:0.)*normal;
    if(dust)center+=v*(.057*(1.-exp(-t*6.)))+vec3(0,.33*t,0);
    else if(!flash)center+=v*t-vec3(0,4.905*t*t,0);
    if(breach && chip)center+=vec3((a-.5)*.61,b*.36,(c-.5)*.75);
    float floorY=deckHeight(center.xz)+.004;
    if(chip && center.y<floorY){
        float tHit=(v.y+sqrt(max(0.0,v.y*v.y+19.62*(origin.y-floorY))))/9.81;
        float dt=max(0.0,t-tHit);
        center.y=floorY+max(0.0,(.31*(9.81*tHit-v.y)-4.905*dt)*dt);
        center.xz-=v.xz*.42*dt;
    }
    vec3 eye=eyeDir(center-camera,p[0].zw,p[3].xy);
    if(eye.z<.08 || center.y<=deckHeight(center.xz) || occluded(camera,center-camera))return;
    vec2 size=flash?vec2(.105):dust?vec2((.043+.32*t)*(breach?3.4:1.0)):
        vec2(.004+.011*c,.002+.006*b)*(breach?1.65:1.0);
    if(!flash && !dust && !chip) {
        vec3 dir=eyeDir(v-vec3(0,9.81*t,0),p[0].zw,p[3].xy);
        eye.xy+=sparkOffset(uv,eye,dir,age,c);
    } else {
        if(electric && flash)size=vec2(.26,.19);
        eye.xy+=rotate2(uv*size,phi+t*(16.*a-8.));
    }
    rangeToEye=length(eye);
    gl_Position=projectEye(eye,p[9].y);
    style=vec3(flash?8.:dust?12.:chip?(glass?6.:5.):11.,
        flash?(steel?5.4:2.4)*exp(-1.65*age):dust?(breach?.68:.32)*exp(-4.*t):
        chip?.89:(steel?4.6:1.5)*exp(-.20*age),b);
    if(electric && !dust && !chip) {
        style.x=flash?9.0:10.0;
        style.y=flash?10.0*exp(-age*1.26)+3.7*exp(-abs(age-4.0)*1.75):(2.6+2.25*c)*exp(-.18*age);
    }
}
