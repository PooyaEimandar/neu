// The same fixture colours, edge fade and two-bit circuits as frontline_map.
vec3 yardColor(vec2 c) {
    vec3 zone=c.y<0.0 ? vec3(.048,.55,.98) : vec3(1,.185,.039);
    if(abs(c.y)<=12.3 && abs(c.x)>=5.2)
        zone=c.x>0.0 ? (c.x>=11.8 ? vec3(1,.36,.018) : vec3(1,.55,.022)) :
                       (c.x< -12.45 ? vec3(.27,.50,1) : vec3(.018,.94,.72));
    return zone;
}

vec3 lampColor(vec2 c) {
    vec3 lamp=c.y<0.0 ? vec3(.73,.91,1.08) : vec3(1.14,.92,.69);
    return mix(vec3(1),mix(lamp,yardColor(c),.13),.79)*1.14;
}

float bankEnergy(vec2 d, ivec2 ix, vec4 visibility, uvec4 outage) {
    ivec2 tile=ix+ivec2(4,3);
    if(any(lessThan(tile,ivec2(0))) || tile.x>=8 || tile.y>=7) return 0.0;
    int bit=2*(tile.y*8+tile.x);
    uint dead=(outage[bit/32]>>uint(bit%32))&3u;
    float power=1.0-.5*float((dead&1u)+(dead>>1));
    vec2 fade=1.0-smoothstep(vec2(3.95,4.74),vec2(5,6),abs(d));
    return visibility[(ix.x&1)+2*(ix.y&1)]*fade.x*fade.y*power;
}

vec3 eyeDir(vec3 delta,vec2 yaw,vec2 pitch) {
    float z=dot(delta.xz,yaw);
    return vec3(dot(delta.xz,vec2(yaw.y,-yaw.x)),delta.y*pitch.y-z*pitch.x,
                z*pitch.y+delta.y*pitch.x);
}

vec4 projectEye(vec3 eye,float sight) {
    float zoom=1.0-.24*smoothstep(0.0,1.0,sight);
    return vec4(eye.xy/(vec2(.76,.4275)*zoom),eye.z-.09,eye.z);
}

vec2 rotate2(vec2 v,float angle) {
    float c=cos(angle),s=sin(angle);
    return mat2(c,s,-s,c)*v;
}

// Scanned kit surfaces keep their fastenings at the edges of each face.
float boxCut(float u,float rim,float width,float plate) {
    return abs(u)<plate?u:sign(u)*max(.5*width-rim,0.);
}
// A detached piece takes the coordinates of its original face, then carries
// the resulting tangent frame with it as it falls.
vec2 caseTile(int id,vec4 box,vec3 pos,vec3 face,out vec2 direction,out bool turned) {
    vec2 size=.5*(box.zw-box.xy),delta=pos.xz-.5*(box.xy+box.zw);
    bool lid=face.y>.5;
    turned=lid && size.y>size.x;
    if(lid){
        if(turned){delta=vec2(delta.y,-delta.x);size=size.yx;}
        vec2 wide=id<4?vec2(2.45,.65):vec2(2.1,1.65);
        vec2 gap=size-abs(delta);
        direction=vec2(1,turned?-1:1);
        vec2 at=vec2(boxCut(delta.x,gap.x,wide.x,0.),-boxCut(delta.y,gap.y,wide.y,0.));
        return at*800.+(id<4?vec2(1024,1712):vec2(884,704));
    }
    direction=vec2(sign(face.x-face.z),1);
    bool side=abs(face.x)>.5;
    float u=(side?delta.y:delta.x)*direction.x,reach=side?size.y:size.x;
    float cut=boxCut(u,reach-abs(u),id<4?2.45:2.10,reach<.7?0.:.25);
    return vec2(cut,1.12-pos.y)*800.+(id<4?vec2(1024,44):vec2(884,1064));
}

float deckHeight(vec2 p) {
    return p.x>=11.8 ? 1.5*clamp((12.0-abs(p.y))/7.0,0.0,1.0) : 0.0;
}

// The new magazine replaces the old one at maximum withdrawal.
float magazineRounds(float remaining,float count) {
    return remaining>0.0 && remaining<=.5 ? 12.0 : count;
}

float vmNoise(ivec2 xy){
    uint q=uint(xy.x)*1597334677u+uint(xy.y)*3812015801u;
    q=(q^(q>>16))*0x7feb352du;
    q=(q^(q>>15))*0x846ca68bu;
    return float(q^(q>>16))*(1.0/4294967296.0);
}

// A single active gate state is relit. The two source grids remain immutable.
uniform highp sampler3D lostLight;
// Dead strip share, cover occlusion and recovered surface bounce.
vec3 lightLoss(vec3 uv) {
    return textureLod(lostLight,vec3(uv.xy,fract(uv.z*2.)),0.).rgb;
}
vec4 liveProbe(vec4 probe,vec3 uv) {
    vec3 loss=lightLoss(uv);
    float left=1.-probe.a*loss.r;
    return vec4(probe.rgb*left*(1.-loss.g),probe.a*(1.-loss.r)/max(left,.0001));
}

uniform highp sampler2D lensData;
struct Lens { vec3 normal,along,power; };
vec3 lensAxis(int face) {
    vec3 v=vec3(0);
    v[face/2]=(face&1)==1?1.:-1.;
    return v;
}
float lensFade(float dd) { return 1.-smoothstep(15.,25.,dd); }
bool lensOn(int i) { return texelFetch(lensData,ivec2(i,2),0).r>0.; }
Lens lensAt(int i,vec4 at) {
    vec4 shape=texelFetch(lensData,ivec2(i,1),0);
    vec3 along=vec3(0);
    along[int(shape.x)]=1.;
    vec3 tint=shape.z==1.?vec3(.30,.64,1):shape.z==2.?vec3(1,.42,.035):
              shape.z==3.?vec3(.70,.83,1):yardColor(at.xz);
    return Lens(lensAxis(int(shape.y)),along,mix(tint,vec3(1),.16)*shape.w);
}

// A tapered 4 x 4 bank window keeps the bounce continuous as its centre
// crosses the fixture grid. It is skipped while every bank has power.
float bankShare(vec3 x,uvec4 outage,out float deadWeight) {
    deadWeight=0.;
    if(all(equal(outage,uvec4(0))))return 1.;
    vec2 u=(x.xz-vec2(2.5,0))/vec2(5,6);
    ivec2 cell=ivec2(floor(u));
    float total=0.,lost=0.;
    for(int j=-1;j<=2;j++)for(int k=-1;k<=2;k++){
        ivec2 ix=cell+ivec2(j,k);
        vec2 taper=clamp(3.-2.*abs(vec2(ix)-u),0.,1.);
        float w=taper.x*taper.y;
        vec2 c=vec2(ix)*vec2(5,6)+vec2(2.5,0);
        if(w<=0. || abs(c.x)>18. || abs(c.y)>21.)continue;
        int bit=2*((ix.y+3)*8+ix.x+4);
        uint dead=(outage[bit/32]>>uint(bit%32))&3u;
        if(dead!=0u)deadWeight=max(deadWeight,w);
        vec3 d=vec3(c.x,4.96,c.y)-x;
        w/=1.+dot(d,d);
        total+=w;
        lost+=w*.5*float((dead&1u)+(dead>>1));
    }
    return 1.-lost/max(.0001,total);
}
vec4 poweredProbe(vec4 probe,vec3 uv,vec3 x,uvec4 outage) {
    vec4 live=liveProbe(probe,uv);
    float weight;
    float left=mix(bankShare(x,outage,weight),1.,live.a);
    return vec4(live.rgb*left,live.a/max(left,.0001));
}

// Shared room occlusion for finite lights and the floor shadow atlas.
uniform vec4 obstacleBox[43];
uniform float obstacleTop[43];
uniform int obstacles;
bool occluded(vec3 x,vec3 d) {
    vec3 inv=1./mix(d,vec3(.000001),lessThan(abs(d),vec3(.000001)));
    for(int i=0;i<obstacles;i++){
        vec3 a=(vec3(obstacleBox[i].x,0,obstacleBox[i].y)-x)*inv;
        vec3 b=(vec3(obstacleBox[i].z,obstacleTop[i],obstacleBox[i].w)-x)*inv;
        vec3 lo=min(a,b),hi=max(a,b);
        if(max(max(lo.x,lo.y),max(lo.z,.001))<min(min(hi.x,hi.y),min(hi.z,.999)))return true;
    }
    for(int i=1;i<5;i++){
        vec3 q=x+d*(float(i)*.2);
        if(q.y<deckHeight(q.xz))return true;
    }
    return false;
}

float hash21(vec2 q) {
    vec3 a=fract(q.xyx*.1031);
    a+=dot(a,a.yzx+33.33);
    return fract((a.x+a.y)*a.z);
}

// The same slab, scan and amount of reflected light under the room and rigs.
vec3 slabUV(vec2 xz,bool paint) {
    vec2 shift=hash21(floor(xz*.5))*vec2(7.3,3.7);
    return vec3(xz*vec2(1,-1)/(paint?2.5:3.)+shift,paint?4.:1.);
}
float abrasion(float rough,bool paint) {
    return clamp((rough-(paint?.505:.772))*(paint?1.6:1.9),-.19,.26);
}
// Generated by train_transport.py
float reflectionWeight(float x,float y,float z) {
    vec4 h=vec4(-0.0067801,-0.5887173,-0.7928865,-0.8712800);
    h+=vec4(0.2485881,0.3236348,0.2541091,0.2628499)*x;
    h+=vec4(0.2713671,-0.0947483,1.0918808,0.8754199)*y;
    h+=vec4(0.0708928,-0.1823257,-0.3371048,-0.0942622)*z;
    return dot(max(h,vec4(0.0)),vec4(0.1444634,0.0783435,0.7982705,1.6662896)) + -0.0024051;
}

float floorSheen(float finish,float cosine) {
    float grazing=clamp(1.-cosine,0.,1.);
    return clamp(reflectionWeight(smoothstep(.32,.66,finish),grazing,pow(grazing,5.)),0.,.88);
}

// RigLight in gear.metal. The OpenGL tile grows upwards, so flip clip Y
// at write time to keep the same lookup coordinates and four PCF taps.
uniform vec4 rigLight[3];
vec3 rigClip(vec3 world) {
    vec3 q=(world-rigLight[0].xyz)/rigLight[0].w;
    return vec3(2.*(q.xz-q.y*rigLight[1].xy),.5-q.y);
}
vec2 shadowCoord(vec3 v,vec2 root) {
    vec2 slope=vec2(.44,.35)*tanh(root*vec2(.75,.81));
    return (v.xz-root+v.y*slope)/1.85;
}
