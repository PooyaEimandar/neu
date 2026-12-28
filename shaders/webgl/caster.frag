#version 300 es
// Standing fighter atlas. neu_caster_rows supplies the pose-dependent layer.
uniform highp sampler3D probes,visibility;
uniform vec4 rows[80],net[69];
uniform vec2 root;
uniform uvec4 banks;
uniform float gate;
uniform bool fallen;
uniform highp sampler2DShadow fallenDepth;
float fallenShare(vec2 at) {
    vec2 uv=.5+vec2(.5,-.5)*shadowCoord(vec3(root.x+at.x,0,root.y+at.y),root);
    if(any(lessThan(uv,vec2(0))) || any(greaterThan(uv,vec2(1)))) return 1.;
    vec2 tile=floor(gl_FragCoord.xy/80.);
    float lit=0.;
    for(int j=0;j<12;j++) {
        vec2 offset=rotate2(vec2(j%2==0?.011:.035,0),float(j)*.523599);
        vec2 tap=(tile+clamp(uv+offset,.008,.992))*vec2(85,128)/256.;
        lit+=texture(fallenDepth,vec3(tap,.997));
    }
    return mix(.22+.78*lit/12.,1.,smoothstep(.91,1.,2.*max(abs(uv.x-.5),abs(uv.y-.5))));
}
out vec4 shadow;
vec4 bend(vec4 x) { return max(x,.0625*x); }
float seen(vec2 at,int row) {
    vec4 a[4];
    for(int k=0;k<4;k++) a[k]=bend(rows[row+k]*at.x+rows[row+k+4]*at.y+rows[row+k+8]);
    float v=net[68].x;
    for(int k=0;k<4;k++){
        vec4 sum=rows[row+12+k];
        for(int i=0;i<16;i++)sum+=a[i/4][i%4]*net[4*i+k];
        v+=dot(bend(sum),net[64+k]);
    }
    return 1./(1.+exp(-clamp(v,-10.,10.)));
}
void main(){
    vec2 at=(fract(gl_FragCoord.xy/80.)-.5)*4.;
    shadow=vec4(1);
    if(dot(at,at)>=4.)return;
    float floorY=deckHeight(root),height=5.26-floorY;
    vec3 origin=vec3(root.x,floorY+.16,root.y);
    if(occluded(origin,vec3(at.x,deckHeight(root+at)-floorY,at.y)))return;
    if(fallen) {
        shadow.r=fallenShare(at);
        return;
    }
    vec3 uv=vec3((root+vec2(18,21))/vec2(36,42),.5*((floorY+.3)/5.4+gate));
    vec4 vis=textureLod(visibility,uv,0.);
    vec3 luma=vec3(.2126,.7152,.0722);
    float room=2.8*max(.037,dot(luma,poweredProbe(textureLod(probes,uv,0.),uv,vec3(root.x,floorY+.3,root.y),banks).rgb));
    float kept=.000001+room*seen(at,64),total=.000001+room;
    ivec2 cell=ivec2(floor(root/vec2(5,6)-vec2(.5,0)));
    for(int j=0;j<4;j++) {
        ivec2 ix=cell+ivec2(j%2,j/2);
        vec2 c=vec2(ix)*vec2(5,6)+vec2(2.5,0);
        vec2 d=c-root-at;
        float reach=dot(d,d)+height*height;
        float light=13.75*bankEnergy(d,ix,vis,banks)*dot(lampColor(c),luma)*height*height/(reach*reach);
        if(light>0.) {
            kept+=light*seen(at,j*16);
            total+=light;
        }
    }
    shadow.r=mix(kept/total,1.,smoothstep(1.6,2.,length(at)));
}
