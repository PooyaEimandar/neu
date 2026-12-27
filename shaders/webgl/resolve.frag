#version 300 es
// World-resolution counterpart of resolveArena in finish.metal.
precision highp float;
precision highp int;
uniform highp sampler2D world, depthMap, spread;
uniform bool radiance, linearTarget;
uniform float zoom;
out vec4 color;
const vec3 luma=vec3(.24,.64,.12);

ivec2 bounded(ivec2 p) {
    return clamp(p,ivec2(0),textureSize(world,0)-1);
}
vec3 light(ivec2 p) {
    vec3 c=texelFetch(world,bounded(p),0).rgb;
    return linearTarget?c:4.*c*c;
}
// The hardware stores forward depth. The contact estimator compares
// distances along the camera rays, including at the screen edges.
float distanceAt(ivec2 p,vec2 scale) {
    p=bounded(p);
    vec2 offset=(vec2(p)+.5-.5*vec2(textureSize(world,0)))*scale;
    return .045*sqrt(1.+dot(offset,offset))/max(.00001,1.-texelFetch(depthMap,p,0).r);
}
float contactShade(ivec2 p) {
    vec2 scale=vec2(1.52,.855)*zoom/vec2(textureSize(world,0));
    float depth=distanceAt(p,scale),ambient=0.;
    const ivec2 dirs[8]=ivec2[8](ivec2(1,0),ivec2(1,1),ivec2(0,1),ivec2(-1,1),
        ivec2(-1,0),ivec2(-1,-1),ivec2(0,-1),ivec2(1,-1));
    for(int i=0;i<8;i++) {
        ivec2 d=dirs[i];
        ivec3 r=(i&1)==1 ? ivec3(2,6,13) : ivec3(3,9,18);
        vec3 around=vec3(distanceAt(p+d*r.x,scale),distanceAt(p+d*r.y,scale),distanceAt(p+d*r.z,scale));
        vec3 delta=(depth-around)/max(.04,depth);
        vec3 blocked=smoothstep(vec3(.003,.01,.022),vec3(.027,.043,.08),delta);
        ambient+=dot(blocked*(1.-smoothstep(.10,.38,delta)),vec3(.42,.33,.25));
    }
    return ambient;
}

// Follow the stair step in either direction. Only mix across a step
// whose closer end crosses this pixel, leaving continuous grain intact.
vec3 straightEdge(ivec2 p,vec3 v,vec3 east,vec3 west,vec3 south,vec3 north) {
    float m=dot(v,luma);
    vec4 sides=vec4(dot(east,luma),dot(west,luma),dot(south,luma),dot(north,luma));
    float high=max(m,max(max(sides.x,sides.y),max(sides.z,sides.w)));
    float low=min(m,min(min(sides.x,sides.y),min(sides.z,sides.w)));
    if(high-low<.004+.42*high)return v;
    bool level=abs(sides.z+sides.w-2.*m)>=abs(sides.x+sides.y-2.*m);
    vec2 beside=level?sides.zw:sides.xy;
    bool next=abs(beside.x-m)>=abs(beside.y-m);
    float other=next?beside.x:beside.y,middle=.5*(m+other),threshold=.25*abs(other-m);
    ivec2 along=level?ivec2(1,0):ivec2(0,-1), across=level?ivec2(0,-1):ivec2(1,0);
    if(!next)across=-across;
    const int reach[5]=int[5](1,2,4,7,12);
    vec2 ends=vec2(14.),change=vec2(0.);
    for(int k=0;k<5;k++) {
        ivec2 d=reach[k]*along;
        vec2 off=.5*vec2(dot(light(p+d)+light(p+d+across),luma),
                          dot(light(p-d)+light(p-d+across),luma))-middle;
        for(int j=0;j<2;j++)if(ends[j]==14. && abs(off[j])>=threshold){
            change[j]=off[j];
            ends[j]=float(reach[k]);
        }
        if(max(ends.x,ends.y)<14.)break;
    }
    float off=ends.x<ends.y?change.x:change.y;
    if(off==0. || (off>0.)==(m>middle))return v;
    float amount=.5-min(ends.x,ends.y)/(ends.x+ends.y);
    return mix(v,next?(level?south:east):(level?north:west),amount);
}

void main() {
    ivec2 p=ivec2(gl_FragCoord.xy);
    const ivec2 dx=ivec2(1,0),dy=ivec2(0,1);
    vec3 east=light(p+dx),west=light(p-dx),south=light(p-dy),north=light(p+dy);
    vec3 x=east+west,y=south+north,avg=(x+y)*.25;
    vec3 v=straightEdge(p,light(p),east,west,south,north);
    float weight=smoothstep(.024,.23,abs(dot(v-avg,luma)));
    if(radiance) {
        float ax=abs(dot(v-.5*x,luma)),ay=abs(dot(v-.5*y,luma)),peak=max(ax,ay);
        float strength=smoothstep(.022,.14,peak/(.12+dot(avg,luma)));
        vec3 ridge=mix(avg,.5*mix(y,x,clamp(.5+.5*(ax-ay)/(.001+peak),0.,1.)),.35);
        vec3 diag=light(p+dx+dy)+light(p-dx-dy)+light(p+dx-dy)+light(p-dx+dy);
        v=mix(v,mix(ridge,.25*diag,.25),mix(.38*weight,.61,strength));
    } else v=mix(v,avg,.38*weight);
    vec3 glow=texture(spread,gl_FragCoord.xy/vec2(textureSize(world,0))).rgb;
    if(!linearTarget)glow*=glow;
    float ambient=contactShade(p);
    vec3 rgb=v*(1.-.091*ambient)+glow;
    if(radiance) {
        float value=dot(v,vec3(.2126,.7152,.0722));
        float contrast=.62+.72*value/(.115+value);
        rgb=v*(contrast*exp2(-.30*ambient))+1.42*glow;
    }
    // Preserve a floor mask so virtual geometry can depth-test below it.
    float floorMask=texelFetch(world,p,0).a==1. ? 1. : 0.;
    color=vec4(linearTarget?rgb:.5*sqrt(rgb),floorMask);
}
