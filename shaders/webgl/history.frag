#version 300 es
// GLSL counterpart of temporal.metal and memory.metal. Screen Y increases
// upwards here. Alpha holds the surface tag, with 0 for live light and 1 for ground.
precision highp float;
precision highp int;
uniform highp sampler2D currentLight, currentDepth, storedLight, storedDepth;
uniform vec4 cameras[31];
uniform vec4 trust[42]; // 81 halfs padded to 21 vectors per checkpoint
uniform ivec2 raster;
uniform int operation; // 0 temporal, 1 remember, 2 recall, 3 expand
uniform bool linearTarget;
out vec4 filtered;

vec3 decode(vec3 encoded) {
    return linearTarget?encoded:4.0*encoded*encoded;
}
vec3 lightAt(ivec2 xy,ivec2 last) {
    return decode(texelFetch(currentLight,clamp(xy,ivec2(0),last),0).rgb);
}
float historyTrust(vec4 a,vec4 b,float limit,bool recall) {
    int k=recall?21:0;
    vec4 h=trust[k+16],g=trust[k+17];
    for(int j=0;j<4;j++) {
        h+=trust[k+2*j]*a[j]+trust[k+2*j+8]*b[j];
        g+=trust[k+2*j+1]*a[j]+trust[k+2*j+9]*b[j];
    }
    float logit=dot(max(h,.1*h),trust[k+18])+dot(max(g,.1*g),trust[k+19])+trust[k+20].x;
    return limit/(1.0+exp(clamp(-logit,-12.0,12.0)));
}
vec2 cameraPlane(vec2 xy,vec2 size,float aim) {
    float zoom=1.0-.24*smoothstep(0.0,1.0,aim);
    return ((xy+.5)/size-.5)*vec2(1.52,.855)*zoom;
}
// GL clip Z is eye.z-.09, so hardware depth is 1-.045/eye.z.
float forwardZ(float depth) {
    return .045/max(.00001,1.0-depth);
}
void main() {
    ivec2 xy=ivec2(gl_FragCoord.xy);
    ivec2 size=textureSize(currentLight,0),last=size-1;
    if(operation==3) {
        // Interpolate colour only within one depth surface. Never filter
        // surface IDs or depth, which are needed by recall and the rigs.
        vec2 pos=gl_FragCoord.xy*vec2(raster)/vec2(textureSize(storedLight,0))-.5;
        ivec2 nearest=ivec2(pos+.5);
        gl_FragDepth=texelFetch(currentDepth,nearest,0).r;
        filtered=texelFetch(currentLight,nearest,0);
        float z=forwardZ(gl_FragDepth);
        vec2 f=fract(pos);
        vec4 sum=vec4(0);
        for(int k=0;k<4;k++){
            ivec2 q=clamp(ivec2(floor(pos))+ivec2(k%2,k/2),ivec2(0),raster-1);
            float depth=forwardZ(texelFetch(currentDepth,q,0).r);
            float weight=(k%2==1?f.x:1.-f.x)*(k>=2?f.y:1.-f.y);
            if(abs(depth-z)<.02+.04*z)
                sum+=vec4(decode(texelFetch(currentLight,q,0).rgb),1)*weight;
        }
        vec3 rgb=sum.rgb/max(sum.a,.001);
        filtered.rgb=linearTarget?rgb:.5*sqrt(rgb);
        return;
    }
    vec4 now=texelFetch(currentLight,xy,0);
    filtered=now;
    gl_FragDepth=texelFetch(currentDepth,xy,0).r;
    // Recall slots always use packed RGBA8, including on HDR devices.
    if(operation==1 && linearTarget)filtered.rgb=.5*sqrt(now.rgb);
    if(now.a==0.0 || now.a==1.0) return;
    if(operation==1) {
        // Anchor pixels need a homogeneous 3x3 footprint.
        if(any(equal(xy,ivec2(0))) || any(equal(xy,last))) {filtered.a=0.0; return;}
        for(int y=-1;y<=1;y++)for(int x=-1;x<=1;x++)
            if(texelFetch(currentLight,xy+ivec2(x,y),0).a!=now.a) filtered.a=0.0;
        return;
    }
    bool recall=operation==2;
    vec2 ray=cameraPlane(vec2(xy),vec2(size),cameras[9].y);
    vec2 yaw=cameras[0].zw,pitch=cameras[3].xy;
    float f=pitch.y-ray.y*pitch.x;
    vec3 dir=vec3(yaw.x*f+yaw.y*ray.x,pitch.x+pitch.y*ray.y,yaw.y*f-yaw.x*ray.x);
    vec3 delta=vec3(cameras[0].x-cameras[15].x,cameras[4].z-cameras[19].z,cameras[0].y-cameras[15].y);
    vec3 fromOld=delta+dir*forwardZ(gl_FragDepth);
    yaw=cameras[15].zw;
    pitch=cameras[18].xy;
    float z=dot(fromOld.xz,yaw);
    vec3 eye=vec3(dot(fromOld.xz,vec2(yaw.y,-yaw.x)),
                  fromOld.y*pitch.y-z*pitch.x,z*pitch.y+fromOld.y*pitch.x);
    if(eye.z<=.01) return;
    float zoom=1.0-.24*smoothstep(0.0,1.0,cameras[24].y);
    vec2 uv=vec2(last)*.5+eye.xy*(float(size.x)/1.52)/(zoom*eye.z);
    float motion=length(uv-vec2(xy));
    if(motion<.01) {
        if(!recall) return;
        uv=vec2(xy);
    }
    if(any(lessThan(uv,vec2(0))) || any(greaterThanEqual(uv,vec2(last)))) return;

    float expected=length(fromOld);
    float tolerance=.003+((recall || motion>1.0)?.004:.008)*expected;
    ivec2 q=ivec2(uv);
    vec2 phase=fract(uv);
    vec3 sum=vec3(0);
    float support=0.0;
    for(int j=0;j<4;j++){
        ivec2 tap=q+ivec2(j%2,j/2);
        vec4 other=texelFetch(storedLight,tap,0);
        if(recall ? round(other.a*255.)!=round(now.a*255.) : (other.a==0.0 || other.a==1.0)) continue;
        vec2 plane=cameraPlane(vec2(tap),vec2(size),cameras[24].y);
        float dist=forwardZ(texelFetch(storedDepth,tap,0).r)*sqrt(1.0+dot(plane,plane));
        if(abs(dist-expected)>=tolerance) continue;
        float weight=(j%2==1?phase.x:1.0-phase.x)*(j>=2?phase.y:1.0-phase.y);
        sum+=(recall?4.*other.rgb*other.rgb:decode(other.rgb))*weight;
        support+=weight;
    }
    if(support<.45)return;
    vec3 center=decode(now.rgb);
    vec3 a=lightAt(xy+ivec2(1,0),last),b=lightAt(xy-ivec2(1,0),last);
    vec3 c=lightAt(xy+ivec2(0,1),last),d=lightAt(xy-ivec2(0,1),last);
    vec3 lo=min(center,min(min(a,b),min(c,d)));
    vec3 hi=max(center,max(max(a,b),max(c,d)));
    vec3 prior=sum/support,clipped=clamp(prior,lo,hi),avg=.25*(a+b+c+d);
    const vec3 lum=vec3(.24,.64,.12);
    float scale=1.0/(.01+dot(hi,lum));
    float span=dot(hi-lo,lum);
    float residual=dot(abs(center-clipped),lum);
    float change=dot(abs(prior-clipped),lum)*scale;
    vec4 x=vec4(residual*scale,residual/(span+.001),span*scale,dot(abs(center-avg),lum)*scale);
    vec4 y=vec4(dot(abs(clipped-avg),lum)*scale,2.0*dot(phase,1.0-phase),
                recall?cameras[30].y:min(1.0,motion*.03125),support);
    float limit=.85*support*(1.0-smoothstep(.04,.4,change));
    if(recall) limit*=cameras[30].x;
    else limit*=mix(1.0,smoothstep(.45,.85,support)*(1.0-smoothstep(.08,.42,residual*scale)),
                    smoothstep(1.0,36.0,motion));
    if(limit>0.0) {
        vec3 rgb=mix(center,clipped,historyTrust(x,y,limit,recall));
        filtered.rgb=linearTarget?rgb:.5*sqrt(rgb);
    }
}
