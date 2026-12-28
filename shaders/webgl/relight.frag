#version 300 es
// Six finite diffusers per oriented cell for lensShine. Changes in power
// only update the affected slices of the separate strip-share volume.
uniform bool dark;
uniform int slice;

// Represent cells near a solid by the surface that samples them. A point
// in the open takes light from all sides.
vec4 surfaceOffset(inout vec3 x) {
    vec3 n=vec3(0,1,0);
    float gap=x.y-deckHeight(x.xz);
    if(5.4-x.y<gap){gap=5.4-x.y;n=vec3(0,-1,0);}
    if(18.-abs(x.x)<gap){gap=18.-abs(x.x);n=vec3(-sign(x.x),0,0);}
    if(21.-abs(x.z)<gap){gap=21.-abs(x.z);n=vec3(0,0,-sign(x.z));}
    for(int i=0;i<obstacles;i++) {
        vec2 d=x.xz-.5*(obstacleBox[i].xy+obstacleBox[i].zw);
        vec2 g=abs(d)-.5*(obstacleBox[i].zw-obstacleBox[i].xy);
        float y=x.y-obstacleTop[i],edge=max(max(g.x,g.y),y);
        if(edge>=gap || (g.x>0. && g.y>0.) || (y>0. && max(g.x,g.y)>0.))continue;
        gap=edge;
        n=edge==y ? vec3(0,1,0) : edge==g.x ? vec3(sign(d.x),0,0) : vec3(0,0,sign(d.y));
    }
    if(gap<-.5 || gap>.55)return vec4(0);
    x+=n*max(0.,.17-gap);
    return vec4(n*max(.17,gap),1.-smoothstep(.2,.55,gap));
}

#ifdef LENS_MAP
layout(location=0) out highp uvec4 result;
void main() {
    ivec2 q=ivec2(gl_FragCoord.xy);
    vec3 n=lensAxis(q.x/36);
    vec3 x=(vec3(q.x%36,q.y/42,q.y%42)+.5)*vec3(1,.9,1)-vec3(18,0,21);
    vec3 at=x;
    vec4 off=surfaceOffset(at);
    if(dot(off.xyz,n)>0.) x=at-off.xyz;
    x+=.05*n;
    float score[6];
    uint ids[6];
    for(int k=0;k<6;k++){score[k]=0.;ids[k]=65535u;}
    for(int i=0;i<textureSize(lensData,0).x;i++){
        vec4 pos=texelFetch(lensData,ivec2(i,0),0);
        vec3 d=pos.xyz-x;
        if(dot(d,d)>(6.+pos.w)*(6.+pos.w))continue;
        Lens lamp=lensAt(i,pos);
        if(dot(n,d)+pos.w*abs(dot(n,lamp.along))<-.1)continue;
        vec3 delta=d-lamp.along*clamp(dot(d,lamp.along),-pos.w,pos.w);
        float dd=dot(delta,delta)+.05;
        float value=lamp.power.g*(.5-.5*dot(lamp.normal,delta)*inversesqrt(dd))*lensFade(dd)/dd;
        if(value<=score[5] || occluded(x,delta))continue;
        int k=5;
        for(;k>0;k--){
            if(score[k-1]>=value)break;
            score[k]=score[k-1];ids[k]=ids[k-1];
        }
        score[k]=value;
        ids[k]=uint(i);
    }
    result=uvec4(ids[0],ids[2],ids[4],0u)|(uvec4(ids[1],ids[3],ids[5],0u)<<16u);
}
#else
// Match caseBounce in frontline_field.metal. Probes saw an empty room,
// while the surface field saw intact cases except under their footprints.
uniform vec4 cargoBox[6];
uniform vec2 cargoState[6]; // height and missing flag
vec2 caseBounce(vec3 x) {
    float intact=1.,live=1.;
    for(int i=0;i<6;i++){
        vec4 b=cargoBox[i];
        vec3 lo=vec3(b.x,0,b.y),hi=vec3(b.z,cargoState[i].x,b.w);
        vec3 d=clamp(x,lo,hi)-x;
        float dd=dot(d,d);
        if(dd<=0. || dd>=2.25)continue;
        if(occluded(x,d*.98))continue;
        vec3 span=hi-lo;
        float area=dot(abs(d)*inversesqrt(dd),span.yzx*span.zxy);
        float keep=1.-.28*area/(area+3.141593*dd)*(1.-smoothstep(.25,2.25,dd));
        intact*=keep;
        if(cargoState[i].y==0.)live*=keep;
    }
    live=max(.6,live);
    return vec2(1.-live,live/max(.6,intact)-1.);
}
out vec4 result;
void main(){
    vec3 x=vec3(gl_FragCoord.x*.25-18.,(float(slice)+.5)*.225,gl_FragCoord.y*.25-21.);
    result=vec4(0.,caseBounce(x),0.);
    if(!dark)return;
    vec4 off=surfaceOffset(x);
    float lost=0.,total=.0003;
    for(int i=0;i<textureSize(lensData,0).x;i++){
        vec4 pos=texelFetch(lensData,ivec2(i,0),0);
        vec3 d=pos.xyz-x;
        if(dot(d,d)>(5.+pos.w)*(5.+pos.w))continue;
        Lens l=lensAt(i,pos);
        if(dot(l.normal,d)>.065)continue;
        d-=l.along*clamp(dot(d,l.along),-pos.w,pos.w);
        float dd=dot(d,d);
        if(dd>=25. || occluded(x,d))continue;
        float power=dot(l.power,vec3(.2126,.7152,.0722));
        float front=.5-.5*dot(l.normal,d)*inversesqrt(max(dd,.000001));
        vec3 ray=d+off.xyz;
        float cosine=dot(ray,off.xyz)*inversesqrt(max(.000001,dot(ray,ray)*dot(off.xyz,off.xyz)));
        float weight=mix(.25,.04+clamp(cosine,0.,1.),off.w);
        float amount=power*front*lensFade(dd)*weight/max(dd,.05);
        total+=amount;
        if(!lensOn(i))lost+=amount;
    }
    result.r=lost/total;
}
#endif
