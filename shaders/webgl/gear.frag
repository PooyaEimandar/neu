#version 300 es
precision highp float;
precision highp int;
#if defined(LIGHT_PASS) || defined(DEPTH_PASS)
void main() {}
#else
uniform highp uvec4 scarCodes;
uniform highp sampler2DArray markColor,markSurface;
uniform vec4 scars[3];
in vec3 response, restNormal;
flat in int part;
uniform sampler2D albedo, detail;
uniform bool weapon;
uniform highp sampler2DShadow rigDepth;
uniform float exposure;
uniform int layer;
in vec2 uv;
in vec3 normal, toEye, local;
flat in int surface;
out vec4 color;

bool digit(vec2 q, int number) {
    const int segments[10]=int[10](63,6,91,79,102,109,125,7,127,111);
    int mask=segments[clamp(number,0,9)];
    int h=q.y>.5 ? 1 : q.y<-.5 ? 8 : 64;
    int v=q.x<0.0 ? (q.y>0.0 ? 32 : 16) : (q.y>0.0 ? 2 : 4);
    vec2 a=abs(q);
    return ((mask&h)!=0 && a.x<.44 && min(abs(a.y-.88),a.y)<.094)
        || ((mask&v)!=0 && abs(a.x-.45)<.092 && abs(a.y-.44)<.37);
}

vec3 counter() {
    vec2 q=(local.xy-vec2(0,.0708))/vec2(.0095,.0077);
    int count=int(magazineRounds(p[3].w,p[9].x));
    vec3 back=vec3(.0024,.0075,.0115)*(1.+.55*q.y);
    if(p[3].w>.3 && p[3].w<.7)return back;
    bool tens=q.x< -1.82;
    vec2 pos=q+vec2(tens ? 2.55 : 1.09,0);
    bool cell=digit(pos,8),lit=digit(pos,tens?count/10:count%10);
    if(q.x>.16 && q.x<3.28 && abs(q.y)<.66) {
        float bar=(q.x-.16)/.26;
        cell=fract(bar)<.64 && abs(q.y)<.32+.1*floor(bar*.33);
        lit=cell && bar<float(count);
    }
    vec3 ink=count<=3 ? vec3(1.75,.29,.045) : vec3(.065,1.31,1.54);
    return lit?ink:cell?back*1.9:back;
}

float rigVisibility(vec3 n) {
    float size=rigLight[2].x;
    if(size<=0.)return 1.;
    vec3 dir=normalize(vec3(rigLight[1].x,1,rigLight[1].y));
    float grazing=1.-clamp(dot(n,dir),0.,1.);
    vec3 q=rigClip(point+n*(rigLight[0].w/size)*(.45+1.12*grazing));
    vec2 xy=(q.xy*vec2(.5,-.5)+.5)*size;
    float edge=min(min(xy.x,xy.y),size-max(xy.x,xy.y));
    if(edge<2. || q.z<=0. || q.z>=1.)return 1.;
    vec2 inv=1./vec2(textureSize(rigDepth,0));
    vec2 uv=(xy+rigLight[1].zw)*inv;
    vec2 a=vec2(.91,.38)*inv,b=vec2(-.38,.91)*inv;
    float z=q.z-(.77+grazing*.85)/size;
    float lit=texture(rigDepth,vec3(uv-a,z))+texture(rigDepth,vec3(uv+a,z))+
              texture(rigDepth,vec3(uv-b,z))+texture(rigDepth,vec3(uv+b,z));
    return mix(1.,.25*lit,smoothstep(2.,6.,edge));
}

vec3 damageArmor(vec3 rgb,vec3 base) {
    vec3 an=abs(restNormal);
    for(int i=3;i>=0;i--) {
        vec4 strike=i==0 ? p[13] : scars[i-1];
        if(float(part)!=strike.w)continue;
        vec3 d=local-strike.xyz;
        float radius=length(d);
        uint code=scarCodes[i];
        float size=.047*(.88+.016*float((code>>17)&15u));
        if(radius>=size)continue;
        vec2 plane=an.x>max(an.y,an.z) ? d.zy : an.y>an.z ? d.xz : d.xy;
        vec2 st=rotate2(plane*(radius/max(length(plane),1e-5)),6.283185*float((code>>9)&255u)/256.0)/size;
        if((code&256u)!=0u) st.y=-st.y;
        vec3 at=vec3(.5+.5*st.x,.5-.5*st.y,float(code&255u));
        vec4 a=texture(markColor,at), b=texture(markSurface,at);
        vec2 n=b.xy*2.0-1.0;
        float nz=sqrt(max(0.0,1.0-dot(n,n)));
        const vec3 luma=vec3(.2126,.7152,.0722);
        float lit=min(dot(rgb,luma)/(dot(base,luma)+.05),4.0);
        float glint=b.w*b.z*a.a*.35*pow(nz,24.0);
        rgb=rgb*(1.0-a.a)+lit*(a.rgb*b.z*(.6+.4*nz)+glint);
    }
    return rgb;
}

void main() {
    if (weapon && surface==12) {
        if (restNormal.z>-.9) discard;
        vec2 q=local.xy-vec2(0,.118);
        float r=length(q);
        float dotMask=1.0-smoothstep(.00074,.00145,r);
        float arc=clamp(1.0-abs(r-.008)*2140.0,0.0,1.0)*step(.0035,abs(q.x));
        float edge=min(1.0,length(q/vec2(.055,.038)));
        vec3 right=vec3(p[0].w,0,-p[0].z);
        vec3 up=vec3(-p[3].x*p[0].z,p[3].y,-p[3].x*p[0].w);
        vec3 lens=normalize(normal+1.32*(right*q.x+up*q.y));
        vec3 room=env(reflect(-normalize(toEye),lens),1.35);
        vec3 glass=vec3(.001,.015,.023)*(.54+edge*edge);
        glass+=vec3(.041,.094,.115)*min(room,vec3(1.45))*(.22+.78*edge);
        float ink=dotMask+.38*arc+.16*exp(-r*364.0);
        // The lens adds its own reflected light over the view. Keep the
        // transmitted image visible under the red glow of the reticle.
        vec3 light=film(glass+vec3(3.1,.012,.002)*ink);
        color=vec4(light*exposure,.13+.12*edge*edge);
        return;
    }
    if (weapon && surface==1) {
        color=vec4(film(counter())*exposure,1);
        return;
    }
    vec4 pigment=texture(albedo,uv), data=texture(detail,uv);
    vec3 n=normalize(normal), view=normalize(toEye);
    vec3 a=cross(dFdy(point),n), b=cross(n,dFdx(point));
    vec3 tangent=a*dFdx(uv.x)+b*dFdy(uv.x);
    vec3 bitangent=a*dFdx(uv.y)+b*dFdy(uv.y);
    float scale=inversesqrt(max(1e-20,max(dot(tangent,tangent),dot(bitangent,bitangent))));
    vec2 slope=data.xy*2.008-1.008;
    slope*=inversesqrt(max(.06,1.0-dot(slope,slope)));
    n=normalize(n+(tangent*slope.x+bitangent*slope.y)*scale*sign(dot(b,dFdy(point))));
    float team=p[2].y;
    vec3 stripe=team>0.0 ? vec3(.009,.235,.433) : vec3(.412,.025,.008);
    vec3 base=pigment.rgb;
    if (!weapon && team!=0.0) base=mix(base,stripe*base.g/.18,max(0.0,1.0-2.0*data.a));
    float metal=max(0.0,2.0*data.a-1.0);
    float rough=clamp(pigment.a,.18,.92);
    vec3 shine,lamps;
    float paint=weapon ? 0.0 : max(0.0,1.0-2.0*data.a);
    vec3 rgb=gearLight(n,view,base,rough,metal,paint,data.b,
                       rigVisibility(normalize(normal)),response,shine,lamps);
    if(!weapon) {
        if(p[10].z<0. && point.y<deckHeight(point.xz))discard;
        rgb*=.46+.54*smoothstep(.02,.58,point.y-p[4].w);
        if(part==2 && surface==7) {
            rgb+=vec3(.012,.03,.047)*smoothstep(1.725,1.8,local.y);
            rgb+=vec3(.12,.20,.25)*env(reflect(-view,n),.68);
        }
        if(surface==4 || surface==5)rgb+=base*(surface==4?2.6:4.);
        if(team!=0.) {
            rgb+=base*.042*paint;
            if(surface==4 || surface==5)rgb=mix(rgb,stripe*3.26,.96);
            if(part==1 && restNormal.z<-.94 && local.z<-.218 &&
               digit((local.xy-vec2(0,1.294))/.023,int(abs(team))))rgb=vec3(2.45);
        }
        if(p[10].z<0.0 && (surface==4 || surface==5)) rgb=mix(rgb,vec3(.018,.024,.026),smoothstep(0.0,8.0,-1.0-p[10].z));
        if(p[10].z<0.0) rgb=damageArmor(rgb,base);
        if(p[2].w>0.) {
            vec3 toLight=vec3(.092,1.493,.87)-local;
            float side=clamp(dot(restNormal,normalize(toLight))+.14,0.,1.);
            rgb+=vec3(2.9,.92,.19)*(base+.04*(1.-metal))*side/(.27+dot(toLight,toLight)*3.);
        }
    } else {
        float flash=clamp(dot(n,vec3(p[0].z*p[3].y,p[3].x,p[0].w*p[3].y))+.19,0.,1.);
        rgb+=p[2].z*vec3(2.6,.67,.16)*flash*(base+.04*(1.0-metal))*data.b*min(1.0,2.3*response.x);
    }
    if(mirrored) {
        vec3 room=textureLod(resolvedRoom,gl_FragCoord.xy/vec2(1920,1080),0.).rgb;
        if(!linearTarget)room=4.*room*room;
        rgb=mix(room,min(rgb,vec3(traced?4.:1.48)),mirrorWeight());
    }
    rgb=film(rgb);
    if (layer==1) rgb=pow(base,vec3(.4545));
    if (layer==2) rgb=.5+.5*n;
    if (layer==3) rgb=vec3(rough);
    if (layer==4) rgb=vec3(data.b);
    if (layer==5) rgb=vec3(length(toEye)/35.0);
    if (layer==6) rgb=vec3(shine);
    if (layer==7) rgb=lamps;
    color=vec4(rgb*exposure,1);
}
#endif
