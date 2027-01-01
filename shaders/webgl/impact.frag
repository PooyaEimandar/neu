#version 300 es
uniform highp sampler2DArray markColor,markSurface;
uniform highp sampler3D probes;
uniform highp uvec4 banks;
uniform vec4 p[15];
in vec2 uv;
flat in vec4 tile;
flat in vec3 style;
flat in vec3 origin,markNormal;
in vec3 fromCenter;
flat in float age;
flat in vec3 ring[4];
in float rangeToEye;
uniform highp sampler2D world,depthMap;
uniform bool linearTarget;
uniform vec2 frame;
out vec4 color;

// The arena stores forward depth, while fire.metal compares ray distances.
float distanceAt(ivec2 px,vec2 field) {
    vec2 plane=((vec2(px)+.5)/vec2(textureSize(depthMap,0))*2.-1.)*field;
    return .045*sqrt(1.+dot(plane,plane))/max(.00001,1.-texelFetch(depthMap,px,0).r);
}

void main(){
    int kind=int(style.x);
    vec2 field=vec2(.76,.4275)*(1.-.24*smoothstep(0.,1.,p[9].y));
    ivec2 size=textureSize(depthMap,0);
    float depth=distanceAt(ivec2(gl_FragCoord.xy/frame*vec2(size)),field);
    if(rangeToEye>depth+.016+.003*depth)discard;
    if(kind==4 || kind==7) {
        if(depth>rangeToEye+.14+.02*depth)discard;
        uint code=uint(tile.z);
        float flip=(code&256u)!=0u?-1.0:1.0;
        vec2 dir=tile.xy;
        vec2 st=vec2(dot(uv,dir),flip*(uv.y*dir.x-uv.x*dir.y));
        if(max(abs(st.x),abs(st.y))>1.0) discard;
        vec3 at=vec3(.5+.5*st.x,.5-.5*st.y,float(code&255u));
        vec4 a=texture(markColor,at), b=texture(markSurface,at);
        if(a.a<.001) discard;
        vec2 n=b.xy*2.0-1.0;
        n=n.x*dir+n.y*flip*vec2(-dir.y,dir.x);
        vec3 normal=vec3(n,sqrt(max(0.0,1.0-dot(n,n))));
        vec3 l=normalize(vec3(0,.75*tile.w,1.0-.34*tile.w));
        float shade=b.z*(.55+.45*max(0.0,dot(normal,l))/l.z);
        float glint=b.w*b.z*1.6*pow(max(0.0,dot(normal,normalize(l+vec3(0,0,1)))),24.0);
        float sum=0.,seen=0.;
        for(int k=0;k<4;k++){
            if(ring[k].z<.05)continue;
            vec2 st=ring[k].xy/(field*ring[k].z)*.5+.5;
            if(any(lessThan(st,vec2(0))) || any(greaterThanEqual(st,vec2(1))))continue;
            ivec2 px=ivec2(st*vec2(size));
            float expected=length(ring[k]);
            if(abs(distanceAt(px,field)-expected)>.04+.02*expected)continue;
            vec3 rgb=texelFetch(world,px,0).rgb;
            sum+=dot(linearTarget?rgb:4.*rgb*rgb,vec3(.2126,.7152,.0722));
            seen+=1.;
        }
        vec3 grid=(origin.xzy+vec3(18,21,0))/vec3(36,42,5.4);
        grid.z=.5*(clamp(grid.z,.5/24.0,1.0-.5/24.0)+p[2].x);
        float wall=seen>0. ? sum/seen : -1.;
        float light;
        if(wall>=0.)light=wall/(kind==7 ? .0485 : .309);
        else {
            vec4 probe=texture(probes,grid);
            vec3 live=poweredProbe(probe,grid,origin,banks).rgb;
            const vec3 luma=vec3(.2126,.7152,.0722);
            float lit=dot(probe.rgb,luma);
            light=.55*(lit>1e-4 ? clamp(dot(live,luma)/lit,0.,1.) : 1.);
        }
        // The spherical cut and glancing-angle self shadow use the
        // simulation's radius and depth, including repeated strikes.
        vec3 paint=shade*a.rgb/a.a+glint;
        float phi=atan(uv.y,uv.x);
        float notch=.12+.057*sin(phi*7.0)+.024*sin(phi*23.0)+.041*cos(phi*11.0);
        float radius=style.y*(1.0-notch*(kind==7?.41:1.0)),cutDepth=style.z;
        if(cutDepth>0.0 && dot(fromCenter,fromCenter)<radius*radius) {
            vec3 camera=vec3(p[0].x,1.5+p[4].z,p[0].y);
            vec3 d=normalize(origin+fromCenter-camera);
            float R=.5*(radius*radius/cutDepth+cutDepth);
            vec3 center=markNormal*(R-cutDepth)-fromCenter;
            float t=dot(center,d);
            float travel=t+sqrt(max(0.0,t*t+R*R-dot(center,center)));
            vec3 cut=(center-travel*d)/R;
            float exposed=clamp(1.0+travel*dot(markNormal,d)/cutDepth,0.0,1.0);
            paint*=.25+.75*exposed;
            paint+=max(0.0,cut.y)*vec3(.16,.14,.12)*exposed;
            a.a=1.0;
        }
        color=particleOutput(vec4(light*paint*a.a,a.a));
        return;
    }
    // Soften dust where it meets geometry. Keep hard fragments crisp.
    float fade=kind==12 ? smoothstep(-.006,.068,depth-rangeToEye) : 1.;
    if(kind==8)fade=smoothstep(-.016-.003*depth,.019,depth-rangeToEye);
    color=particleOutput(particle(uv,style,age)*fade);
}
