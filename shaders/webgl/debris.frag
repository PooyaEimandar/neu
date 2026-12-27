#version 300 es
// Match debris.metal's premultiplied coverage and material response.
flat in vec3 pieceNormal,tint;
flat in vec2 extent;
flat in float style;
in vec2 uv;
in vec2 tile;
flat in vec4 relief;
uniform highp sampler2DArray colors,details;
uniform highp sampler2D noiseMap;
uniform float exposure;
out vec4 color;

void main(){
    if(style<0.) {
        vec2 a=1.-smoothstep(.62,1.,abs(uv));
        color=vec4(0,0,0,tint.x*a.x*a.y);
        return;
    }
    vec3 camera=vec3(p[0].x,1.5+p[4].z,p[0].y);
    if(mirrored)camera.y=-camera.y;
    vec3 v=normalize(camera-point);
    vec3 n=faceforward(pieceNormal,-v,pieceNormal);
    vec2 lip=extent*(1.-abs(uv));
    float edge=min(lip.x,lip.y);
    vec4 wear=texture(noiseMap,uv*extent*1.4);
    float exposed=(1.-smoothstep(.001,.009,edge))*(.21+.68*wear.r);
    vec3 base=tint;
    float metal=0.,rough=.4,ao=1.,opacity=1.;
    vec3 response=vec3(1.);
    if(style==2. && abs(uv.x)<.51)base*=1.44;
    if(style==0.)base=mix(base,vec3(.121,.127,.13),.5);
    if(style==1.)base=.4*base+.012;
    base=mix(base,vec3(.228,.246,.24),exposed);
    if(relief.w!=0.) {
        vec3 at=vec3(tile,abs(relief.w));
        float footprint=length(camera-point)*(1.52/float(textureSize(resolvedRoom,0).x))
                        *inversesqrt(max(.12,abs(dot(n,v))))/2.56;
        vec4 pigment=textureLod(colors,at,log2(max(1.,footprint*float(textureSize(colors,0).x))));
        vec4 data=textureLod(details,at,log2(max(1.,footprint*float(textureSize(details,0).x))));
        vec2 slope=data.rg*2.-1.;
        slope*=inversesqrt(max(.16,1.-dot(slope,slope)));
        vec3 up=cross(pieceNormal,relief.xyz)*sign(relief.w);
        n=normalize(n+relief.xyz*slope.x+up*slope.y);
        float other=clamp(2.*data.a,0.,1.);
        vec3 paint=min(pigment.rgb,(1.-other)*mix(pigment.rgb,vec3(.125),min(1.,8.*other)));
        base=mix(pigment.rgb-paint+8.*tint*paint,vec3(.228,.246,.24),exposed);
        metal=max(clamp(2.*data.a-1.,0.,1.),.8*exposed);
        rough=clamp(pigment.a,.2,.9);
        ao=.72*data.b;
        response.xy=vec2(mix(.58,1.,smoothstep(.15,.7,point.y)));
    }else if(style>=11.) {
        if(style==12.) {
            float burn=smoothstep(-.97,-.36,uv.y+.06*sin(uv.x*18.));
            base*=mix(.18,1.,burn)*(.84+.31*uv.x+.32*wear.b);
        }
        rough=.35;
        metal=.81;
    }else if(style==9.) {
        float ridges=smoothstep(.22,.47,abs(fract(uv.y*5.+.5)-.5));
        base=tint*(.48+.23*ridges+.25*step(.84,abs(uv.y)));
        rough=.42;
    }else if(style==10.) {
        float broken=1.-smoothstep(.0002,.0012,edge);
        base=tint+vec3(.16,.21,.24)*(broken*step(tint.y,.06));
        rough=tint.y<.06?.12:.55;
    }else if(style==8.) {
        float rim=1.-smoothstep(.0001,.0016,edge);
        base=tint*(.68+.45*rim);
        rough=.3;
        opacity=clamp(.56+.38*pow(max(0.,1.-abs(dot(n,v))),3.)+.3*rim,0.,1.);
    }else {
        base*=.68+.54*wear.b;
        ao=.68;
        metal=.8*exposed;
        rough=clamp((style==2.?.64:.4)+.3*(.5-wear.a)-.15*exposed,.2,.85);
    }
    vec3 shine,lamps;
    vec3 rgb=gearLight(n,v,base,rough,metal,0.,ao,1.,response,shine,lamps);
    if(mirrored){
        rgb=min(rgb,vec3(traced?4.:1.48));
        opacity*=mirrorWeight();
    }
    color=vec4(film(rgb)*exposure*opacity,style==9.?.94*opacity:opacity);
}
