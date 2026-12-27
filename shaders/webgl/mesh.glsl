// The same direct, indirect and reflected lighting on intact gear and fragments.
uniform highp sampler3D probes, visibility;
uniform highp samplerCube environment;
uniform highp sampler2D resolvedRoom, paving;
uniform highp sampler2DArray floorColor;
uniform highp uvec4 banks;
uniform vec4 p[15];
uniform bool mirrored,linearTarget,linearOutput,traced;
in vec3 point;

// The three terms trained by gear_light.neuh, in the room's axes.
float fresnel(float x) {
    float u=1.0-clamp(x,0.0,1.0);
    return u*u*u*u*u;
}
vec3 env(vec3 d, float level) {
    vec3 light=textureLod(environment,d,level).rgb;
    return linearTarget?light:4.*light*light;
}
vec3 ggx(vec3 n, vec3 v, vec3 l, vec3 albedo, vec3 f0, float a, float weight) {
    vec3 h=(l+v)*inversesqrt(max(1e-8,dot(l+v,l+v)));
    float nl=max(0.0,dot(n,l)),nv=max(.045,dot(n,v)),nh=max(0.0,dot(n,h));
    float a2=a*a,d=nh*nh*(a2-1.0)+1.0;
    float k=(a+2.0*sqrt(a)+1.0)*.125;
    float visible=.25/((nl*(1.0-k)+k)*(nv*(1.0-k)+k));
    vec3 f=mix(f0,vec3(1),fresnel(dot(h,v)));
    return nl*.31831*((1.0-f)*albedo+weight*f*visible*a2/(d*d));
}

vec3 gearLight(vec3 n, vec3 v, vec3 base, float rough, float metal, float paint, float ao,
               float lit, vec3 response, out vec3 shine, out vec3 lamps) {
    vec3 uvw=(point.xzy+vec3(18,21,0))/vec3(36,42,5.4);
    uvw.z=.5*(clamp(uvw.z,.5/24.0,1.0-.5/24.0)+p[2].x);
    vec4 grid=poweredProbe(texture(probes,uvw),uvw,point,banks);
    vec3 bounce=grid.rgb*mix(.82,2.38,grid.a);
    vec3 r=reflect(-v,n);
    float rim=fresnel(dot(n,v)),polish=clamp((.80-rough)*2.5,0.0,1.0);
    vec3 diffuse=base*(1.0-metal),f0=mix(vec3(.04),base,metal);
    vec3 f=mix(f0,max(f0,vec3(1.0-rough)),rim);
    vec3 delta=point-vec3(p[0].x,1.5+p[4].z,p[0].y);
    float nearby=1.-smoothstep(4.,49.,dot(delta,delta));
    vec3 fill=min(env(n,4.35),vec3(.6))*nearby;
    vec3 indirect=diffuse*(.03+2.8*bounce+1.65*fill);
    vec4 reflected=textureLod(environment,r,.65+4.8*rough*rough);
    if(!linearTarget)reflected=vec4(4.*reflected.rgb*reflected.rgb,reflected.a*64.);
    vec3 tangent=delta-r*dot(r,delta);
    vec3 coatRay=r+tangent*(nearby/max(reflected.a,1.5+length(tangent)));
    shine=f*(.01+reflected.rgb*(1.8+1.4*polish)+bounce);
    float coat=polish*(.48+.52*min(paint+metal,1.0))*(.055+.945*rim);
    indirect*=1.0-coat;
    shine=mix(shine,env(coatRay,.5+1.6*rough)*3.0,coat)+fill*(.065+.58*rim)*(1.0-metal);

    vec4 vis=texture(visibility,uvw);
    ivec2 cell=ivec2(floor(point.xz/vec2(5,6)-vec2(.5,0)));
    float gloss=rough*(1.0-.21*polish),a=gloss*gloss;
    vec2 follow=r.xy/(dot(r.xy,r.xy)+.2*rough*rough);
    lamps=vec3(0);
    for(int j=0;j<4;j++){
        ivec2 ix=cell+ivec2(j%2,j/2);
        vec2 c=vec2(ix)*vec2(5,6)+vec2(2.5,0);
        vec3 d=vec3(c.x,5.26,c.y)-point;
        float energy=bankEnergy(d.xz,ix,vis,banks);
        if(energy<=0.0 || dot(n,d)+1.34*abs(n.z)<=0.0) continue;
        float inv=inversesqrt(.45+dot(d,d));
        d.z+=clamp(dot(d.xy,follow)*r.z-d.z,-1.34,1.34);
        vec3 brdf=ggx(n,v,normalize(d),diffuse,f0,min(1.0,a+.15*inv),a/(a+.66*inv));
        lamps+=lampColor(c)*brdf*(.9*39.0*energy*inv*inv*inv*d.y);
    }
    lamps*=.23+.77*lit;
    return (indirect*response.x+shine*response.y+lamps*response.z)*(ao*(.79+.21*lit));
}
vec3 film(vec3 rgb) {
    if(linearOutput)return rgb;
    vec2 q=gl_FragCoord.xy/vec2(960,540)-1.0;
    rgb*=1.03-.12*dot(q,q);
    return pow(clamp(rgb*(2.51*rgb+.03)/(rgb*(2.43*rgb+.59)+.14),0.0,1.0),vec3(.454545));
}

// Trace the segment above the polished slab. The depth buffer already
// rejects occluders on the first segment, between the camera and the floor.
float mirrorWeight() {
    vec2 screen=gl_FragCoord.xy/vec2(1920,1080);
    if(texelFetch(resolvedRoom,ivec2(screen*vec2(textureSize(resolvedRoom,0))),0).a<.5)discard;
    vec3 cam=vec3(p[0].x,1.5+p[4].z,p[0].y);
    vec3 ray=point*vec3(1,-1,1)-cam;
    vec3 spot=cam-ray*(cam.y/ray.y);
    if(deckHeight(spot.xz)>.001 || occluded(spot,point-spot))discard;
    float dist=length(spot-cam),cosine=-normalize(ray).y;
    float finish=textureLod(paving,spot.xz*.305,log2(max(.74,dist*.71))).a;
    bool paintFloor=spot.x< -6. && abs(spot.z)<12.;
    float footprint=dist*1.52/float(textureSize(resolvedRoom,0).x)*inversesqrt(max(.12,cosine));
    float lod=log2(max(1.,footprint*float(textureSize(floorColor,0).x)/(paintFloor?2.5:3.)));
    float roughness=textureLod(floorColor,slabUV(spot.xz,paintFloor),lod).a;
    float finishAtPixel=clamp(finish-abrasion(roughness,paintFloor),0.,1.);
    if(traced)return floorSheen(finishAtPixel,cosine);
    float wet=smoothstep(.39,.62,finishAtPixel);
    return (.019+.17*pow(clamp(1.-cosine,0.,1.),3.))*(.42+wet*1.17);
}
