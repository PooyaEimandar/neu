// Frontline test bays. All dimensions and pattern frequencies are in world metres.
// Decorative parts sit on the solid walls or above the traversable clearance.
inline float grid(float x){return abs(fract(x+.5f)-.5f);}
enum Fixture { Jamb=9, Header, Light, Beam, Service, Pipe, Cabinet, Rail, Sconce, Stop };
inline void conduit(Ray r,thread Hit &h,float2 center,float radius) {
    float2 q=center-r.o.xy;
    float a=dot(r.d.xy,r.d.xy),b=dot(q,r.d.xy);
    float disc=b*b-a*(dot(q,q)-radius*radius);
    if(disc>0 && b>0) {
        float t=(b-sqrt(disc))/max(a,.000001f);
        if(t>0 && t<h.t) h={t,float3((r.o.xy+t*r.d.xy-center)/radius,0),Pipe};
    }
}
inline float4 paving(texture2d<float> map,float2 coord,float distance) {
    constexpr sampler tile(filter::linear,mip_filter::linear,address::repeat);
    return map.sample(tile,coord*.305f,level(log2(max(.74f,distance*.71f))));
}
inline float sheen(float4 surface,float cosine) {
    float wet=smoothstep(.39f,.62f,surface.a);
    return (.019f+.17f*powr(saturate(1-cosine),3.f))*(.42f+wet*1.17f);
}

// The traced reflection includes light strips and actors in HDR. Worn
// concrete scatters the reflection, sealed patches retain the grazing lobe.
// All three draws (ground, fighters and debris) use the same footprint.
inline float radianceSheen(float4 surface,float cosine) {
    float sealed=smoothstep(.32f,.66f,surface.a);
    float fresnel=.04f+.96f*powr(saturate(1.f-cosine),5.f);
    return fresnel*mix(.18f,.88f,sealed);
}

// Rounded industrial stencil, viewed upright from either end of the arena.
inline float bayNumberDistance(float2 q,bool two) {
    float2 a=abs(q+float2(.345f,0));
    float ring=length(max(a-float2(.066f,.265f),0.f));
    float zero=max(abs(ring-.156f)-.081f,.016f-a.x);
    q.x-=.335f;
    float box=max(abs(q.y)-.50f,abs(q.x)-.278f);
    float digit;
    if(!two) {
        float flag=max(max(q.x,-.21f-q.x),max(.17f-q.y,abs(q.y-.436f-.95f*q.x)-.101f));
        digit=min(abs(q.x-.03f)-.09f,flag);
    } else {
        float cap=length(max(float2(abs(q.x)-.023f,abs(q.y-.243f)),0.f));
        float arc=max(abs(cap-.172f)-.081f,min(.243f-q.y,max(.075f-q.x,.155f-q.y)));
        float2 from=q-float2(.174f,.156f),line=float2(-.366f,-.497f);
        float diagonal=length(from-line*saturate(dot(from,line)/dot(line,line)))-.084f;
        digit=min(arc,min(diagonal,q.y+.338f));
    }
    return min(zero,max(box,digit));
}
inline bool bayNumber(float2 q,bool two) {
    return bayNumberDistance(q,two)<0;
}
inline float arrowDistance(float2 q) {
    float2 a=abs(q);
    return min(max(a.x-.36f,a.y-.054f),max(a.y-.238f,abs(q.x+a.y-.32f)-.085f));
}
inline bool arrow(float2 q) {
    return arrowDistance(q)<0;
}
struct Surface {
    int mat;
    float3 tint,emission;
    float ao,rough;
    float2 tilt;
    float metallic;
};
inline void coat(thread Surface &s,float3 color,float coverage) {
    s.tint=mix(s.tint,color,saturate(coverage));
}
inline Surface finishAt(Hit h,float3 x,float4 tex,float streak,float wear,constant float4 *p) {
    Surface s={4,float3(1.34f,1.12f,.87f),float3(0),1,.7f,float2(0),0};
    float a=abs(x.x),z=abs(x.z),y=x.y;
    bool side=abs(h.n.x)>.5f, warm=x.z>0;
    float along=side?x.z:x.x;
    float2 uv=float2(along,y);
    float3 paint=warm?float3(1.97f,.325f,.06f):float3(.056f,.52f,.665f);
    float3 ivory=float3(2.7f,2.25f,1.78f),yellow=float3(2.71f,1.18f,.071f);
    float intact=smoothstep(.17f,.38f,wear);
    float dark=1;
    if(h.id==1) {
        s.tint=float3(.486f,.43f,.366f);
        s.rough=.55f-.28f*smoothstep(.39f,.62f,tex.a);
        float2 joint=float2(grid(x.x*.5f+.5f),grid(x.z*.5f))*2;
        float seam=min(joint.x,joint.y);
        dark*=.38f+.62f*smoothstep(.002f,.012f,seam);
        s.tilt+=float2(.16f)*(1-smoothstep(.003f,.014f,joint));
        dark*=.78f+.3f*hash21(floor(float2(x.x+1,x.z)*.5f));
        float fade=smoothstep(.26f,.53f,wear);
        if(abs(a-1.35f)<.044f || (abs(a-1.195f)<.027f && grid(z*1.8f)<.23f))
            coat(s,ivory,fade*.88f);
        if(abs(z-.53f)<.037f || (z<.48f && a<1.36f && grid((a-z)*2.25f)<.24f))
            coat(s,yellow,fade*.84f);
        if(abs(z-3.14f)<.068f && a>1.30f)coat(s,paint,fade);
        if(abs(a-4.41f)<.14f || z<.096f) {
            float d=z<.096f?z:abs(a-4.41f);
            float u=z<.096f?x.x:x.z;
            s.mat=0;s.tint=float3(.78f);s.rough=.29f;
            if(d<.071f && grid(u*16)<.31f)dark*=.09f;
            if(d>.076f && d<.091f)dark*=1.84f;
        }
        // Damp marks gather along the drains and along the shutter channel.
        float band=min(abs(a-4.41f),z);
        dark*=.78f+.22f*smoothstep(.10f,.47f,band+.46f*(tex.a-.5f));
        float edge=min(5-a,7-z);
        for(int j=0;j<5;j++){
            if(j==4 && p[2].x>0)continue;
            float4 b=p[4+j];
            edge=min(edge,length(max(max(b.xy-x.xz,x.xz-b.zw),0.f)));
        }
        s.ao=.145f+.855f*smoothstep(0.f,.69f,edge);
        dark*=.7f+.3f*smoothstep(.02f,.32f,edge+.16f*(wear-.5f));
    } else if(h.id==2) {
        float beam=min(grid(x.x*1.5f),grid(x.z*.66f));
        s.mat=0;
        s.tint=float3(1.4f,1.18f,.94f);
        if(beam<.041f)dark*=.16f;
        else if(beam<.061f)dark*=2;
        if(a<.63f || abs(a-3.5f)<.45f)dark*=.38f;
    } else if(h.id>=3 && h.id<=7) {
        // Board-formed wall panels with tie holes, grime streaks, high
        // visibility paint and chipped corner guards on the barricades.
        float2 tile=float2(1.67f,1.18f);
        float2 t=uv/tile+float2(.5f,0);
        float2 edge=abs(fract(t+.0016f*(tex.b-.5f))-.5f)*tile;
        float2 joints=tile*.5f-edge;
        float d=min(joints.x,joints.y);
        float hole=length(edge-float2(.590f,.384f));
        float panel=hash21(floor(t));
        dark*=.79f+.34f*panel;
        dark*=1.f+.73f*(streak-.5f);
        dark*=.39f+.61f*smoothstep(.001f,.011f,d);
        dark*=1+.19f*(1-smoothstep(.01f,.027f,d));
        s.tilt+=.225f*(1-smoothstep(.001f,.012f,joints));
        if(hole<.026f)dark*=hole<.014f?.13f:(hole<.018f?1.44f:.69f);
        float chip=tex.b-.5f;
        float line=1.225f+.018f*chip;
        if(y<line || abs(y-line-.112f)<.031f) coat(s,paint,intact);
        if(h.id==3) {
            if(!side) {
                float2 q=float2(x.x*sign(x.z),y-1.85f);
                if(abs(q.x)<1.48f) coat(s,paint,.94f*intact);
                if(bayNumber(q/1.56f,warm))coat(s,ivory,intact);
                if(arrow(float2(abs(q.x)-2.34f,q.y)))coat(s,paint,intact);
                if(abs(abs(q.x)-1.615f)<.032f)coat(s,paint,intact);
            } else {
                float u=z-3.54f;
                if(x.x*x.z<0 && bayNumber(float2(u,y-1.98f)/.876f,warm))coat(s,paint,intact);
                if(arrow(float2(1.89f-z,y-1.99f)*1.35f))coat(s,paint,intact);
                if(abs(y-2.72f)<.026f || abs(y-2.6f)<.014f)dark*=.18f;
                if(abs(y-2.684f)<.02f)s.tilt.y=sin((y-2.684f)*77);
                if(grid(z*.588f)<.012f && abs(y-2.66f)<.144f)dark*=.2f;
            }
        } else if(h.id<6) {
            if(arrow(float2(2.88f-a,y-1.94f)))coat(s,paint,intact);
            float2 control=float2(a-2.06f,y-1.53f);
            if(abs(control.x)<.018f && y>1.74f) {
                dark*=.23f;
                s.tilt.x=control.x*36.f;
                if(grid(y*1.55f)<.021f)dark*=3.f;
            }
            if(all(abs(control)<float2(.129f,.215f))){
                s.mat=0;
                s.tint=float3(.42f);
                float inset=max(abs(control.x)-.106f,abs(control.y)-.194f);
                if(inset>0)dark*=inset<.008f?.16f:1.71f;
                if(abs(control.x)<.082f && abs(control.y-.115f)<.033f)
                    s.emission=p[2].x>0?float3(.04f,2,1.18f):float3(3,.16f,.013f);
                if(abs(control.x)<.071f && abs(control.y+.046f)<.081f){
                    dark*=grid(control.x*22)<.34f && grid((control.y+.046f)*25)<.32f?3.12f:.16f;
                }
                if(abs(control.y+.163f)<.008f && abs(control.x)<.071f) s.tint=yellow;
            }
        } else {
            float offset=abs(a-2.375f);
            if(y<2.934f)coat(s,paint*.8f,intact);
            if(side || offset>1.062f){
                s.mat=0;s.tint=float3(.75f,.66f,.57f);s.rough=.38f;
                float rim=side?abs(z-1.975f):offset-1;
                if(rim>.195f || (side && rim<.056f))dark*=.19f;
                if(rim>.142f && rim<.168f)dark*=3;
                if(y>.27f && y<1.36f && grid((y+along)*2.63f)<.243f)
                    coat(s,yellow*2, intact);
                if(abs(y-2.43f)<.19f && grid(y*11)<.37f)dark*=.27f;
            }else if(bayNumber(float2(-h.n.z*(along-sign(x.z)*2.375f),y-2.17f)/1.14f,warm))
                coat(s,ivory,intact);
        }
        if(y<.176f){s.mat=2;s.tint=float3(1);if(y>.15f)dark*=3;}
        s.ao=(.22f+.78f*smoothstep(0.f,.68f,min(y,3.7f-y)))*(.75f+.25f*smoothstep(.06f,.44f,z));
        dark*=.62f+.38f*smoothstep(.04f,.94f,y+.71f*(streak-.5f));
        if(h.id==3) {
            float corner=side?min(z,7-z):5-a;
            s.ao*=.47f+.53f*smoothstep(.02f,.66f,corner);
            if(side)s.ao*=1-.49f*exp(-abs(y-2.79f)*6);
        }
    } else if(h.id==8) {
        float blade=fract(y*5.85f);
        s.mat=4;s.tint=float3(.513f,.47f,.409f);s.rough=.31f;
        if(blade<.077f)dark*=.074f;
        s.tilt.y=blade<.196f?.37f:blade>.86f?-.49f:.025f;
        if(a>1.29f || y<.146f)dark*=.14f;
        if(abs(y-.352f)<.124f && grid((a-y)*2.3f)<.238f)coat(s,yellow,intact);
        if(abs(y-1.58f)<.395f && a<.405f){
            coat(s,float3(1.64f,.086f,.026f),intact);
            if(abs(y-1.58f)<.057f && a<.26f)coat(s,ivory,intact);
        }
        s.ao=.14f+.86f*smoothstep(0.f,.37f,min(min(y,2.75f-y),1.5f-a));
    } else if(h.id==Jamb || h.id==Header || h.id==Stop) {
        s.mat=0;s.tint=float3(1.19f,1.03f,.94f);s.rough=.29f;
        float u=h.id==Header?y-2.75f:side?z:a-1.50f;
        float v=h.id==Header?x.x:y;
        if(u<.045f || abs(u-.257f)<.016f || u>.55f)dark*=.20f;
        if(abs(u-.072f)<.018f || abs(u-.30f)<.013f) {
            dark*=2.46f;
            s.tilt=float2(sin(u*117.f),.35f);
        }
        if(length(float2(u-.147f,grid(v*1.68f)*.595f))<.028f)dark*=.12f;
        if(h.id==Header && abs(y-2.913f)<.055f && a<1.28f){
            dark*=.21f;
            if(a<.67f && abs(y-2.91f)<.027f && grid(x.x*3.8f)>.018f)
                s.emission=p[2].x>0?float3(.61f,2.51f,2.55f):float3(4,.14f,.008f);
        }
        if(h.id==Header && abs(y-3.159f)<.116f && grid(x.x*9)<.35f)dark*=.16f;
        if(h.id==Stop){
            if(grid((y+a*.77f)*2.86f)<.25f)coat(s,yellow*2.f,intact);
            if(y<.11f || y>.715f)dark*=.15f;
        }
    } else if(h.id==Cabinet) {
        float u=side?along-sign(x.x)*3.61f:along-sign(x.z)*2.375f;
        // Project onto the viewer's right axis on both X and Z facing doors.
        float printed=u*sign(h.n.x-h.n.z);
        float w=side?.68f:1.01f;
        float v=side?(y-.76f)*1.97f:y-.3f;
        s.mat=0;s.rough=.36f;s.tint=float3(1.2f,1.03f,.89f);
        float lip=min(w-abs(u),min(v,3.12f-v));
        if(lip<.043f || abs(lip-.13f)<.008f || abs(v-2.051f)<.009f)dark*=.12f;
        if(abs(lip-.083f)<.016f)s.tilt.x=sign(u)*.45f;
        if(lip>.13f)dark*=.56f+.44f*smoothstep(.13f,.25f,lip);
        float recess=min(w-.185f-abs(u),min(v-.315f,1.886f-v));
        if(recess>-.015f){
            float fin=fract(v*12);
            float chamfer=smoothstep(.17f,.91f,fin);
            dark*=fin<.26f?.056f:fin>.94f?.25f:mix(.19f,1.21f,chamfer);
            s.tilt.y=fin>.80f?.49f:-.26f;
            if(fin>.78f && fin<.89f)dark*=1.69f;
            if(abs(u)<.021f) {
                dark=.48f+.27f*sign(u);
                s.tilt.y=0;
            }
            if(abs(u)<.045f)dark*=.64f;
            s.ao*=.14f+.86f*smoothstep(.0f,.104f,recess);
        }
        if(v>2.12f && lip>.136f) {
            s.mat=4;s.tint=paint*.73f;
            if(bayNumber(float2(printed,v-2.548f)/.623f,warm))coat(s,ivory,intact);
        }
        float screw=length(float2(w-abs(u)-.087f,grid(v*1.62f)*.62f));
        if(screw<.022f)dark*=screw<.009f?.05f:screw<.016f?1.81f:.19f;
        if(abs(v-.208f)<.02f && abs(u)<w-.33f)dark*=.22f;
        // Recessed inspection plate, punched serial bars and warning triangle.
        float2 plate=float2(-printed-w+.416f,v-1.961f);
        if(abs(plate.x)<.189f && abs(plate.y)<.054f) {
            dark=.26f;
            if(plate.x<-.066f) {
                if(abs(plate.x+.124f)<(.045f-plate.y)*.58f && plate.y>-.039f){
                    dark=1.62f;s.tint=yellow;
                    if(abs(plate.x+.124f)<.005f && abs(plate.y+.006f)<.023f)dark=.14f;
                }
            } else if(plate.x<.154f && abs(plate.y)<.031f) {
                if(plate.y>.006f || hash21(float2(floor(plate.x*119),8))<.51f)dark=2.2f;
            }
        }
    } else {
        s.mat=0;s.rough=.33f;s.tint=float3(1.17f,1.06f,.92f);
        if(h.id==Light) {
            float u=abs(a-1.64f),v=abs(z-(z<2?1.01f:4.84f));
            if(h.n.y<-.5f && u<.183f && v<(z<2?.488f:.957f)) {
                float split=abs(u-.086f);
                float power=watts(float3(x.x,y,x.z));
                if(split<.061f)s.emission=lampColor(x.z)*(.5f+power*.58f);
                if(grid(x.z*4.3f)<.029f)s.emission*=.21f;
            }
        } else if(h.id==Sconce) {
            if(h.n.y<-.5f || (a<.81f && y<3.031f && abs(h.n.z)>.5f))
                s.emission=lampColor(x.z)*3.8f;
        } else if(h.id==Pipe) {
            s.mat=5;
            s.tint=a>.363f?float3(.47f,.442f,.411f):float3(.65f,.061f,.025f);
            if(grid(z*.667f)<.029f) {s.mat=0;s.tint=float3(.46f);}
        } else if(h.id==Beam) {
            if(y<3.333f || y>3.623f)dark*=2.5f;
            if(grid(x.x*.5f)<.021f)dark*=.26f;
        } else if(h.id==Service) {
            if(grid(z*.677f)<.015f)dark*=.19f;
            if(grid(z*.677f)<.008f)dark*=11;
            if(grid(z*8)<.23f && a>4.7f)dark*=.32f;
        } else if(h.id==Rail && (grid(z*.58f)<.046f || abs(y-.427f)<.032f))dark*=.32f;
    }
    s.tint*=dark*max(.17f,1+(tex.b-.5f)*(s.mat==4?1.21f:.55f));
    return s;
}

// Decode the material network back into scene light before adding fixture
// highlights and reflections. Keep one display transform after the MSAA pass.
inline float3 linearNFL(constant half4 *weights,int mat,float fill,float diffuse,float spec) {
    float3 rgb=radiance(weights,mat,float4(fill,diffuse,0,0),float4(spec,0,0,0));
    float3 v=pow(min(rgb,.97f),float3(2.2f));
    float3 a=2.51f-2.43f*v,b=.03f-.59f*v;
    return (sqrt(b*b+.56f*a*v)-b)/max(.001f,2.f*a);
}
// Geometry and incident light are common to both world renderers. Only the
// Hybrid path (also the offline teacher) evaluates linearNFL and shade().
struct BayLight {
    Surface surface;
    float3 normal, indirect, lamp, accents;
    float distance, diffuse, spec, rim;
};
inline float3 irradiance(BayLight l) {
    return l.indirect*1.34f+l.lamp*l.diffuse+float3(.022f,.027f,.034f);
}
// The rest of what a surface sends to the eye, on the light it scatters.
inline float3 finishShade(BayLight l,float3 result) {
    Surface s=l.surface;
    result+=l.lamp*(l.spec*.026f+(.011f+.047f*l.diffuse/.81f)*l.rim)*(1-s.rough);
    result+=l.accents;
    result=result*s.ao+s.emission;
    return mix(result,float3(.144f,.166f,.19f),.006f*l.distance);
}
// Without a network: each material scatters the share of the light that the
// network gives it on average, whatever the light is.
inline float3 shadePlain(BayLight l) {
    constexpr float3 share[]={float3(.128f,.150f,.195f),float3(.716f,.762f,.808f),
        float3(.041f,.045f,.061f),float3(.085f,.101f,.143f),float3(.282f,.310f,.362f),
        float3(.432f,.502f,.556f),float3(.045f,.727f,.977f),float3(1.028f,.197f,.041f)};
    return finishShade(l,share[l.surface.mat]*l.surface.tint*irradiance(l));
}
inline float3 shade(BayLight l,constant half4 *weights) {
    Surface s=l.surface;
    float ambient=dot(l.indirect,float3(.26f,.58f,.16f));
    float3 linear=linearNFL(weights,s.mat,.12f+ambient*2.8f,l.diffuse,l.spec*.048f);
    float3 estimated=float3(.20f,.245f,.34f)*(.12f+ambient*2.8f)+
                     min(1.f,l.diffuse)*float3(.94f,.96f,1.f);
    return finishShade(l,linear*s.tint*irradiance(l)/max(.05f,estimated));
}
template<bool neural>
inline float3 shade(BayLight l,constant half4 *weights) {
    return neural?shade(l,weights):shadePlain(l);
}
inline Ray bayRay(uint i,constant float4 *p,float2 offset=float2(0)) {
    float2 uv=(float2(i%NEU_WORLD_W,i/NEU_WORLD_W)+.5f+offset)/float2(NEU_WORLD_W2,NEU_WORLD_H2)-1;
    float zoom=1.f-.24f*smoothstep(0.f,1.f,p[9].y);
    float3 screen=normalize(float3(uv.x*.76f*zoom,-uv.y*.4275f*zoom,1));
    float3 cam=float3(p[0].x,1.5f+cameraFloor(p),p[0].y);
    float s=p[0].z,c=p[0].w, sp=p[3].x,cp=p[3].y;
    float f=screen.z*cp-screen.y*sp;
    Ray r=ray(cam,float3(f*s+screen.x*c,screen.y*cp+screen.z*sp,f*c-screen.x*s));
    return r;
}
inline Ray floorRay(Ray r,Hit h,float4 tex,texture2d<float> map) {
    float3 point=r.o+h.t*r.d;
    float3 d=reflect(r.d,h.n);
    float4 low=paving(map,point.xz*.46f,6.f*h.t);
    d.xz+=.042f*(low.rg-.5f)+.031f*(tex.rg-.5f);
    return ray(point+float3(0,.002f,0),normalize(d));
}
