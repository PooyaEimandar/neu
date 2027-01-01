// Wall and gantry lettering in local paint coordinates. The instrument
// readouts have a separate bitmap font. Negative distance is inside ink.
float signBox(vec2 q,vec2 halfSize) {
    vec2 d=abs(q)-halfSize;
    return min(max(d.x,d.y),0.)+length(max(d,vec2(0.)));
}

float signLetter(vec2 q,int c) {
    float x=q.x,y=q.y;
    vec2 a=abs(q);
    float left=signBox(q+vec2(1.48,0),vec2(.52,3));
    float top=signBox(q-vec2(0,2.5),vec2(2,.5));
    float foot=signBox(q+vec2(0,2.5),vec2(2,.5));
    float mid=signBox(q,vec2(2,.5));
    float uprights=signBox(vec2(a.x-1.48,y),vec2(.52,3));
    float oval=abs(signBox(q,vec2(.42,1.44))-1.06)-.52;
    switch(c) {
        case 79: return oval;
        case 67: return max(oval,min(x,a.y-1.11));
        case 71: return min(max(oval,min(x,1.10-abs(y-1.11))),
                            signBox(q-vec2(1,-.43),vec2(1,.48)));
        case 85: return max(abs(signBox(vec2(x,min(y,0.)),vec2(.42,1.44))-1.06)-.52,y-3.);
        case 83: {
            float upper=abs(signBox(q-vec2(0,1.25),vec2(.53,.29))-.96)-.5;
            float lower=abs(signBox(q+vec2(0,1.25),vec2(.53,.29))-.96)-.5;
            return min(max(upper,min(x-.53,1.76-y)),max(lower,min(-x-.53,1.76+y)));
        }
        case 82: case 80: case 66: {
            vec2 v=vec2(x,(c==66?a.y:y)-1.25);
            float bowl=abs(signBox(v,vec2(.5,.28))-.97)-.5;
            float leg=max(abs(x+.49*y)-.57,max(y,-3.-y));
            return min(min(left,bowl),c==82?leg:4.);
        }
        case 76: return min(left,foot);
        case 84: return min(top,signBox(q,vec2(.53,3)));
        case 73: return min(min(top,foot),signBox(q,vec2(.53,3)));
        case 72: return min(uprights,mid);
        case 69: case 70: return min(min(left,top),min(max(mid,x-1.38),c==69?foot:4.));
        case 78: return min(uprights,max(a.y-3.,abs(x+.50*y)-.54));
        case 65: case 86: {
            float leg=max(a.y-3.,abs(a.x-.93+(c==65?.20:-.20)*y)-.52);
            return c==65?min(leg,signBox(q+vec2(0,.86),vec2(1.15,.47))):leg;
        }
        case 89: return min(signBox(q+vec2(0,1.38),vec2(.53,1.62)),
                    max(abs(y-1.5)-1.5,abs(a.x-.49*y)-.56));
        default: return 4.;
    }
}

float yardLabel(vec2 uv,int label,float unit,float pixel) {
    const int letters[56]=int[56](
        67,79,79,76,65,78,84, 84,85,82,66,73,78,69,
        83,79,85,84,72,0,0,     78,79,82,84,72,0,0,
        71,65,76,76,69,82,89, 70,73,76,84,69,82,83,
        83,69,82,86,73,67,69, 66,65,89,83,0,0,0
    );
    vec2 q=uv/unit;
    if(label==7)q.x-=2.5;
    if(abs(q.y)>3.5 || abs(q.x)>=17.5)return 0.0;
    int slot=int(floor(q.x*.2+.5));
    q.x-=5.0*float(slot);
    int center=label==2 || label==3 || label==7?2:3;
    int index=slot+center;
    if(index<0 || index>=7)return 0.0;
    float aa=clamp(.62*pixel/unit,.008,.49);
    return 1.0-smoothstep(-aa,aa,signLetter(q,letters[7*label+index]));
}

// Map encoder in neu_practice_point_weights order. Only the 28 nonzero
// inputs participate. Folded decoder taps never cross material boundaries.
layout(std140) uniform Surface { vec4 m[243]; };
uniform highp sampler2D aggregateMap, finishMap;
mat4 matrixAt(int k) { return mat4(m[k],m[k+1],m[k+2],m[k+3]); }
vec3 fieldTarget(vec4 f[7]) {
    vec4 a[4],b[4];
    for(int i=0;i<4;i++){
        vec4 v=m[128+i];
        for(int j=0;j<7;j++) v+=matrixAt(32*i+4*j)*f[j];
        a[i]=max(v,.1*v);
    }
    for(int i=0;i<4;i++){
        vec4 v=m[196+i];
        for(int j=0;j<4;j++) v+=matrixAt(132+16*i+4*j)*a[j];
        b[i]=max(v,.1*v);
    }
    vec3 root=m[242].rgb;
    for(int i=0;i<2;i++){
        vec4 v=m[232+i];
        for(int j=0;j<4;j++) v+=matrixAt(200+16*i+4*j)*b[j];
        v=max(v,.1*v);
        for(int j=0;j<4;j++) root+=m[234+4*i+j].rgb*v[j];
    }
    root=clamp(root,0.0,3.0);
    return root*root;
}

const vec3 luma=vec3(.2126,.7152,.0722);
vec3 frontGloss(vec3 n,vec3 eye,vec3 light,float rough,vec3 f0) {
    vec3 h=normalize(eye+light);
    float nv=max(.035,dot(eye,n)),nl=clamp(dot(light,n),0.,1.);
    float nh=clamp(dot(h,n),0.,1.),vh=clamp(dot(h,eye),0.,1.);
    float a=max(.09,rough*rough),a2=a*a,d=1.+nh*nh*(a2-1.);
    float vis=.5/max(.001,nl*sqrt(nv*nv*(1.-a2)+a2)+nv*sqrt(nl*nl*(1.-a2)+a2));
    float e=1.-vh;
    return (f0+(1.-f0)*(e*e*e*e*e))*(a2*vis/(d*d));
}

// Visibility and bounce use the X,Z,Y packing of neu_field_decode.
vec3 worldGrid(vec3 x) {
    vec3 uv=(x.xzy+vec3(18,21,0))/vec3(36,42,5.4);
    uv.z=.5*(clamp(uv.z,.5/24.,1.-.5/24.)+p[2].x);
    return uv;
}

// Integrate the same four samples along the camera ray as airLight().
vec3 airLight(vec3 rgb,vec3 view,float distanceToEye) {
    float span=min(distanceToEye,18.);
    vec3 sum=vec3(0);
    for(int k=0;k<4;k++){
        vec3 x=point+view*(distanceToEye-span*(float(k)+.5)*.25);
        ivec2 ix=ivec2(floor(x.xz/vec2(5,6)+vec2(0,.5)));
        vec2 c=vec2(ix)*vec2(5,6)+vec2(2.5,0);
        if(abs(c.x)>18. || abs(c.y)>21.)continue;
        vec3 d=vec3(c.x,5.26,c.y)-x;
        d.z-=clamp(d.z,-1.34,1.34);
        float width=clamp(.34+.42*d.y,.34,1.64);
        if(d.y<=0. || dot(d.xz,d.xz)>=width*width)continue;
        float beam=1.-smoothstep(.12*width,width,length(d.xz));
        float forward=clamp(dot(-view,d)*inversesqrt(.09+dot(d,d)),0.,1.);
        float vis=textureLod(visibility,worldGrid(x),0.)[(ix.x&1)+2*(ix.y&1)]*(1.-bankLoss(ix));
        sum+=lampColor(c)*vis*beam*smoothstep(0.,.35,d.y)*((.20+.85*forward*forward)/(.8+.26*d.y*d.y));
    }
    return mix(.25*sum,rgb,exp2(-.023*span));
}

struct Material {
    vec3 base;
    vec3 n;
    vec3 emission;
    float roughness;
    float metal;
    float ao;
    float room;
};

// A projected pixel is long along the view and narrow across it. Derive
// gradients before wrapping the tile so seams never select a coarse mip.
// Color and normal maps have different dimensions and select their own mip.
void sampleScans(vec3 uv,vec3 view,float pixel,vec2 scale,bool turned,
                 out vec4 base,out vec4 data) {
    vec2 eye=abs(normal.x)>.5?view.zy:abs(normal.y)>.5?view.xz:view.xy;
    float facing=abs(dot(normal,view));
    vec2 along=eye*inversesqrt(max(1.e-8,dot(eye,eye)));
    vec2 dx=vec2(-along.y,along.x)*scale*(1.25*pixel);
    vec2 dy=along*scale*(1.25*pixel/max(.02,facing));
    if(turned){dx=dx.yx;dy=dy.yx;}
    base=textureGrad(colors,uv,dx,dy);
    data=textureGrad(details,uv,dx,dy);
}

// Cast panels and signs use the same world-space scan offsets at every
// circuit state. A loss of power changes incident light only.
Material wallMaterial(vec2 st,vec3 view,float dist,float pixel) {
    bool side=abs(normal.x)>.5;
    float facing=abs(dot(normal,view));
    float aa=clamp(.61*pixel*inversesqrt(max(.08,facing)),.0003,.024);
    vec2 interval=side?bounds.yw:bounds.xz;
    float halfSpan=.5*(interval.y-interval.x);
    float u=(st.x-.5*(interval.x+interval.y))*sign(normal.x-normal.z);
    float rim=halfSpan-abs(u), y=st.y;
    vec4 tex=textureLod(aggregateMap,st*.305,log2(max(.74,dist*.71)));
    vec4 extra=textureLod(aggregateMap,st*vec2(1.93,.172),log2(max(32.,dist*1.39)));
    vec4 finish=textureLod(finishMap,st*.749,log2(max(1.,dist*.91)));
    float wear=tex.b+.72*(extra.b-.5)+.53*(tex.a-.5);
    vec3 band=yardColor(point.xz+.02*normal.xz);
    vec3 ivory=vec3(2.45,2.12,1.86);
    vec2 panelUV=st*vec2(.625,.83), cell=fract(panelUV)-.5;
    float pour=hash21(floor(panelUV));
    vec3 tint=vec3(1.31,1.14,.98)*(.83+.3*pour)*(.82+.4*extra.a);
    vec2 shift=(pour+.61*float(chartMeta.z-32)+.3*(normal.x-normal.z))*vec2(7.3,3.7);
    float intact=smoothstep(.078,.265,wear-.086*(1.-smoothstep(.12,.62,y)));
    float stripe=min(y-1.30,abs(y-1.414)-.033)+.004*(tex.b-.5);
    float gloss=intact*(1.-smoothstep(-aa,aa,stripe));
    tint=mix(tint,band*(1.76-.55*band.b),gloss);
    float fall=max(exp(-1.3*abs(2.93-y)),.45*exp(-2.6*(1.-fract(panelUV.y))));
    tint*=1.-vec3(.42,.50,.58)*fall*smoothstep(.47,.66,extra.a+.13*(finish.b-.5));
    if((block==18 || block==19) && halfSpan>1.36) {
        if(y>.2 && y<2.94){
            tint=mix(tint,band*1.74,intact);
            gloss=intact;
        }
        float stencil=min(arrowDistance(vec2(abs(u)-2.36,y-1.68)),
                           1.58*bayNumberDistance(vec2(u,y-1.77)/1.58,point.z>0.));
        tint=mix(tint,ivory,intact*(1.-smoothstep(-aa,aa,stencil)));
        tint=mix(tint,ivory,intact*yardLabel(vec2(u,y-.62),point.z<0.?2:3,min(.09,(halfSpan-.23)/18.),2.*aa));
    } else if((block==10 || block==11) && halfSpan>1.36 && rim>.16) {
        if(y<2.91)tint=band*1.46;
        tint=mix(tint,ivory,intact*yardLabel(vec2(u,y-2.33),point.x<0.?0:1,
                                           min(.09,(halfSpan-.23)/18.),2.*aa));
    } else if(block>=20 && block<=23 && halfSpan>1.16) {
        float edge=max(abs(u)-1.06,abs(y-1.78)-.68);
        float field=intact*(1.-smoothstep(-aa,aa,edge));
        tint=mix(tint,band*1.57,field);
        gloss=max(gloss,field);
        float number=bayNumberDistance(vec2(u,y-1.78),point.z>0.);
        tint=mix(tint,ivory,intact*(1.-smoothstep(-aa,aa,number)));
    }
    if(block<2 && y<2.75 && abs(point.x)<1.82)tint=vec3(.155);
    vec2 scale=vec2(1.6,1./.83);
    vec2 offset=(cell-sign(cell)*vec2(.426,.416))*scale;
    float radius=length(offset);
    vec2 joint=(.5-abs(cell))*scale;
    float groove=min(joint.x,joint.y);
    float close=1.-smoothstep(.004,.013,aa);
    float cut=1.-smoothstep(.004-aa,.006+aa,groove);
    float bevel=1.-smoothstep(.006,.015+aa,groove);
    tint*=1.-.63*cut-.12*bevel+.12*close*(1.-smoothstep(.001,.005,abs(groove-.015)));
    vec2 tilt=.47*sign(cell)*(1.-smoothstep(vec2(.005),vec2(.015+aa),joint));
    if(radius<.046){
        float hole=1.-smoothstep(.014-aa,.016+aa,radius);
        float lip=1.-smoothstep(.002,.006+aa,abs(radius-.019));
        vec2 radial=offset/max(radius,.001);
        tint*=1.-hole*.77+lip*(.09-.29*radial.y)*close;
        tilt-=radial*lip*.49*close;
    }
    float rust=smoothstep(.53,.82,finish.a+.38*(finish.b-.5));
    float stain=(1.-smoothstep(.14,.61,y))+.57*(1.-smoothstep(0.,.156,.5-max(abs(cell.x),abs(cell.y))));
    tint*=1.-vec3(.24,.37,.51)*rust*stain;
    tint*=1.-vec3(.36,.40,.44)*(1.-smoothstep(.10,.30+.42*finish.a,y));
    tint*=1.-.62*finish.g*(1.-smoothstep(.42,.80,y));
    tint*=1.+1.1*gloss*(1.-gloss)*(1.-smoothstep(.0008,.004,aa));
    tint*=max(.19,1.+(tex.b-.5)*.38);

    bool paint=gloss>.5;
    float metres=paint?2.5:2.2;
    vec3 uv=vec3(st*vec2(1,-1)/metres+shift,paint?4.:0.);
    vec4 base,data;
    sampleScans(uv,view,pixel,vec2(1,-1)/metres,false,base,data);
    vec3 ratio=base.rgb*(paint?vec3(10.79,11.56,13.61):vec3(3.876,4.444,6.369));
    if(paint)ratio=mix(vec3(dot(ratio,vec3(.25,.55,.20))),ratio,.6);
    tint*=clamp(1.+(paint?1.5:1.2)*(ratio-1.),.16,2.2);
    if(paint)tint=mix(tint,vec3(1.12,.98,.84),clamp((base.r-1.7*base.b)*14.,0.,1.));
    float rough=clamp(.55+(base.a-(paint?.505:.774))*1.6,.2,.9);
    rough=mix(rough,.30+.24*rough,gloss);
    float room=(.25+.75*smoothstep(0.,.5,min(y,5.4-y)))*(.52+.48*smoothstep(0.,.52,rim));
    vec2 slope=data.rg*2.-1.;
    slope*=inversesqrt(max(.16,1.-dot(slope,slope)));
    tilt+=slope*(paint?1.3:1.4)+(tex.rg-.5)*.059;
    vec3 n=normalize(normal+(side?vec3(0,tilt.y,tilt.x):vec3(tilt,0)));
    return Material(vec3(.245,.285,.34)*tint,n,vec3(0),rough,0.,room*data.b,room);
}

// Soft visibility of a finite lamp against the upright fighter capsules.
uint castersAt() {
    uint mask=0u;
    for(int i=0;i<6;i++){
        vec2 d=feet[i]-point.xz;
        if(dot(d,d)<7.84 && dot(normal.xz,d)>-.27 && point.y<deckHeight(feet[i])+2.1)
            mask|=1u<<uint(i);
    }
    return mask;
}
float fighterShade(vec3 d,uint mask) {
    float shade=0.;
    for(int i=0;i<6;i++) {
        if((mask&(1u<<uint(i)))==0u) continue;
        vec2 root=feet[i];
        vec3 r=point-vec3(root.x,deckHeight(root)+.32,root.y);
        float a=dot(d,d),c=dot(d,r);
        float s=clamp(-dot(d.xz,r.xz)/max(dot(d.xz,d.xz),.000001),0.,1.);
        float t=clamp(d.y*s+r.y,0.,1.16);
        s=clamp((d.y*t-c)/a,0.,1.);
        float gap=length(r+d*s-vec3(0,t,0));
        float behind=s*sqrt(a),soft=.05+.3*behind;
        float cover=clamp((.27+soft-gap)/(2.*soft),0.,1.)*min(1.,.27/soft);
        shade=max(shade,cover*clamp(2.2-behind,0.,1.));
    }
    return shade;
}

uniform highp usampler2D nearLenses;
vec3 lensShine(vec3 n,vec3 eye,float rough,vec3 f0) {
    vec3 x=point+.05*normal;
    ivec3 cell=ivec3(clamp((x+vec3(18,0,21))/vec3(1,.9,1),vec3(0),vec3(35,5,41)));
    int face=abs(normal.x)>.5?int(normal.x>0.):abs(normal.y)>.5?2+int(normal.y>0.):4+int(normal.z>0.);
    uvec4 ids=texelFetch(nearLenses,ivec2(cell.x+36*face,cell.z+42*cell.y),0);
    vec3 m=reflect(-eye,n),sum=vec3(0);
    float spread=2.*max(.09,rough*rough);
    for(int k=0;k<6;k++) {
        int i=int((ids[k/2]>>uint(16*(k&1)))&65535u);
        if(i==65535)break;
        if(!lensOn(i))continue;
        vec4 pos=texelFetch(lensData,ivec2(i,0),0);
        Lens l=lensAt(i,pos);
        vec3 d=pos.xyz-point;
        float b=dot(m,l.along);
        d+=l.along*clamp((b*dot(d,m)-dot(d,l.along))/max(1.-b*b,.0001),-pos.w,pos.w);
        float dd=dot(d,d),inv=inversesqrt(max(dd,.000001));
        vec3 dir=d*inv;
        float nl=dot(n,dir);
        if(nl<=0. || dd>=25.)continue;
        float front=.5-.5*dot(dir,l.normal),run=dot(dir,l.along);
        float side=max(sqrt(max(0.,1.-run*run)),.1);
        float part=min(1.,spread/(inv*side*pos.w));
        sum+=min(l.power*(front*nl/max(.004,dd)*lensFade(dd)),vec3(8))*part*frontGloss(n,eye,dir,rough,f0);
    }
    return sum;
}

// Four bilinear taps reconstruct cubic visibility on the receiving
// plane when a failed ceiling bank exposes a shadow boundary.
vec4 fixtureVisibility(float weight) {
    vec3 uv=worldGrid(point+.15*normal);
    vec4 linear=textureLod(visibility,uv,0.);
    if(weight<=0.)return linear;
    vec3 dims=vec3(textureSize(visibility,0));
    dims.z*=.5;
    vec3 g=vec3(uv.xy,uv.z*2.-p[2].x)*dims;
    g.z=clamp(g.z,.54,dims.z-.54);
    ivec2 plane=abs(normal.x)>.5?ivec2(2,1):abs(normal.y)>.5?ivec2(0,1):ivec2(0,2);
    vec2 tap[2],weights[2];
    for(int k=0;k<2;k++){
        float t=g[plane[k]]-.5,i=floor(t),f=t-i,e=1.-f;
        float w0=e*e*e/6.,w3=f*f*f/6.,w1=2./3.-.5*f*f*(2.-f),w2=1.-w0-w1-w3;
        weights[k]=vec2(w0+w1,w2+w3);
        tap[k]=clamp(vec2(i-.5+w1/weights[k].x,i+1.5+w3/weights[k].y),.5,dims[plane[k]]-.5);
    }
    vec4 sum=vec4(0);
    for(int j=0;j<4;j++){
        vec3 c=g;
        c[plane[0]]=tap[0][j&1];
        c[plane[1]]=tap[1][j>>1];
        c/=dims;
        c.z=.5*(c.z+p[2].x);
        sum+=weights[0][j&1]*weights[1][j>>1]*textureLod(visibility,c,0.);
    }
    return mix(linear,sum,weight);
}

vec3 nearLight(Material mat,vec3 view,float dist,vec3 light,vec3 exposure,uint casters) {
    vec3 n=mat.n,albedo=mat.base*mat.ao*(1.-mat.metal);
    vec3 f0=mix(vec3(.04),clamp(mat.base,.04,.94),mat.metal);
    float deadWeight;
    float bank=bankShare(point+.17*normal,banks,deadWeight);
    vec4 vis=fixtureVisibility(deadWeight);
    vec4 grid=textureLod(probes,worldGrid(point+.17*normal),0.);
    grid=liveProbe(grid,worldGrid(point+.17*normal));
    vec3 bounce=grid.rgb;
    vec3 diffuse=vec3(0),spec=vec3(0);
    float flatLight=0.;
    ivec2 cell=ivec2(floor(point.xz/vec2(5,6)-vec2(.5,0)));
    for(int j=0;j<4;j++){
        ivec2 ix=cell+ivec2(j%2,j/2);
        vec2 c=vec2(ix)*vec2(5,6)+vec2(2.5,0);
        vec3 d=vec3(c.x,5.26,c.y)-point,dir=normalize(d);
        float power=13.5*bankEnergy(d.xz,ix,vis,banks)*max(dir.y,0.)/(.45+dot(d,d));
        if(power<=0.) continue;
        vec3 incident=lampColor(c)*power;
        flatLight+=max(dot(normal,dir),0.)*dot(incident,luma);
        incident*=max(dot(n,dir),0.);
        if(casters!=0u)incident*=1.-fighterShade(d,casters);
        diffuse+=incident;
        spec+=incident*frontGloss(n,view,dir,mat.roughness,f0);
    }
    float facing=clamp(dot(n,view),0.,1.);
    vec3 flash=p[2].z*vec3(.62,.22,.045)*mat.base*max(1.-dist*.32,0.)*facing;
    vec3 accents=flash+mat.metal*f0*2.8*bounce;
    float ao=max(.01,mat.ao);
    vec3 plain=clamp(albedo*(min(1.,ao/max(mat.room,.01))/ao),0.,.92);
    float shade=(.01+dot(diffuse+2.8*bounce,luma))/(.01+flatLight+2.8*dot(grid.rgb,luma));
    float left=1.;
    if(bank<1.) {
        vec3 metal=mat.metal*f0;
        float reflectance=dot(albedo+metal,luma);
        float rest=.00001+reflectance*(.01+dot(diffuse,luma))+dot(mat.emission+flash,luma);
        float bounced=reflectance*2.8*dot(bounce,luma);
        left=(rest+mix(bank,1.,grid.a)*bounced)/(rest+bounced);
    }
    vec3 wall=plain*light*min(shade,3.)/left;
    vec3 shine=lensShine(n,view,mat.roughness,f0);
    vec4 f[7];
    f[0]=vec4(albedo,mat.roughness);
    f[1]=vec4(diffuse,dist/32.);
    f[2]=vec4(mat.emission+accents*mat.ao,mat.ao);
    f[3]=vec4(bounce,pow(1.-facing,4.));
    f[4]=vec4(spec,.5+.5*normal.y);
    f[5]=vec4(wall,0.);
    f[6]=vec4(shine,0.);
    for(int j=0;j<7;j++) f[j]=sqrt(clamp(f[j],0.,9.));
    vec3 rgb=fieldTarget(f)*left;
    vec3 glow=min(rgb,mat.emission);
    rgb=glow+(rgb-glow)*exposure;
    float polish=1.-smoothstep(.32,.86,mat.roughness);
    vec3 highlight=min(.9*spec+2.38*shine,vec3(4))*mat.ao;
    return rgb+(.16+.66*polish)*max(highlight-rgb,vec3(0));
}


Material kitSurface(vec2 st,float pixel,vec3 view,bool cargo,bool machine,bool locker) {
    bool side=abs(normal.x)>.5;
    vec2 interval=side?bounds.yw:bounds.xz;
    float facing=sign(normal.x-normal.z);
    float u=(st.x-.5*(interval.x+interval.y))*facing;
    float reach=.5*(interval.y-interval.x),rim=reach-abs(u),y=point.y;
    vec3 band=yardColor(point.xz+.02*normal.xz);
    vec3 tint=cargo?mix(vec3(1.10,1.02,.84),band,.54):band*(1.41-.44*band.b);
    vec2 at,direction=vec2(facing,1);
    bool turned=false,fan=machine && block==10;
    float layer=10.;
    vec3 glow=vec3(0);
    vec2 q=vec2(st.x-sign(st.x)*.795,y-1.)/.912;
    if(machine){
        at=moduleTile(u,q);
        layer=11.;
        tint=vec3(1.24,1.19,.80);
        if(fan && abs(length(q)-.727)<.011 && rotors[point.z>0.?1:0].w==-1.)glow=band*.68;
        if(!fan){
            float aa=clamp(.61*pixel*inversesqrt(max(.08,abs(dot(view,normal)))),.0003,.024);
            glow=band*coolantGlow(u,aa);
        }
    }else if(locker){
        at=vec2((fract(st.x*.922)-.5)/.922*facing*640.+1611.,(2.85-y)*640.+48.);
        layer=11.;
        tint=mix(vec3(1.08,.94,.72),vec3(2.06,1.77,1.34),
                 hash21(vec2(floor(st.x*.922),float(chartMeta.z-32))));
    }else if(normal.y>.5 || cargo) {
        at=caseTile(block,bounds,point,normal,direction,turned);
        layer=normal.y>.5?9.:8.;
    }else {
        float row=(2.65-y)*640.+176.;
        if(block>=24)at=vec2(boxCut(u,rim,1.6,.22)*640.+1424.,row);
        else {
            float span=2.*reach-.36,fold=(rim-.18)*round(span/.275)*.275/span;
            if(fold>.9)fold=.1+fract((fold-.1)/.825)*.825;
            at=vec2((rim<.18?rim:.18+fold)*640.+48.,row);
            if(u>=0.)direction.x*=-1.;
            if(!side)tint=mix(tint,vec3(2.45,2.12,1.86),
                1.-smoothstep(-.002,.002,bayNumberDistance(vec2(u,y-1.52),point.z>0.)));
        }
        if(rim<(block<24?.15:.055) && y>.13 && y<1.34)
            tint=mix(vec3(.16),vec3(2.61,1.18,.044),step(edge((y+rim*.69)*2.5),.26));
    }
    vec3 uv=vec3(at/2048.,layer);
    vec2 scale=direction*vec2(1,-1)/(layer<10.?2.56:3.2);
    if(machine && !fan)scale.y=-408.9/2048.;
    vec4 base,data;
    sampleScans(uv,view,pixel,scale,turned,base,data);
    float other=saturate1(2.*data.a);
    vec3 paint=min(base.rgb,(1.-other)*mix(base.rgb,vec3(.125),saturate1(8.*other)));
    vec3 body=base.rgb-paint+8.*vec3(.085,.115,.16)*tint*paint;
    vec2 slope=direction*(data.rg*2.-1.);
    slope*=inversesqrt(max(.16,1.-dot(slope,slope)));
    if(turned)slope=slope.yx;
    vec3 n=normalize(normal+(side?vec3(0,slope.y,slope.x):normal.y>.5?vec3(slope.x,0,slope.y):vec3(slope,0)));
    float room=.25+.75*smoothstep(0.,.5,min(y,5.4-y));
    if(machine || locker)room*=.52+.48*smoothstep(0.,.52,rim);
    vec2 finish=vec2(saturate1(2.*data.a-1.),room*data.b);
    if(fan) {
        body=turbine(q,-view.zy/max(.04,abs(view.x)),max(.0001,pixel*.5),
                     point.z>0.?1:0,body,n,base.a,finish);
    }
    return Material(body,n,glow,base.a,finish.x,finish.y,room);
}

Material signSurface(float pixel){
    int id=chartMeta.z;
    bool crossLink=id==25,gallery=id==26,service=point.x< -3.;
    float u=crossLink?(point.z-sign(point.z)*5.24)*sign(normal.x):
            -(point.x-(gallery?14.93:service?-6.775:0.))*sign(normal.z);
    float v=point.y-(crossLink?3.07:gallery?3.6:3.12);
    int label=crossLink?(point.x*normal.x>0.?7:(point.x<0.?5:1)):gallery?4:service?6:7;
    bool ok=service?p[2].x==0.:p[2].x>0.;
    vec3 ink=id==27?(ok?vec3(.02,1,.61):vec3(1,.023,.012)):
                    (point.x<0.?vec3(.01,1,.79):vec3(1,.54,.04));
    vec3 tint=abs(v)>.282?ink:vec3(.095,.13,.17);
    vec3 glow=abs(v+.277)<.027?2.6*ink:vec3(0);
    glow=mix(glow,vec3(1.98)+ink*.55,yardLabel(vec2(u,v),label,gallery?.081:.066,1.22*pixel));
    if(gallery && abs(abs(u)-2.26)<.36 && abs(v)<.206 && edge((abs(u)+abs(v))*2.86)<.136)glow=ink*2.1;
    return Material(vec3(.245,.285,.34)*tint,normal,glow,.55,0.,1.,1.);
}

Material shutterSurface(vec2 st,float pixel) {
    vec3 uv=vec3(st*vec2(.4,-.4),5.);
    float lod=log2(max(1.,float(textureSize(colors,0).x)*pixel/2.5));
    vec4 base=textureLod(colors,uv,lod),data=textureLod(details,uv,lod);
    float c=abs(chartMeta.z==23?point.x+6.775:point.x),y=st.y;
    vec3 tint=vec3(.51,.47,.42);
    if(c>1.29 || y<.146)tint*=.16;
    if(abs(y-.352)<.124 && edge((c-y)*2.3)<.238)tint=vec3(2.61,1.18,.044);
    if(abs(y-1.58)<.395 && c<.405)tint=abs(y-1.58)<.057 && c<.26?vec3(2.45,2.12,1.86):vec3(1.64,.086,.026);
    vec3 ratio=base.rgb*vec3(4.587,4.318,4.12);
    tint*=clamp(mix(vec3(dot(ratio,vec3(.25,.55,.2))),ratio,.7),.16,2.2);
    vec2 slope=data.rg*2.-1.;
    slope*=inversesqrt(max(.16,1.-dot(slope,slope)));
    vec3 n=normalize(normal+(abs(normal.x)>.5?vec3(0,slope.y,slope.x):vec3(slope,0)));
    float room=.14+.86*smoothstep(0.,.37,min(min(y,2.75-y),1.5-c));
    return Material(vec3(.245,.285,.34)*tint,n,vec3(0),clamp(.42+base.a-.633,.2,.9),0.,room*data.b,room);
}

// Raised diffusers and broken opal covers from lampFinish. Lighting is
// supplied by the transfer field, with emission added at the lens only.
struct Channel {
    vec3 tint,emission;
    vec2 tilt;
    float ao,rough,metallic;
};
void lampFinish(inout Channel s,Strip strip,vec3 tint,vec2 view,float facing,
                float aa,float grit,bool failed,uint address,bool vertical) {
    vec2 q=strip.q;
    if(vertical)view=view.yx;
    vec2 a=abs(q);
    float L=strip.extent.x, W=strip.extent.y;
    if(a.y>W+.52 || a.x>L+.52)return;
    vec3 light=failed?vec3(0):mix(tint,vec3(1),.16);
    vec2 slope=view/max(facing,.24);
    vec2 shift=clamp(.042*slope,vec2(-.085,-.057),vec2(.085,.057));
    vec2 front=q+shift;
    vec2 outline=vec2(L,W)-.021;
    float border=signBox(front,outline)-.021;
    if(border>0.){
        float base=signBox(q,outline)-.021;
        // Side of the aluminium extrusion, including the heat sink ribs.
        if(base<0.) {
            float depth=base/(base-border);
            float fin=1.-smoothstep(.025,.13+aa*10.,edge(depth*3.));
            s.rough=.37;s.metallic=.68;s.ao=.41+.54*depth;
            s.tint=vec3(.33,.39,.48)*(.68+fin+.31*grit);
            s.emission=light*(.004+.017*fin);
            s.tilt=sign(q)*step((a-vec2(L,W)).yx,a-vec2(L,W))*.86;
            if(vertical)s.tilt=s.tilt.yx;
            return;
        }
        float shadow=smoothstep(.002,.043,base);
        s.ao*=.33+.67*shadow;
        return;
    }
    q=front;
    a=abs(q);
    // Powder-coated extruded channel, gasket and machined bevels.
    vec3 black=vec3(.17,.18,.19);
    vec3 alloy=vec3(1.56,1.31,1.12);
    float rim=1.-smoothstep(.001,.004+aa,abs(border+.009));
    s.rough=.35;s.ao=.94;s.metallic=.56;s.emission=vec3(0);
    s.tilt=(a-vec2(L,W)).x>a.y-W?vec2(sign(q.x),0):vec2(0,sign(q.y));
    s.tilt*=.58*rim;
    s.tint=mix(black,alloy,rim*.77)*(1.+.45*(grit-.5));
    if(border>-.005)s.tint*=.24;
    float cap=L-a.x;
    float lens=W*.48;
    if(cap<.071){
        // End blocks have a fixing bolt, washer and a recessed screw slot.
        vec2 bolt=vec2(cap-.037,q.y);
        float radius=length(bolt);
        if(cap>.014 && cap<.062)s.tint+=vec3(.20);
        if(radius<.017)s.tint=radius<.011?alloy*1.33:black*.4;
        if(radius<.008 && abs(bolt.x+.6*bolt.y)<.0021)s.tint*=.045;
    }else{
        float lip=signBox(q,vec2(L-.089,lens-.014))-.014;
        float bevel=1.-smoothstep(.001,.006+aa,abs(lip-.011));
        s.tint+=alloy*(.11+bevel*1.21);
        s.emission=light*(.035+bevel*.35);
        s.tilt.y-=sign(q.y)*.66*bevel;
        if(lip<.007)s.tint=black*.18;
        if(lip<aa){
            vec2 inside=q-.010*slope;
            float v=abs(inside.y)/lens;
            float lensEdge=1.-smoothstep(-aa,aa,lip);
            float inner=1.-smoothstep(.65,1.,v);
            float endFade=smoothstep(.06,.14,L-abs(inside.x));
            // Suppress prismatic flutes and individual LED spacing as the
            // projected footprint widens. Keep total light stable at range.
            float ribs=1.-smoothstep(.0012,.004,aa);
            float cells=1.-smoothstep(.005,.024,aa);
            float die=cos(inside.x*67.)*cells;
            float diffusion=1.+.115*die+.10*cos(inside.y*697.)*ribs;
            float hot=inner*endFade*(1.-smoothstep(.1,.74,v));
            vec3 opal=mix(light,vec3(1.,.96,.90),.72*hot);
            float power=(.49+inner*endFade*1.83+hot*2.13)*diffusion;
            if(failed){
                float rib=edge(inside.x*12.);
                s.tint=vec3(.17,.19,.21)*(.5+.6*grit+.7*step(.43,rib));
                s.tint*=.44+.56*inner;
            }else s.emission+=opal*power*lensEdge*(.62+.38*facing);
            s.rough=.19;s.metallic=0.;
        }
        // Retaining clips bridge long lenses. Deep returns and brushed
        // ridges catch both the ceiling banks and the local diffuser.
        float clip=abs(cap-(L>.87?.29:.118));
        if(L>.36 && clip<.026 && border<-.006){
            s.tint=clip<.019?alloy*.48:black*.37;
            s.tilt.x=sign(q.x)*sign(clip-.01)*.52;
            s.emission=light*(clip>.018?.15:.028);
            s.rough=.31;s.metallic=.81;
        }
    }
    if(failed){
        uint bits=uint(lenses[address/16u][(address/4u)%4u]);
        uint code=(bits>>(8u*(address%4u)))&255u;
        if(code!=0u){
            bool multi=(torn[address/128u][(address/32u)%4u]&(1u<<(address%32u)))!=0u;
            float impact=tearCentre(code,q.x,L,multi);
            vec2 v=q-vec2(impact,0);
            // A torn opening in the opal cover exposes the recessed LED rail.
            // Offset the rail independently as the eye moves past the hole.
            float noise=hash21(vec2(float(address),impact));
            float wave=sin(v.y*132.+17.*noise)+.43*sin(v.y*391.-4.*noise);
            wave+=.23*sin(876.*v.y+noise*31.)*(1.-smoothstep(.001,.004,aa));
            float split=abs(v.x+.025*wave)-(max(.18,.16*L)+noise*.095)+abs(v.y)*.64;
            float ridge=abs(q.y)-lens;
            float gap=max(max(split,ridge),.064-cap);
            float edgeAA=max(.001,aa);
            if(gap<0.){
                vec2 pcb=v-.027*slope;
                vec2 die=vec2(edge((pcb.x+impact)*12.)/12.,abs(pcb.y));
                float trace=abs(die.y-.016);
                float burn=smoothstep(.017,.105,length(pcb));
                s.tint=vec3(.037,.056,.051)*(1.+.8*grit);
                if(trace<.0024 || (die.x<.015 && die.y<.005))s.tint=vec3(1.32,.65,.22);
                if(die.x<.009 && die.y<.009)s.tint=die.x<.006 && die.y<.006?
                    vec3(1.27,.89,.34):vec3(1.65,1.58,1.4);
                if(die.y>lens*.82)s.tint=alloy*(die.y<lens?.64:.065);
                s.tint*=.1+.9*burn;
                // Two severed conductors curl out of the channel. Bare
                // copper at the ends catches light from adjacent tubes.
                float curl=sin(pcb.x*19.+noise*5.);
                vec2 wires=abs(pcb.y-vec2(.43*lens+.009*curl,-.57*lens+.005*curl));
                vec2 ends=vec2(-pcb.x-.052,pcb.x-.027);
                vec2 cord=1.-smoothstep(vec2(.0018),vec2(.0036+edgeAA),wires);
                cord*=smoothstep(vec2(0.),vec2(.006),ends);
                float copper=max(cord.x*step(ends.x,.022),cord.y*step(ends.y,.017));
                s.tint=mix(s.tint,vec3(2.9,.24,.025),cord.x);
                s.tint=mix(s.tint,vec3(2.2,1.46,.41),cord.y);
                s.tint=mix(s.tint,vec3(3.32,1.61,.42),copper);
                s.ao=.72+.23*burn;s.rough=.49;s.metallic=.23;
                s.tilt=vec2(0);
            }else if(ridge<0. && cap>.066){
                float a=atan(v.y,abs(v.x)+.001);
                float radial=edge(a*13.+.32*sin(v.x*37.+noise*15.)+.12*wave);
                float crack=(1.-smoothstep(.013,.066+edgeAA,radial))*(1.-smoothstep(.17,.50,abs(v.x)));
                // Catch a narrow specular line along a dark fracture.
                s.metallic=.08;
                s.tint=vec3(.68,.77,.79)*(.55+grit*.56+wave*.058)*(1.-.86*crack);
                s.tilt.y+=crack*sign(v.y)*.41;
            }else{
                s.tint*=.22+.78*smoothstep(.02,.19,length(v));
            }
            float lip=1.-smoothstep(.001,.004+edgeAA,abs(gap));
            s.tint+=vec3(1.8,2.05,2.16)*lip*max(.06,.55+.4*wave);
            s.tilt+=lip*vec2(sign(v.x)*.55,wave*.45);
        }
    }
    if(vertical)s.tilt=s.tilt.yx;
}

bool fittingSurface(out Material mat,vec2 st,vec3 view,float pixel) {
    int id=chartMeta.z;
    bool side=abs(normal.x)>.5;
    bool wall=abs(normal.y)<.1 && (block<42 || block==45);
    bool canopy=id==28;
    Strip strip;
    bool vertical;
    vec2 eye;
    vec3 tint;
    uint first;
    bool failed;
    if(wall){
        strip=wallStrip(st.x,side?bounds.yw:bounds.xz);
        vertical=lamp.w<0.;
        eye=side?view.zy:view.xy;
        vec2 center=point.xz;
        center[side?1:0]-=vertical?strip.q.y:strip.q.x;
        tint=yardColor(center);
        if(lamp.x==0. || (block==45 && normal.x>.5 && abs(st.x)<12.4))tint=vec3(.30,.64,1);
        if(block==30)tint=vec3(1,.42,.035);
        failed=(broken&(1u<<strip.slot))!=0u;
        first=firstLens;
    }else if(normal.y<-.9 && (id==24 || canopy)){
        strip=hangingStrip(canopy);
        vertical=true;
        eye=canopy?view.xz:view.zx;
        tint=vec3(.70,.83,1.);
        failed=(overhead&(1u<<strip.slot))!=0u;
        first=128u;
    }else if(id==2){
        strip=ceilingStrip(point.xz);
        eye=view.xz;
        if(point.x-(floor(point.x/5.)+.5)*5.<0.)eye.x=-eye.x;
        vertical=true;
        tint=point.z< -3.?vec3(.73,.91,1.08):vec3(1.14,.92,.69);
        first=0u;
        failed=(banks[strip.slot/32u]&(1u<<(strip.slot%32u)))!=0u;
    }else return false;
    if(strip.extent.x<.17 || any(greaterThan(abs(strip.q),strip.extent+vec2(.09,.06))))return false;
    float facing=abs(dot(normal,view));
    float aa=clamp(.61*pixel*inversesqrt(max(.08,facing)),.0003,.024);
    float grit=textureLod(finishMap,st*.749,log2(max(1.,pixel*resolution.x*.6))).r;
    Channel channel=Channel(vec3(0),vec3(0),vec2(0),1.,0.,0.);
    lampFinish(channel,strip,tint,eye,facing,aa,grit,failed,first+strip.slot,vertical);
    if(channel.rough==0.)return false;
    vec2 tilt=channel.tilt;
    vec3 n=normalize(normal+(side?vec3(0,tilt.y,tilt.x):wall?vec3(tilt,0):vec3(tilt.x,0,tilt.y)));
    mat=Material(vec3(.085,.115,.16)*channel.tint,n,channel.emission,channel.rough,
                 channel.metallic,channel.ao,1.);
    return true;
}


// Clad walls and ceiling panels. Surface normals use the tangent along
// the chart's horizontal coordinate, including the undersides of fittings.
Material metalSurface(vec2 st,vec3 view,float dist,float pixel) {
    int id=chartMeta.z;
    bool beam=id==12,pipe=id==14,gantry=id==24,canopy=id==28;
    bool side=abs(normal.x)>.5,wall=abs(normal.y)<.1;
    float facing=abs(dot(normal,view));
    float aa=clamp(.61*pixel*inversesqrt(max(.08,facing)),.0003,.024);
    vec4 finish=textureLod(finishMap,st*.749,log2(max(1.,dist*.91)));
    vec4 tex=textureLod(aggregateMap,st*.305,log2(max(.74,dist*.71)));
    vec3 tint=id==2?vec3(1.30,1.27,1.01):vec3(1.55,1.42,.98);
    float rough=id==2?.46:.47;
    float y=point.y;
    vec2 interval=side?bounds.yw:bounds.xz;
    float halfSpan=.5*(interval.y-interval.x);
    float local=st.x-.5*(interval.x+interval.y);
    float u=local*sign(normal.x-normal.z),rim=halfSpan-abs(u);
    bool panel=wall && (id==3 || id>=32);
    bool barrier=panel && block==30;
    bool guard=panel && rim<.158 && !barrier;
    bool sheet=panel && !guard && !barrier && y<=3.21;
    bool coated=guard || barrier || gantry;
    vec3 yellow=vec3(2.61,1.18,.044);
    if(barrier){
        tint=vec3(.235,.261,.29);
        rough=.29;
        if(y>1.43){
            float post=edge(u*.6);
            float line=min((post-.044)/.6,min(abs(y-1.62)-.062,abs(y-2.04)-.086));
            tint=mix(tint,yellow,1.-smoothstep(-aa,aa,line));
            if(y>1.74 && y<1.915 && post>.051)
                tint*=.11+.89*smoothstep(.16-9.73*aa,.16+9.73*aa,edge((u+y)*6.88));
        }else {
            float seam=min((edge(u*1.2)-.07)/1.2,(edge(y*.78)-.03)/.78);
            tint*=.12+.88*smoothstep(-aa,aa,seam);
        }
    }else if(guard){
        vec4 extra=textureLod(aggregateMap,st*vec2(1.93,.172),log2(max(32.,dist*1.39)));
        float wear=tex.b+.72*(extra.b-.5)+.53*(tex.a-.5);
        float intact=smoothstep(.078,.265,wear-.086*(1.-smoothstep(.12,.62,y)));
        float stripe=(edge((y-sign(u)*rim*.69)*2.5)-.26)/2.5;
        float ink=1.-smoothstep(-aa,aa,max(max(rim-.126,y-1.34),stripe));
        tint=mix(vec3(.095),yellow,ink*intact);
        tint*=1.+1.8*(1.-smoothstep(.011-aa,.011+aa,abs(rim-.098)));
        rough=.55;
    }else if(sheet){
        tint=halfSpan<.53 && y<2.87?vec3(.67,.63,.60):vec3(.49,.54,.63);
        rough=.55;
    }else if(canopy) {
        tint=vec3(.33,.40,.48);
        if(edge(point.z*.78)<.036 || edge(point.x*.49)<.025)tint*=.17;
        rough=.55;
    }else if(gantry){
        float d=abs(y-4.13);
        tint=d>.185 || edge(point.x*.53)<.027?vec3(.16):vec3(2.61,1.18,.044);
        if(d<.089 && edge((point.x+y)*2.)<.27)tint=vec3(.06);
        rough=.55;
    }else if(beam || pipe){
        tint=vec3(2.92,2.65,2.30);
        if(edge(point.x*.5)<.021)tint*=.26;
        rough=.33;
    }
    if(panel && y<.14 && !barrier){
        tint*=y>.117?1.97:.64;
        if(y<.032 || edge(st.x*1.25)<.006)tint*=.16;
    }
    bool painted=guard && y>=.14 && y<=2.93;
    if(!painted){
        float scuff=finish.g*smoothstep(.28,.58,finish.a);
        tint*=.98+.45*(finish.r-.5)+.31*(finish.a-.5);
        tint+=vec3(1.17,1.04,.91)*scuff;
        rough=clamp(rough+.28*(finish.a-.5)-.15*scuff,.13,.82);
    }
    tint*=max(.19,1.+(tex.b-.5)*(painted?.38:.19));
    bool steel=beam || pipe || sheet;
    float metres=steel || coated?2.:2.5;
    vec3 uv=vec3(st*vec2(1,-1)/metres,steel?2.:coated?7.:6.);
    if(panel && y<=3.21){
        float pour=hash21(floor(st*vec2(.625,.83)));
        uv.xy+=(pour+.61*float(id-32)+.3*(normal.x-normal.z))*vec2(7.3,3.7);
    }
    vec4 base,data;
    sampleScans(uv,view,pixel,vec2(1,-1)/metres,false,base,data);
    vec2 slope=data.rg*2.-1.;
    slope*=inversesqrt(max(.16,1.-dot(slope,slope)));
    vec2 tilt=(tex.rg-.5)*.027+vec2(0,.13*(finish.r-.5));
    vec3 glow=vec3(0);
    float metallic=0.;
    if(steel){
        tint*=clamp(1.+.8*(base.rgb*vec3(11.06,14.86,20.45)-1.),.16,2.2);
        metallic=.74*data.a;
        rough+=.7*(base.a-.659);
        tilt+=1.2*slope;
    }else{
        vec3 ratio=base.rgb*(coated?vec3(42.55,20.24,13.57):vec3(6.901,52.08,113.6));
        tint*=clamp(1.+(coated?.9:1.2)*(dot(ratio,vec3(.25,.55,.20))-1.),.16,2.2);
        rough+=1.2*(base.a-(coated?.285:.446));
        tilt+=(coated?2.5:1.)*slope;
        if(coated){
            float bare=smoothstep(.40,.62,base.a);
            tint=mix(tint,vec3(2.4,1.92,1.5)*(painted?.35:1.),.6*bare);
            metallic=.6*bare;
        }else tint*=max(.35,1.+.42*slope.x);
    }
    if(guard){
        tilt.x+=sign(local)*(.85*(1.-smoothstep(0.,.013+aa,rim))-.7*smoothstep(.150-aa,.156,rim));
        if(painted)tint*=vec3(.245,.285,.34)/vec3(.085,.115,.16);
    }
    vec3 alloy=vec3(1.16,1.04,.92),dark=vec3(.16,.18,.20);
    if(id==2){
        vec2 pitch=vec2(1.25,1.5);
        vec2 coord=point.xz/pitch+vec2(0,.5);
        vec2 local=(fract(coord)-.5)*pitch,seam=.5*pitch-abs(local);
        float gap=min(seam.x,seam.y);
        float lip=1.-smoothstep(.002,.008+aa,abs(gap-.024));
        tint*=1.12+.23*hash21(floor(coord));
        tint*=.17+.83*smoothstep(.007-aa,.016+aa,gap)+lip*.54;
        tilt+=sign(local)*lip*.38*step(seam,seam.yx);
        float bolt=length(seam-.065);
        if(bolt<.021)tint=bolt<.012?alloy*2.1:dark;
        ivec2 cell=ivec2(floor(point.xz/vec2(5,6)+vec2(0,.5)));
        vec2 c=vec2(cell)*vec2(5,6)+vec2(2.5,0);
        vec2 a=abs(point.xz-c);
        float vent=abs(a.x-2.32);
        if(vent<.172){
            float slot=fract(point.z*12.+.5)-.5;
            tint=dark;
            if(vent>.141 || seam.y<.039)tint=alloy*.74;
            else {
                float fin=1.-smoothstep(.12,.18+aa*6.,abs(slot));
                tint*=.38+fin*(2.1+slot*4.);
                tilt.y+=fin*.57;
            }
        }
        vec2 delta=max(a-vec2(.25,1.34),vec2(0));
        vec3 lamp=c.y<0.?vec3(.73,.91,1.08):vec3(1.14,.92,.69);
        glow=lamp*(1.-bankLoss(cell))*vec3(.085,.115,.16)*tint*data.b*(.81/(1.+dot(delta,delta)*8.));
        if(a.x<.34 && a.y<1.48) {
            tint=dark;
            float d=min(.34-a.x,1.48-a.y);
            if(abs(d-.026)<.012)tint=alloy*1.6;
            if(a.x<.012)tint=alloy;
        }
    }else if(beam) {
        float dy=abs(point.y-4.96),z=abs(point.z-2.42-round((point.z-2.42)/6.)*6.);
        float joint=edge((point.x-1.25)/2.5)*2.5;
        tint*=dy>.232?1.53:.65;
        if(dy>.232 && z<.088)tint*=.48;
        if(abs(dy-.232)<.014 || abs(z-.095)<.008)tint=alloy*1.96;
        if(joint<.154){
            tint*=joint<.142?.71:.13;
            float screw=length(vec2(joint-.086,dy>.232?z-.075:dy-.147));
            if(screw<.03)tint=screw<.019?alloy*2.5:dark;
        }
    }else if(pipe){
        float run=edge(point.z/1.5)*1.5;
        if(run<.08) {
            tint=alloy*(.41+2.52*(1.-smoothstep(.004,.014+aa,abs(run-.063))));
            rough=.23;
        }else{
            float origin=5.*round((point.x-.52)*.2);
            tint=(point.x-origin<.52?yardColor(vec2(origin+.37,point.z)):vec3(.61,.66,.70))*(.85+.23*finish.r);
            metallic=.12;rough=.36;
            tint*=vec3(.37,.43,.49)/vec3(.085,.115,.16);
        }
    }
    vec3 n=normalize(normal+(side?vec3(0,tilt.y,tilt.x):wall?vec3(tilt,0):vec3(tilt.x,0,tilt.y)));
    float room=id>=32 || id==3?.25+.75*smoothstep(0.,.5,min(y,5.4-y)):1.;
    if(panel)room*=.52+.48*smoothstep(0.,.52,rim);
    return Material(vec3(.085,.115,.16)*tint,n,glow,clamp(rough,.2,.9),metallic,room*data.b,room);
}

// Use the field's contact control for a fighter crossing a distant wall.
// The floor has its own learned per-actor atlas.
float fieldShare(uint casters) {
    vec3 uv=worldGrid(point+.17*normal);
    vec4 probe=liveProbe(textureLod(probes,uv,0.),uv);
    float before=.01+2.8*dot(probe.rgb,luma),after=before;
    vec4 vis=textureLod(visibility,worldGrid(point+.15*normal),0.);
    ivec2 cell=ivec2(floor(point.xz/vec2(5,6)-vec2(.5,0)));
    for(int j=0;j<4;j++) {
        ivec2 ix=cell+ivec2(j%2,j/2);
        vec2 c=vec2(ix)*vec2(5,6)+vec2(2.5,0);
        vec3 d=vec3(c.x,5.26,c.y)-point;
        vec3 dir=normalize(d);
        float power=13.5*bankEnergy(d.xz,ix,vis,banks)*max(dir.y,0.)*max(dot(normal,dir),0.)/(.45+dot(d,d));
        before+=power;
        if(power>0.)after+=power*(1.-fighterShade(d,casters));
    }
    return after/before;
}

// Screen footprint in chart texels. Only evaluate both networks within
// the transition, using the same material at every power level.
vec3 radianceAt(vec2 st,vec3 view,float dist,float contact,out bool moving,out bool lens) {
    float facing=min(abs(dot(view,normal)),1.);
    float pixel=dist*(1.52/resolution.x)*(1.-.24*smoothstep(0.,1.,p[9].y));
    uint casters=projection==0?castersAt():0u;
    moving=casters!=0u;
    float blend=1.;
    int id=chartMeta.z;
    bool side=abs(normal.x)>.5,wall=abs(normal.y)<.1;
    bool cargo=block==2 || block==3 || (block>=36 && block<=39);
    bool kit=cargo || block==16 || block==17 || (block>=24 && block<=27);
    vec2 interval=side?bounds.yw:bounds.xz;
    float span=interval.y-interval.x,rim=min(st.x-interval.x,interval.y-st.x);
    // Match yardLight: the turbine has two long faces, the coolant bank
    // has four. Its short faces have the same risers behind the returns.
    bool equipment=block==10 || block==11;
    bool machine=moduleFace(span,rim);
    bool locker=wall && rim>.12 && point.y>.13 && point.y<2.85 &&
        ((block>=12 && block<=15) || block==40 || block==41 ||
         (block==45 && point.x< -17.9 && abs(point.z)<12.4));
    bool signFace=id>=25 && id<=27 && wall;
    bool panel=wall && (id==3 || id>=32) && !kit && !machine && !locker;
    bool trim=panel && (rim<.158 || point.y<.14 || abs(point.y-3.07)<.14 ||
                        (span<1.06 && point.y<2.87) || block==30);
    bool metal=id==2 || id==12 || id==14 || id==24 || id==28;
    bool shutter=(id==8 || id==23) && wall;
    Material mat;
    lens=projection==0 && !cargo && fittingSurface(mat,st,view,pixel);
    // Select detail by projected texel size, including the metal around
    // fixtures. The operator booth's lit windows are encoded in the field.
    if(lens || (projection==0 && (metal || signFace ||
       (wall && (equipment || block==18 || block==19)))))blend=0.;
    else if(projection==0 && normal.y>-.5 && (kit || locker || shutter ||
            (panel && (block!=31 || rim<=.13))))
        blend=smoothstep(.55,1.,pixel*chartUV.z);
    vec3 light,exposure;
    vec3 factor=transferLight(st,blend<1.,light,exposure);
    vec3 rgb=vec3(0);
    if(blend>0.){
        if(casters!=0u && id!=1 && id!=22)contact*=fieldShare(casters);
        rgb=fieldRadiance(st,facing,dist,contact)*factor;
    }
    if(blend<1.) {
        if(!lens) {
            if(metal || trim || (panel && point.y>3.21))mat=metalSurface(st,view,dist,pixel);
            else if(kit || machine || locker)mat=kitSurface(st,pixel,view,cargo,machine,locker);
            else if(signFace)mat=signSurface(pixel);
            else if(shutter)mat=shutterSurface(st,pixel);
            else mat=wallMaterial(st,view,dist,pixel);
        }
        vec3 nearRGB=nearLight(mat,view,dist,light,exposure,casters);
        rgb=mix(nearRGB,rgb,blend);
    }
    return rgb;
}

vec3 floorTint(vec3 rgb,bool paint) {
    vec3 ratio=rgb*(paint?vec3(10.79,11.56,13.61):vec3(29.24,33.22,37.45));
    ratio=mix(vec3(dot(ratio,vec3(.25,.55,.20))),ratio,paint?.6:.8);
    return clamp(1.+(paint?1.5:.86)*(ratio-1.),.16,2.2);
}
float seamShade(float gap,float width) {
    float core=.006+.5*width,edge=.005+.25*width;
    return 1.-.63*(.006/core)*(1.-smoothstep(core-edge,core+edge,gap));
}

vec3 floorFinish(vec3 rgb,vec3 view,float dist,float facing,float contact){
    const float spacing=1./60.;
    float pixel=dist*(1.52/resolution.x)*inversesqrt(max(.12,facing));
    bool paint=point.x< -6. && abs(point.z)<12.;
    float metres=paint?2.5:3.;
    vec3 uv=slabUV(point.xz,paint);
    float scale=float(textureSize(colors,0).x)/metres;
    float lod=log2(max(1.,pixel*scale));
    vec4 stone=textureLod(aggregateMap,point.xz*.305,log2(max(.74,dist*.71)));
    vec4 base=textureLod(colors,uv,lod);
    vec2 slope=(stone.rg-.5)*.059;
    if(pixel<spacing) {
        vec2 bump=textureLod(details,uv,lod).rg*2.-1.;
        slope+=bump*((paint?1.3:.36)*inversesqrt(max(.16,1.-dot(bump,bump))))*(1.-smoothstep(.5,1.,pixel/spacing));
        vec2 joint=2.*abs(fract(point.xz*.5+.5)-.5);
        slope+=.17*(1.-smoothstep(vec2(.001),vec2(.008+pixel),joint))*(.007/(.007+pixel));
        float gap=min(joint.x,joint.y);
        vec3 coarse=textureLod(colors,uv,log2(max(1.,spacing*scale))).rgb;
        rgb*=clamp(floorTint(base.rgb,paint)/floorTint(coarse,paint)*(seamShade(gap,pixel)/seamShade(gap,spacing)),.2,3.);
    }
    float wear=abrasion(base.a,paint);
    float rough=clamp(.50-.16*smoothstep(.2,.8,stone.a)+wear,.24,.81);
    vec3 n=normalize(vec3(slope.x,1,slope.y));
    float deadWeight;
    bankShare(point+.17*normal,banks,deadWeight);
    vec4 vis=fixtureVisibility(deadWeight);
    ivec2 cell=ivec2(floor(point.xz/vec2(5,6)-vec2(.5,0)));
    vec3 spec=vec3(0);
    for(int j=0;j<4;j++){
        ivec2 ix=cell+ivec2(j%2,j/2);
        vec2 c=vec2(ix)*vec2(5,6)+vec2(2.5,0);
        float power=bankEnergy(c-point.xz,ix,vis,banks);
        if(power<=0.)continue;
        for(int k=0;k<2;k++){
            vec3 d=vec3(c.x,5.26,c.y+(k==1?.77365:-.77365))-point;
            vec3 dir=normalize(d);
            float w=min(13.5*dir.y*max(dot(n,dir),0.)/max(.08,dot(d,d)),8.);
            spec+=lampColor(c)*(.5*power*w)*frontGloss(n,view,dir,rough,vec3(.04));
        }
    }
    // Bilinear reconstruction in linear light. A block without visible
    // ground must contribute neither colour nor weight across a silhouette.
    vec2 pos=gl_FragCoord.xy*.5-.5;
    ivec2 lo=ivec2(floor(pos)),last=textureSize(mirror,0)-1;
    vec2 phase=fract(pos);
    vec4 sum=vec4(0);
    for(int k=0;k<4;k++) {
        ivec2 texel=clamp(lo+ivec2(k%2,k/2),ivec2(0),last);
        vec4 tap=texelFetch(mirror,texel,0);
        float w=(k%2==1?phase.x:1.-phase.x)*(k>=2?phase.y:1.-phase.y)*tap.a;
        sum+=vec4(linearTarget?tap.rgb:4.*tap.rgb*tap.rgb,1)*w;
    }
    vec3 reflected=sum.rgb/max(.0001,sum.a);
    float sheen=floorSheen(stone.a-wear,facing);
    return mix(rgb+.9*spec*contact,reflected,sheen);
}
