#version 300 es
precision highp float;
precision highp int;
precision highp sampler2DArray;
uniform sampler2DArray colors, details;
uniform highp sampler2D response;
uniform highp ivec2 raster;
uniform vec4 p[15], rotors[5];
uniform vec2 feet[6];
uniform bool neural,linearTarget;
uniform int projection;
uniform vec2 resolution;
uniform highp sampler2D mirror;
uniform int layer;
in vec3 point, normal;
flat in int block;
flat in vec4 bounds, lamp;
flat in highp uint broken, firstLens;
flat in highp uvec3 panel;
uniform highp uvec4 banks;
uniform highp ivec4 lenses[43], wrecks[60];
uniform highp uvec4 torn[6], stress[6], caseWear[4];
uniform highp uvec2 screens[28], blackouts[28];
uniform ivec2 readout; // current tick, number of damaged LCDs
out vec4 color;

// Stencils stay sharp at arm's length, using the outlines in practice.metal.
float bayNumberDistance(vec2 q,bool two) {
    vec2 a=abs(q+vec2(.345,0));
    float ring=length(max(a-vec2(.066,.265),0.0));
    float zero=max(abs(ring-.156)-.081,.016-a.x);
    q.x-=.335;
    float box=max(abs(q.y)-.50,abs(q.x)-.278);
    float digit;
    if(!two) {
        float flag=max(max(q.x,-.21-q.x),max(.17-q.y,abs(q.y-.436-.95*q.x)-.101));
        digit=min(abs(q.x-.03)-.09,flag);
    } else {
        float cap=length(max(vec2(abs(q.x)-.023,abs(q.y-.243)),0.0));
        float arc=max(abs(cap-.172)-.081,min(.243-q.y,max(.075-q.x,.155-q.y)));
        vec2 from=q-vec2(.174,.156),line=vec2(-.366,-.497);
        float diagonal=length(from-line*clamp(dot(from,line)/dot(line,line),0.0,1.0))-.084;
        digit=min(arc,min(diagonal,q.y+.338));
    }
    return min(zero,max(box,digit));
}
float arrowDistance(vec2 q) {
    vec2 a=abs(q);
    return min(max(a.x-.36,a.y-.054),max(a.y-.238,abs(q.x+a.y-.32)-.085));
}

#ifdef RADIANCE
uniform bool radiance;
flat in vec4 secondary;
uniform sampler2DArray codes;
flat in vec4 chartUV;
flat in highp ivec3 chartImage;
flat in highp ivec3 chartMeta;
uniform uint overhead;
uniform ivec2 transfer;
layout(std140) uniform Decoder { vec4 w[229]; };

vec4 codeAt(int i) {
    return texelFetch(codes,ivec3(i&2047,(i>>11)&2047,i>>22),0);
}

// Clamp each tap to the face before addressing the linear atlas. Neither
// texture page boundaries nor adjacent charts should bleed into the sample.
vec4 fieldCode(vec2 texel, ivec3 chart) {
    ivec2 last=chart.xy-1;
    vec2 xy=clamp(texel-.5,vec2(0),vec2(last));
    ivec2 a=ivec2(xy), b=min(a+1,last);
    ivec2 rows=chart.z+ivec2(a.y,b.y)*chart.x;
    vec2 f=fract(xy);
    vec4 lo=mix(codeAt(rows.x+a.x),codeAt(rows.x+b.x),f.x);
    vec4 hi=mix(codeAt(rows.y+a.x),codeAt(rows.y+b.x),f.x);
    return 2.0*mix(lo,hi,f.y)-1.0;
}

mat4 weights(int k) {
    return mat4(w[k],w[k+1],w[k+2],w[k+3]);
}

// The same 8 -> 24 -> 24 -> 3 decoder and view controls as fieldRadiance
// in volume.metal. The exporter pads the RGB output to four lanes.
vec3 decode(vec4 code, vec4 pose) {
    vec4 a[6];
    for (int i=0;i<6;i++) {
        vec4 v=w[48+i]+weights(8*i)*code+weights(8*i+4)*pose;
        a[i]=max(v,.1*v);
    }
    vec4 sum=w[228];
    for (int i=0;i<6;i++) {
        vec4 v=w[198+i];
        for (int j=0;j<6;j++) v+=weights(54+24*i+4*j)*a[j];
        sum+=weights(204+4*i)*max(v,.1*v);
    }
    vec3 root=clamp(sum.xyz,0.0,3.0);
    return root*root;
}

// Four adjacent RGBA8 words from each 4x4 transfer block, filtered in
// chart space. The file stores original code offsets even after expansion.
vec4 transferMix(ivec4 at,vec2 f) {
    return mix(mix(codeAt(at.x),codeAt(at.y),f.x),mix(codeAt(at.z),codeAt(at.w),f.x),f.y);
}

float bankLoss(ivec2 cell) {
    ivec2 i=cell+ivec2(4,3);
    if(any(lessThan(i,ivec2(0))) || i.x>=8 || i.y>=7) return 0.0;
    int bit=2*(i.y*8+i.x);
    uint mask=(banks[bit/32]>>uint(bit%32))&3u;
    return .5*float((mask&1u)+(mask>>1));
}

vec3 worldGrid(vec3 x);
vec3 lightTexel(int index) {
    vec4 v=round(255.*codeAt(index));
    return v.rgb*exp2(v.a-136.);
}

vec3 transferLight(vec2 st,bool close,out vec3 light,out vec3 exposure) {
    light=vec3(0);
    exposure=vec3(1);
    if(transfer.x==0) return vec3(1);
    uvec4 bytes=uvec4(round(255.0*codeAt(transfer.x+chartMeta.x)));
    uint offset=bytes.x|(bytes.y<<8u)|(bytes.z<<16u)|(bytes.w<<24u);
    if(offset==0xffffffffu) return vec3(1);
    int start=int(offset)+transfer.y;
    ivec2 size=(chartImage.xy+3)/4;
    if(chartMeta.y==2 && p[2].x==0.0) start+=2*size.x*size.y;
    vec2 xy=clamp((st-chartUV.xy)*chartUV.zw*.25-.5,vec2(0),vec2(size-1));
    ivec2 a=ivec2(xy),b=min(a+1,size-1);
    ivec4 at=start+2*(ivec4(a.x,b.x,a.x,b.x)+size.x*ivec4(a.y,a.y,b.y,b.y));
    vec4 direct=transferMix(at,fract(xy)), other=transferMix(at+1,fract(xy));
    vec4 lost=vec4(0);
    float ringLoss=0.0;
    if(any(notEqual(banks,uvec4(0)))) {
        ivec2 cell=ivec2(floor(point.xz/vec2(5,6)-vec2(.5,0)));
        float sum=0.0;
        for(int z=-1;z<=2;z++)for(int x=-1;x<=2;x++) {
            ivec2 ix=cell+ivec2(x,z);
            float amount=bankLoss(ix);
            if(x>=0 && x<2 && z>=0 && z<2) {
                lost[(ix.x&1)+2*(ix.y&1)]=amount;
            } else {
                vec3 d=vec3(float(ix.x)*5.0+2.5,4.96,float(ix.y)*6.0)-point-.17*normal;
                vec2 stepToBank=(point.xz+.17*normal.xz-vec2(2.5,0))/vec2(5,6)-vec2(ix);
                vec2 taper=clamp(3.-2.*abs(stepToBank),0.,1.);
                float w=taper.x*taper.y/(1.+dot(d,d));
                sum+=w;
                ringLoss+=w*amount;
            }
        }
        ringLoss/=max(sum,.0001);
    }
    float nearPower=dot(vec4(1)-lost,direct);
    float ring=(1.0-ringLoss)*other.x;
    vec3 loss=lightLoss(worldGrid(point+.17*normal));
    float off=loss.r;
    vec3 strip=other.yzw*(1.-off);
    vec3 left=max(vec3(0),1.0-dot(lost,direct)-other.x*ringLoss-other.yzw*off);
    vec3 change=-.10*nearPower+(.82*loss.b-.18)*ring+1.38*strip;
    exposure=1.0+change/max(max(nearPower+ring+strip,left),.001);
    if(close && chartMeta.z!=1 && chartMeta.z!=22){
        int plane=chartMeta.y==2?(p[2].x==0.?5:4):2;
        ivec4 indices=int(offset)+transfer.y+size.x*size.y*plane+(at-start)/2;
        vec2 f=fract(xy);
        vec3 lo=mix(lightTexel(indices.x),lightTexel(indices.y),f.x);
        vec3 hi=mix(lightTexel(indices.z),lightTexel(indices.w),f.x);
        light=mix(lo,hi,f.y)*left;
    }
    return left*exposure;
}

uniform highp sampler3D probes, visibility;
uniform highp sampler2D casterAtlas;
vec3 radianceAt(vec2 st,vec3 view,float dist,float contact,out bool moving,out bool lens);
vec3 airLight(vec3 rgb,vec3 view,float distanceToEye);
vec3 floorFinish(vec3 rgb,vec3 view,float dist,float facing,float contact);

vec3 fieldRadiance(vec2 st, float facing, float dist, float contact) {
    vec4 code=fieldCode((st-chartUV.xy)*chartUV.zw,chartImage);
    float edge=(1.0-facing)*(1.0-facing);
    vec4 pose=vec4(min(edge*edge/.65,1.0),clamp((dist-3.0)/15.0,0.0,1.0),
                   min((1.0-contact)/.68,1.0),p[2].z*max(1.0-dist*.32,0.0)*facing);
    return decode(code,pose)*min(contact/.32,1.0);
}
#endif

vec4 display(vec3 rgb) {
    if(projection==1)rgb=min(rgb,vec3(4));
    if(linearTarget)return vec4(max(rgb,vec3(0)),0);
    return vec4(sqrt(max(rgb,vec3(0)))*.5,0);
}

float line(float x, float width) {
    float aa = max(.0005,fwidth(x)*.6);
    return 1.0-smoothstep(width-aa,width+aa,abs(x));
}
float edge(float x) { return abs(fract(x+.5)-.5); }
float box(vec2 q,vec2 halfSize) {
    vec2 d=abs(q)-halfSize;
    return line(max(0.0,max(d.x,d.y)),.002);
}

// Interpolate the NEUL cube, then undo its display curve in linear light.
vec3 material(int id, float fill, float diffuse, float spec) {
    const vec3 share[8]=vec3[8](vec3(.128,.150,.195),vec3(.716,.762,.808),
        vec3(.041,.045,.061),vec3(.085,.101,.143),vec3(.282,.310,.362),
        vec3(.432,.502,.556),vec3(.045,.727,.977),vec3(1.028,.197,.041));
    if (!neural) return share[id];
    vec3 q=clamp(vec3(fill,diffuse,spec),0.0,1.0)*15.0;
    vec2 uv=(vec2(16*id,16.0*floor(q.z))+q.xy+.5)/vec2(128,256);
    vec3 rgb=mix(texture(response,uv).rgb,texture(response,uv+vec2(0,1.0/16.0)).rgb,fract(q.z));
    vec3 v=pow(min(rgb,vec3(.97)),vec3(2.2));
    vec3 a=2.51-2.43*v,b=.03-.59*v;
    vec3 linear=(sqrt(b*b+.56*a*v)-b)/max(vec3(.001),2.0*a);
    return linear/max(vec3(.05),vec3(.20,.245,.34)*fill+min(1.0,diffuse)*vec3(.94,.96,1));
}

float saturate1(float x) { return clamp(x,0.0,1.0); }

// Match the nine swept blades and fixed guard of frontline_boxes.metal.
vec3 turbine(vec2 q,vec2 slope,float aa,int index,vec3 casing,
             inout vec3 n,inout float rough,inout vec2 finish) {
    vec4 rotor=rotors[index],holes=rotors[index+2];
    uint strainBits=caseWear[3][2+index];
    vec2 wobble=index==0?rotors[4].xy:rotors[4].zw;
    float radius=length(q);
    bool struck=rotor.z>=0.;
    bool stalled=rotor.w!=-1.;
    if(radius>.698){
        if(stalled && abs(radius-.727)<.015)casing*=.19;
        return casing;
    }
    if(radius<.122 && !stalled)return casing;
    // The fixed grille tears at the impact sites. A seized shaft takes the
    // center plate with it, tearing open the guard between the two strikes.
    float tear=1.;
    vec2 guardPoint=q;
    vec2 v=q+.070*slope;
    if(struck){
        v+=wobble;
        vec2 delta=q-holes.xy;
        if(rotor.w>=0. && distance(q,holes.zw)<length(delta))delta=q-holes.zw;
        tear=length(delta)-(stalled?.225:.137);
        if(stalled){
            tear=min(tear,radius-.324);
            // Bearing drops out of true as the impeller winds down.
            v+=vec2(.03,.065);
        }
        float buckle=1.-smoothstep(-.02,.19,tear);
        vec2 kink=sin(q.yx*vec2(39.,58.)+q*24.);
        guardPoint+=buckle*(.012*kink-.15*delta);
        tear+=.037*kink.x+.023*kink.y+.012*sin(q.x*113.+q.y*91.);
    }
    float r=max(length(v),.001);
    vec2 radial=v/r;
    float span=saturate1((r-.15)/.526);
    // Integrate half a frame of travel. A stopped blade has no motion blur.
    float speed=rotor.y;
    float angle=atan(radial.y,radial.x)-.55*(span*sqrt(span)*.6+span*sqrt(sqrt(span))*.4);
    float pitch=angle*(9.0/(2.0*3.14159265))-rotor.x+.5;
    float blade=fract(pitch)-.5;
    float chord=.375-.0875*span;
    float width=min(.24,speed*.25+1.43*aa/max(.15,r));
    float cover=1.0-smoothstep(chord-width,chord+width,abs(blade));
    float t=saturate1(.5+.5*blade/chord);
    float lip=1.0-smoothstep(0.0,.14,t);
    vec2 bend=vec2(-radial.y,radial.x)*(.12+.46*t-.46*lip)-radial*(.31*t);
    float steel=(.45+.52*(1.0-t)+.88*lip)*(.62+.38*span);
    cover*=1.0-smoothstep(.675-aa,.675+aa,r);
    if(struck){
        float slot=floor(pitch);
        slot-=9.0*floor(slot/9.0);
        // Three bits per blade. The same strain travels with the
        // impeller during run-down and remains after it stops.
        float strain=float((strainBits>>(3u*uint(slot)))&7u)/7.;
        bend+=radial*(strain*span*(.35+.65*t));
        bool snapped=slot==rotor.z || slot==rotor.w || strain>.52 || (stalled && strain>.27);
        if(snapped || stalled || strain>0.){
            float reach=snapped?.32-.14*strain:(stalled?.56:.71)-.21*strain;
            float fracture=reach+.072*sin(5.*slot)+.13*blade+
                           .026*sin(33.*blade)+.014*sin(62.*blade);
            cover*=1.-smoothstep(fracture-aa,fracture+aa,r);
            if(stalled){
                steel*=.24+.39*span;
                bend+=radial*(.48*sin(slot*3.+t));
            }
            steel+=1.18*smoothstep(fracture-.014,fracture,r);
        }
    }
    float hub=1.0-smoothstep(.17-aa,.17+aa,r);
    float shade=mix(.034,steel,cover);
    shade=mix(shade,.48+.4*radial.y,hub);
    bend=mix(bend*cover,radial*.65,hub);
    // The broken cap exposes a recessed stator, copper windings and a
    // short steel spindle. The spindle projects in front of the coils.
    vec3 alloy=vec3(1.12,.94,.77);
    if(stalled && r<.18){
        vec2 motor=v+.043*slope;
        float bore=length(motor);
        float winding=1.-smoothstep(.022,.029,abs(bore-.118));
        float sector=atan(motor.y,motor.x)*(8./3.14159265);
        float rib=edge(sector);
        float bundle=.67+.33*sin(floor(sector)*5.);
        float strands=.78+.22*cos(bore*482.);
        float coil=winding*smoothstep(.07,.17,rib)*bundle*strands;
        float bearing=1.-smoothstep(.009,.014,abs(r-.066));
        float shaft=1.-smoothstep(.027,.032,length(v-.022*slope));
        shade=.018+.62*coil+.49*bearing+shaft*(.28+.24*radial.y);
        alloy=mix(alloy,vec3(1.17,.39,.105),coil);
        bend=radial*(bearing+.29*coil);
        bend+=vec2(-radial.y,radial.x)*coil*(fract(sector)-.5);
    }
    // The wall of the duct hides the far edge when viewed from the side.
    float wall=smoothstep(.683-aa,.693+aa,r);
    shade=mix(shade,.19-.12*radial.y,wall);
    bend=mix(bend,-radial*.78,wall);
    // Concentric wire and eight radial braces in front of the rotor.
    // Conserve their coverage as the projected wires get subpixel.
    float guardRadius=max(.001,length(guardPoint));
    float ring=edge((guardRadius-.190)/.0565)*.0565;
    float brace=edge(atan(guardPoint.y,guardPoint.x)*(4./3.14159265)-.5)*(.25*3.14159265)*guardRadius;
    float wire=min(max(ring,.19-guardRadius),brace*.72);
    float aaWire=max(.0035,aa);
    float guard=saturate1((aaWire+.0035-wire)/aaWire)*(.0035/aaWire);
    guard*=smoothstep(-aaWire,aaWire,tear);
    float wireLight=(1.65+.52*q.y/max(radius,.001))*(stalled?.58:1.);
    wireLight*=.27+.73*smoothstep(.018,.16,tear);
    vec3 body=mix(shade*alloy,wireLight*vec3(1.12,.94,.77),guard);
    vec2 tilt=mix(bend,vec2(0,.28),guard);
    n=normalize(normal+vec3(0,tilt.y,tilt.x));
    rough=.44-.16*guard;
    finish=vec2(.42+.35*guard,.85);
    return body*vec3(.39,.40,.42);
}

// Local diffuser coordinates and slot, in the same order as wall_lens().
// A single puncture retains its precise offset. Once several sections have
// separated, shade the nearest broken one, including on reflected rays.
float tearCentre(uint code,float x,float L,bool multi) {
    if(!multi)return clamp((float(code)-128.0)*.014,.102-L,L-.102);
    float best=3.0*L;
    for(uint i=0u;i<8u;i++){
        if((code&(1u<<i))==0u)continue;
        float centre=(float(i)-3.5)*(L-.102)/3.5;
        if(abs(centre-x)<abs(best-x))best=centre;
    }
    return best;
}

// Bilinear interpolation on the same two rows of four as the impact graph.
float panelStress(vec2 q,uint state) {
    float x=clamp(1.5+q.x*(1.5/.30369),0.0,3.0);
    float y=clamp(.5+q.y/.54,0.0,1.0);
    uint a=2u*uint(x);
    uint b=min(a+2u,6u);
    float lower=mix(float((state>>a)&3u),float((state>>b)&3u),fract(x));
    float upper=mix(float((state>>(a+8u))&3u),float((state>>(b+8u))&3u),fract(x));
    return mix(lower,upper,y)/3.0;
}

// Dents pull the pressed seams apart near the most heavily loaded corners.
// All six cargo cases are 1.12 m high.
float caseFinish(vec3 pos,vec4 box,uint wear,uint peeled,float aa) {
    if(wear==0u)return 1.0;
    vec2 mid=(box.xy+box.zw)*.5;
    // Expose the ribbed liner beneath a detached skin. Numbering matches
    // the lid and wall plates in debrisVertex.
    if(peeled!=0u){
        vec2 uv=clamp((pos.xz-box.xy)/(box.zw-box.xy),vec2(0.),vec2(.99999));
        bool lid=pos.y>1.119;
        bool side=min(uv.x,1.-uv.x)<min(uv.y,1.-uv.y);
        float along=side?uv.y*3.:uv.x*5.;
        uint panel=lid?uint(uv.x*4.)+4u*uint(uv.y*2.):
            8u+((side?uv.x:uv.y)>.5?8u:0u)+(side?5u:0u)+uint(along);
        if((peeled&(1u<<panel))!=0u){
            vec2 local=lid?fract(uv*vec2(4.,2.)):vec2(fract(along),pos.y/1.12);
            vec2 edgeDist=min(local,1.-local);
            float border=min(edgeDist.x,edgeDist.y);
            float rib=abs(fract(local.y*9.)-.5);
            float cavity=.12+.17*smoothstep(.30,.38,rib);
            return mix(1.3,cavity,smoothstep(.012,.038+aa,border));
        }
    }
    uint node=(pos.x>mid.x?1u:0u)+(pos.z>mid.y?2u:0u)+(pos.y>.56?4u:0u);
    float load=float((wear>>(4u*node))&15u)/15.0;
    vec2 rim=min(pos.xz-box.xy,box.zw-pos.xz);
    vec3 d=max(vec3(rim.x,rim.y,min(pos.y,1.12-pos.y)),vec3(0.0));
    float seam=min(max(d.x,d.y),min(max(d.x,d.z),max(d.y,d.z)));
    float reach=1.0-smoothstep(.16,.36+.29*load,length(d));
    float split=abs(seam-.061+.004*sin(dot(pos,vec3(87.0,107.0,91.0))));
    return 1.0-load*reach*(.28+.66*(1.0-smoothstep(.003,.003+.012*load+aa,split)));
}

struct Strip {
    vec2 q;
    vec2 extent;
    uint slot;
};

Strip wallStrip(float u, vec2 axis) {
    float pitch=(axis.y-axis.x)/max(1.0,lamp.x);
    int slot=int(clamp(floor((u-axis.x)/pitch),0.0,max(0.0,lamp.x-1.0)));
    float middle=axis.x+(float(slot)+.5)*pitch;
    vec3 profile=lamp.yzw;
    if(lamp.x==0.0 || (block==45 && normal.x>.5 && abs(u)<12.4)) {
        float col=floor(u*.922);
        middle=(col+.5)/.922;
        slot=int(col-(block==45 ? -16.0 : floor(axis.x*.922)));
        profile=vec3(2.64,min(.447,min(middle-axis.x,axis.y-middle)-.06),.073);
    } else if(block==45 && normal.x>.5 && u>=12.4) slot+=21;
    vec2 q=vec2(u-middle,point.y-profile.x);
    if(profile.z<0.0) q=q.yx;
    return Strip(q,vec2(profile.y,abs(profile.z)),uint(clamp(slot,0,31)));
}

// Each ceiling bay has two independently powered tubes.
Strip ceilingStrip(vec2 xz) {
    ivec2 cell=ivec2(floor(xz/vec2(5,6)+vec2(0,.5)));
    cell.y=clamp(cell.y,-3,3);
    vec2 q=xz-(vec2(cell)+vec2(.5,0))*vec2(5,6);
    int bit=((cell.y+3)*8+cell.x+4)*2+(q.x>=0.0 ? 1 : 0);
    return Strip(vec2(q.y,abs(q.x)-.125),vec2(1.39,.112),uint(bit));
}

// A zero offset means the supply failed with the glass intact.
float puncture(Strip strip, uint first) {
    uint i=first+strip.slot;
    uint offset=(uint(lenses[i/16u][(i/4u)%4u])>>(8u*(i%4u)))&255u;
    if(offset==0u) return 0.0;
    bool multi=(torn[i/128u][(i/32u)%4u]&(1u<<(i%32u)))!=0u;
    vec2 q=strip.q-vec2(tearCentre(offset,strip.q.x,strip.extent.x,multi),0);
    if(multi)q.x=max(0.,abs(q.x)-strip.extent.x*.14);
    return 1.0-smoothstep(.018,.035,length(q));
}

#ifdef RADIANCE
// Keep the learned paint, housing and clips. Compress only the dead
// diffuser's highlights, tapering its local spill back to the original wall.
// The fifth overhead circuit word covers the six gantry lamps followed
// by eleven canopy lamps. Their damage offsets begin after the 4 banks.
Strip hangingStrip(bool canopy) {
    vec2 q=canopy ? vec2(point.z,point.x+14.13) : vec2(point.x-8.63,abs(point.z)-2.26);
    float pitch=canopy ? 2.27 : 2.34;
    float slot=round(q.x/pitch);
    q.x-=pitch*slot;
    return Strip(q,vec2(.41*pitch,.109),uint(slot+(canopy?11.0:point.z>0.0?4.0:1.0)));
}

vec3 failedStrip(vec3 rgb, Strip strip, uint first) {
    vec2 d=abs(strip.q)-strip.extent;
    float gap=length(max(d,vec2(0)));
    if(gap>=.48 || strip.extent.x<.17) return rgb;
    // Taper before the next cabinet column or the other half of a bank.
    float spill=(1.0-smoothstep(0.0,.48,gap))*(1.0-smoothstep(0.0,.09,d.x));
    float lens=1.0-smoothstep(-.012,.025,max(d.x,d.y));
    if(first==0u) {
        spill*=smoothstep(-.125,-.03,strip.q.y);
        lens*=smoothstep(-.125,-.10,strip.q.y);
    }
    float peak=max(rgb.x,max(rgb.y,rgb.z));
    vec3 glass=rgb/(1.0+peak*32.0);
    glass*=1.0-.94*puncture(strip,first);
    return mix(rgb*(1.0-.52*spill*spill),glass,lens);
}
#endif

// The first three charts in volume.c hold eight frames and a legacy
// shattered frame each. Play the readout forward and back until impact.
vec3 picture(vec2 q, int column, int tick, float facing) {
    if(normal.x>.5 || normal.z<-.5) q.x=-q.x;
    vec2 uv=q/vec2(.60,.52)+.5;
    int phase=tick/12%14;
    int frame=min(phase,14-phase);
#ifdef RADIANCE
    if(radiance) {
        int slice=(column%3)*9+frame;
        ivec3 chart=ivec3(256,224,slice*256*224);
        vec4 code=fieldCode(uv*vec2(chart.xy),chart);
        return decode(code,vec4(0))*(.74+.26*facing);
    }
#endif
    // A simple instrument on the material-only path, with the same bezel
    // and shot bounds even if the radiance model is unavailable.
    vec3 ink=column%3==0 ? vec3(.04,.46,.91) :
             column%3==1 ? vec3(1,.46,.1) : vec3(.03,.8,.67);
    float bar=floor(uv.x*13.0);
    float level=.46+.16*sin(bar*1.5+float(frame)*.32);
    float graph=step(.22,uv.y)*step(uv.y,level)*step(.12,fract(uv.x*13.0));
    float labels=step(abs(uv.y-.87),.023)+step(abs(uv.y-.12),.012);
    return vec3(.006,.018,.031)+ink*(.56*graph+labels);
}

uint wreckWord(int at) {
    return uint(wrecks[at/4][at%4]);
}

float noiseAt(vec2 q) {
    vec3 a=fract(q.xyx*.1031);
    a+=dot(a,a.yzx+33.33);
    return fract((a.x+a.y)*a.z);
}

// The same nine-sided opening as wreckGap in lcd.metal. Most fragments
// are outside the reach of this hit and need no polygon evaluation.
float glassEdge(vec2 d,float r,float angle,float reach,float pick) {
    if(r>1.5*reach)return r-1.45*reach;
    float phase=fract(pick*7.);
    vec2 corner=floor((angle*.159155+.5+phase)*9.)+vec2(0,1);
    vec2 turn=(corner/9.-.5-phase)*6.283185;
    vec2 ends=reach*(.5+.95*vec2(noiseAt(vec2(mod(corner.x,9.),pick)),
                                 noiseAt(vec2(mod(corner.y,9.),pick))));
    vec2 a=ends.x*vec2(cos(turn.x),sin(turn.x));
    vec2 side=ends.y*vec2(cos(turn.y),sin(turn.y))-a;
    return dot(d-a,normalize(vec2(side.y,-side.x)));
}

// A thin torn diffuser in front of the two boards. The recess is 52 mm
// deep, so the visible tracks shift behind the hole as the player moves.
vec3 behindGlass(vec2 q,vec2 slope,float gap,float seed,int hits,float aa) {
    float fray=.5+.5*sin(q.x*173.+2.3*sin(q.y*131.)+seed*40.);
    float film=(.007+.017*fray)*clamp((7.5-float(hits))*.2,0.,1.);
    if(-gap<film)return vec3(.066,.081,.093)*(.48+.52*fray);
    vec2 b=q+slope*.052;
    vec2 logic=b+vec2(.09,.015),supply=b-vec2(.172,-.045);
    vec3 plate=vec3(.022,.027,.033);
    if(all(lessThan(abs(logic),vec2(.152,.178)))) {
        vec2 at=abs(fract(logic/.061)-.5)*.061;
        float kind=noiseAt(floor(logic/.061)+3.7);
        vec2 size=vec2(.011,.009)+vec2(.013,.014)*fract(kind*vec2(7,13));
        float part=max(at.x-size.x,at.y-size.y);
        float trace=1.-smoothstep(.1,.24,abs(fract(logic.y*58.)-.5));
        plate=vec3(.004,.019,.01)+vec3(.005,.01,.005)*trace*(1.-smoothstep(.0014,.005,aa));
        if(kind>.38 && part<.0032)plate=part>0.?vec3(.067,.074,.078):vec3(.003);
    } else if(all(lessThan(abs(supply),vec2(.084,.142)))) {
        float r=length((fract(supply/.049)-.5)*.049);
        plate=r<.0145?vec3(.06,.074,.08):vec3(.034,.012,.004);
    }
    return plate*smoothstep(0.,.024,-gap);
}

// The glass is measured in metres in the physical face orientation, even
// on the two faces whose readouts are mirrored. Signed hits use 2.5 mm steps.
vec3 damagedGlass(vec3 rgb, vec2 q, vec2 slope, int record, int hits, float aa) {
    float grit=noiseAt(floor(q*920.0));
    uint key=wreckWord(record)&2047u;
    float seed=noiseAt(vec2(key/32u,key%64u));
    int index=record/5;
    uint state=stress[index/8][(index/2)%4]>>uint(16*(index%2));
    float strain=panelStress(q,state);
    float crack=0.0, gap=1.0, nearest=1.e9, localCrack=0.;
    for(int i=0;i<hits;i++) {
        int pair=int(wreckWord(record+1+i/2))>>(16*(i%2));
        vec2 at=vec2((pair<<24)>>24,(pair<<16)>>24)*.0025;
        vec2 d=q-at;
        float r=length(d);
        float a=atan(d.y,d.x+.000001);
        float radius=.019+.044*strain+.0085*float(hits)+.0115*float(hits-1-i);
        if(hits>1)gap=min(gap,glassEdge(d,r,a,radius,seed+.618*float(i)));
        // Keep the first fracture and the closest subsequent one. Repeated
        // hits in one place should not pile up eight copies of the glint.
        if(r>=nearest)continue;
        nearest=r;
        float pick=fract(seed+.382*float(i));
        float spoke=a*2.387324+pick*6.0;
        float k=noiseAt(vec2(floor(spoke),pick));
        float kink=.08*edge(21.0*r+k)+.037*edge(58.0*r+k);
        float ray=(fract(spoke)-.18-.64*k+kink+.071*sin(r*42.0+k*92.0))*r*.419;
        float branch=abs(ray-(r-.036-.07*k)*(.2+.5*k));
        float arc=log(max(r,.003))*3.6+.22*edge(spoke+.21)+.19*sin(a*7.0);
        float scratch=edge(arc)*r*.27;
        float glint=1.0-smoothstep(.00005,.00043+aa,min(abs(ray),branch+.0014*k));
        glint=max(glint,(1.0-smoothstep(.0001,.00037+aa,scratch))*
                  (1.0-smoothstep(.038,.04+.185*k,r)));
        glint*=1.0-smoothstep(.05+.35*k,.12+.46*k,r/(.68+1.32*strain));
        // The crushed centre traps light even before any glass falls out.
        if(hits==1)glint*=smoothstep(.018,.035,r+.005*grit);
        localCrack=glint*(.044+.19*k+.18*grit);
        if(i==0)crack=localCrack;
        if(hits==1) {
            // Failed driver columns and a pool of leaking liquid crystal.
            vec2 band=floor(d*vec2(660,810));
            float x=noiseAt(vec2(band.x,pick)), y=noiseAt(vec2(pick,band.y));
            vec3 fault=step(vec3(.949,.957,.927),vec3(x,y,x))*.25;
            if(d.y>0.0 && abs(d.x)<.083) rgb*=.22;
            if(d.y<-.009 && d.y>-.044) rgb*=.06;
            rgb+=fault*(1.0-smoothstep(.012,.101,min(abs(d.x),abs(d.y))));
            float ink=.052+.013*sin(7.0*a+pick)+.007*cos(13.0*a);
            rgb*=smoothstep(ink,ink+.017,r+.009*grit);
        }
    }
    if(hits>5){
        vec2 lip=vec2(.30435,.27)-abs(q);
        float along=(lip.x<lip.y?q.y:q.x+1.)*21.+seed*9.;
        float tooth=(1.-abs(fract(along)*2.-1.))*noiseAt(vec2(floor(along),seed));
        float left=float(8-hits);
        gap=min(gap,.002+.024*left+(.034+.022*left)*tooth-min(lip.x,lip.y));
    }
    vec3 inside=vec3(0.);
    if(gap<aa)inside=behindGlass(q,slope,gap,seed,hits,aa);
    vec3 chip=vec3(.59,.8,.91)*max(max(crack,localCrack),(.1+.34*grit*grit)*
                    (1.0-smoothstep(.0006,.0026+aa,abs(gap))));
    return mix(inside,rgb+chip,smoothstep(-aa,aa,gap));
}

vec3 monitor(vec2 q, vec2 slope, int column, float facing, float aa) {
    int row=int(panel.z);
    uint bit=1u<<uint(column%32);
    bool brokenGlass=(screens[row][column/32]&bit)!=0u;
    bool dark=(blackouts[row][column/32]&bit)!=0u;
    int record=0, hits=0, tick=readout.x;
    if(brokenGlass) {
        uint key=uint(row*64+column);
        for(int i=0;i<readout.y;i++) {
            uint head=wreckWord(5*i);
            if((head&2047u)!=key) continue;
            record=5*i;
            hits=int((head>>11u)&15u);
            tick=int(head>>16u);
            break;
        }
    }
    vec3 glass=vec3(.004,.006,.009)*(.5+pow(1.0-facing,4.0));
    vec3 rgb=dark ? glass : picture(q,column,tick,facing);
    return hits==0 ? rgb : damagedGlass(rgb,q,slope,record,hits,aa);
}

// The fan housing and coolant bank occupy separate rows of Machines.
// Use the same face interval and atlas coordinates in either lighting mode.
bool moduleFace(float span,float rim) {
    return (block==10 || block==11) && abs(normal.y)<.1 &&
           span>2.72 && rim>.16 && point.y<2.;
}
vec2 moduleTile(float u,vec2 fanPoint) {
    bool fan=block==10;
    float x=fan?fanPoint.x:u,y=fan?fanPoint.y+1.:point.y;
    return vec2((fract(x*.573+.5)-.5)*640./.573+606.5,
                (1.9-clamp(y,.1,1.9))*(fan?640.:408.9)+(fan?48.:1264.));
}
float coolantGlow(float u,float aa) {
    float x=(fract(u*.573+.5)-.5)*1.745;
    float d=abs(point.y-1.47);
    return (1.2-12.*d)*(1.-smoothstep(-aa,aa,max(d-.05,abs(x)-.74)));
}

void main() {
    vec3 camera=vec3(p[0].x,1.5+p[4].z,p[0].y);
    vec3 view=normalize(camera-point);
    float dist=length(camera-point);
#ifdef RADIANCE
    if(projection==-1) {
        color=vec4(block==43 ? 1. : 0.);
        return;
    }
    if(projection==1) {
        view=secondary.xyz;
        dist=secondary.w;
    }
#endif
    bool ground=block==43 || (block==46 && normal.y>.9);
    bool ceiling=block==44;
    bool side=abs(normal.x)>.5;
    bool top=abs(normal.y)>.5;
    bool cargo=block==2 || block==3 || (block>=36 && block<=39);
    float seamTint=1.;
    if(cargo){
        int i=block<4?block-2:block-34;
        seamTint=caseFinish(point,bounds,caseWear[i/4][i%4],caseWear[2+i/4][i%4],clamp(dist*.0007,.0003,.024));
    }
    bool gate=block==42;
    vec2 axis=side ? bounds.yw : bounds.xz;
    float span=axis.y-axis.x;
    float u=side ? point.z : point.x;
    float center=u-(axis.x+axis.y)*.5;
    float height=point.y;
    bool module=moduleFace(span,span*.5-abs(center));
    bool machine=module || block==16 || block==17;
    vec2 st=top ? point.xz : vec2(u,height);
    float tile=ground ? (block==46 ? 3.0 : 1.0) : ceiling ? 2.0 : cargo ? (top ? 9.0 : 8.0) :
        machine ? 11.0 : gate ? 5.0 : height>3.21 ? 6.0 : 0.0;
    vec3 coords=vec3(st/(ground ? 3.0 : 2.5),tile);
    vec2 fanPoint=vec2(point.z-sign(point.z)*.795,height-1.0)/.912;
    bool rotorFace=module && block==10;
    float oriented=center*sign(normal.x-normal.z);
    if(module)coords.xy=moduleTile(oriented,fanPoint)/2048.;
    vec4 base=texture(colors,coords), data=texture(details,coords);
    vec2 slope=(data.rg-.502)*.72;
    vec3 n=normalize(normal+(top ? vec3(slope.x,0,slope.y) :
        side ? vec3(0,slope.y,slope.x) : vec3(slope,0)));
    vec3 cool=vec3(.066,.57,1.12), warm=vec3(1.35,.41,.06);
    vec3 team=point.z<0.0 ? cool : warm;
    vec3 lightColor=point.z<0.0 ? vec3(.73,.88,1.1) : vec3(1.18,.82,.6);
    vec3 emission=vec3(0);
    vec3 tint=vec3(.8,.87,.97);
    float contact=1.0;
    if(ground) {
        for(int i=0;i<6;i++) {
            vec2 q=point.xz-feet[i];
#ifdef RADIANCE
            if(radiance && layer==0 && projection==0) {
                if(dot(q,q)<4.){
                    vec2 tap=clamp(q*.25+.5,vec2(.5/80.),vec2(1.-.5/80.));
                    contact=min(contact,textureLod(casterAtlas,(vec2(i%3,i/3)+tap)/vec2(3,2),0.).r);
                }
            }else
#endif
            contact*=1.0-.79*exp(-dot(q,q)*3.8);
        }
    }
    float facing=min(abs(dot(view,normal)),1.0);
    if(layer==0 && (panel.x|panel.y)!=0u && abs(height-1.51)<=.27) {
        int column=int(floor(u*.922))+24;
        vec2 q=vec2((fract(u*.922)-.5)/.922,height-1.51);
        if(abs(q.x)<=.28/.922 && (panel[column/32]&(1u<<uint(column%32)))!=0u) {
            vec2 slope=-vec2(side?view.z:view.x,view.y)/max(.12,facing);
            color=display(monitor(q,slope,column,facing,clamp(dist*.0007,.0005,.008)));
            if(projection!=0)color.a=projection==1?1.:linearTarget?dist:dist/64.;
            return;
        }
    }
#ifdef RADIANCE
    if(radiance && layer==0 && chartImage.x>1) {
        bool moving,lens;
        vec3 rgb=radianceAt(st,view,dist,contact,moving,lens)*seamTint;
        if(!lens && broken!=0u) {
            Strip strip=wallStrip(u,axis);
            if((broken&(1u<<strip.slot))!=0u)
                rgb=failedStrip(rgb,strip,firstLens);
        } else if(!lens && overhead!=0u && normal.y<-.9 && (chartMeta.z==24 || chartMeta.z==28)) {
            Strip strip=hangingStrip(chartMeta.z==28);
            if((overhead&(1u<<strip.slot))!=0u)
                rgb=failedStrip(rgb,strip,128u);
        } else if(!lens && ceiling && any(notEqual(banks,uvec4(0)))) {
            Strip strip=ceilingStrip(point.xz);
            if((banks[strip.slot/32u]&(1u<<(strip.slot%32u)))!=0u)
                rgb=failedStrip(rgb,strip,0u);
        }
        if(projection==0 && block==43)rgb=floorFinish(rgb,view,dist,facing,contact);
        if(projection==0)rgb=airLight(rgb,view,dist);
        color=display(rgb);
        int id=chartMeta.z;
        bool live=moving || rotorFace || id==1 || id==22 || id==8 || id==23 || cargo ||
            (chartMeta.y==1 && abs(height-1.51)<.44) || contact<.9999;
        if(projection==1)color.a=1.;
        else if(projection>=2)color.a=linearTarget?dist:dist/64.;
        else if(block==43)color.a=1.; // ground, never a temporal sample
        else if(!live)color.a=float(id*3+(side?0:top?1:2))/255.0;
        return;
    }
#endif
    float ao=(.55+.45*data.b)*contact;
    int mat=4;
    vec2 bay=mod(point.xz+vec2(3,3.5),vec2(6,7))-vec2(3,3.5);
    vec2 cell=abs(bay);
    if (ground) {
        mat=0;
        tint=clamp(base.rgb*vec3(29,33,37),.3,2.2);
        tint*=vec3(.6,.55,.47);
        float drain=abs(abs(point.z)-17.1);
        if(drain<.135) tint*=.07+.33*step(.44,fract(point.x*13.0));
        float joint=min(edge(point.x/1.5),edge(point.z/1.5));
        tint*=1.0-.68*line(joint,.005);
        float paint=max(line(abs(point.x)-4.51,.047),line(abs(point.z)-13.76,.046));
        if (abs(point.z)>16.45) paint=max(paint,line(abs(point.x)-5.74,.043));
        tint=mix(tint,team*4.6,paint*.84);
        if (abs(point.z) > 16.45 && abs(point.x)<3.7) {
            float warning=line(abs(point.z)-16.89,.14);
            tint=mix(tint,vec3(3.8,1.72,.12),warning*step(.48,fract((point.x+point.z)*2.6)));
        }
        ao*=.38+.62*smoothstep(0.0,.85,min(18.0-abs(point.x),21.0-abs(point.z)));
    } else if (ceiling) {
        mat=0;
        tint=clamp(base.rgb*vec3(5,7,9),.13,1.4);
        tint*=1.0-.77*line(edge(st.x*.55),.047);
        if(cell.y>3.32 || cell.x>2.89) tint*=.24;
        Strip strip=ceilingStrip(point.xz);
        vec2 q=vec2(strip.q.x,strip.q.y+.125);
        tint*=1.0-.84*box(q,vec2(1.51,.32));
        if((banks[strip.slot/32u]&(1u<<(strip.slot%32u)))==0u) {
            float tube=box(strip.q,vec2(1.34,.081));
            emission=lightColor*(5.0*tube+.18*exp(-dot(q,q)*.75));
        } else tint*=1.0-.95*puncture(strip,0u);
    } else if (cargo || machine) {
        mat=1;
        tint=base.rgb*1.55;
        if(module && block==11){
            // The standalone fallback compiles without the lighting library.
            vec3 band=point.x< -12.45?vec3(.27,.50,1):vec3(.018,.94,.72);
            emission=band*coolantGlow(oriented,clamp(dist*.93/resolution.x,.0003,.024));
        }
        if(rotorFace) {
            vec2 finish=vec2(0,1);
            tint=turbine(fanPoint,-view.zy/max(.04,abs(view.x)),max(.0001,dist*.76/resolution.x),
                         point.z>0.0 ? 1 : 0,tint,n,base.a,finish);
            ao*=finish.y;
            if(rotors[point.z>0.0 ? 1 : 0].w==-1.0)
                emission=vec3(1,.36,.018)*.68*line(length(fanPoint)-.727,.011);
        }
    } else if (gate) {
        mat=5;
        tint=base.rgb*vec3(4.6,4.3,4.1);
        tint*=1.0-.62*line(edge(height*5.0),.05);
        if(abs(height-1.4)<.14) tint=mix(vec3(.05),vec3(1.2,.54,.01),step(.5,fract((u+height)*2.1)));
        emission=vec3(1.8,.1,.005)*line(height-2.8,.036);
    } else {
        float rim=span*.5-abs(center);
        float panel=edge(center/1.22);
        float seam=min(panel,edge(height/1.34));
        float wear=clamp((base.g-.095)*12.0,.0,1.0);
        vec3 concrete=clamp(base.rgb*vec3(4.75,4.94,5.71),.12,2.1);
        tint=concrete;
        bool start=block==18 || block==19;
        bool baySign=side && (block==22 || block==23 || block==20 || block==21);
        float ink=0.0;
        if (height<1.30 || abs(height-1.414)<.033 || (start && !side) ||
            (baySign && abs(center)<1.22 && height<2.58))
            tint*=mix(vec3(1),team*1.95,wear);
        if(start && !side) {
            float glyph=min(arrowDistance(vec2(abs(u)-2.36,height-1.68)),
                1.58*bayNumberDistance(vec2(center*sign(-normal.z),height-1.77)/1.58,point.z>0.0));
            ink=1.0-smoothstep(-.004,.004,glyph);
        }
        if(baySign && abs(center)<1.22) {
            float glyph=bayNumberDistance(vec2(center*sign(normal.x),height-1.78),point.z>0.0);
            ink=1.0-smoothstep(-.004,.004,glyph);
        }
        tint=mix(tint,vec3(3.18,3.0,2.72),ink*wear);
        tint*=1.0-.59*line(seam,.003);
        float bolt=length(vec2(panel*1.22,edge(height/1.34)*1.34)-.064);
        tint*=1.0-.81*line(bolt,.014);
        if(height>3.21) {
            mat=0;
            tint=vec3(.78,.93,1.04)*(.5+3.1*base.r)*(.69+.23*cos(u*32.0));
        }
        if(height<.14 || abs(height-3.07)<.14) tint*=.13;
        if(rim<.145) {
            tint=vec3(.07,.082,.10);
            if(rim<.116 && height<1.34 && fract((height+sign(center)*rim*.69)*2.5)<.48)
                tint=vec3(2.7,1.66,.09);
        }
        ao*=.26+.74*smoothstep(0.0,.65,height);
        ao*=.68+.32*smoothstep(.0,.2,span*.5-abs(center));
    }
    if (firstLens!=0u && !cargo) {
        Strip strip=wallStrip(u,axis);
        vec2 d=abs(strip.q)-strip.extent;
        if(max(d.x,d.y)<.045) tint=vec3(.08);
        if((broken&(1u<<strip.slot))==0u) {
            float tube=box(strip.q,strip.extent*vec2(1,.55)-vec2(.058,0));
            float halo=exp(-length(max(d,vec2(0)))*6.0);
            vec3 lampColor=block==45 || block==16 || block==17 ? vec3(1,.6,.23) : lightColor;
            emission+=lampColor*(3.1*tube+.25*halo);
        } else tint*=1.0-.95*puncture(strip,firstLens);
    }
    vec3 light=vec3(-bay.x,5.32-height,-bay.y);
    float falloff=1.0/(1.0+.09*dot(bay,bay));
    vec3 l=normalize(light);
    float diffuse=(.12+.78*max(0.0,dot(n,l)))*falloff;
    float spec=pow(max(0.0,dot(n,normalize(l+view))),mix(108.0,9.0,base.a))*falloff;
    float fill=.26+.25*falloff+.11*max(n.y,0.0);
    vec3 incident=vec3(.22,.269,.35)*fill+lightColor*diffuse;
    incident+=p[2].z*vec3(1.68,.57,.11)/(1.0+dist*dist*.48);
    vec3 rgb=material(mat,fill,diffuse,spec*.23)*tint*incident;
    rgb+=spec*lightColor*(1.0-base.a)*.33;
    if(ground) {
        vec3 r=reflect(-view,n);
        vec2 shift=point.xz+r.xz*(5.4-height)/max(.04,r.y);
        vec2 mirror=mod(shift+vec2(3,3.5),vec2(6,7))-vec2(3,3.5);
        rgb+=lightColor*exp(-dot(mirror*vec2(1.7,.7),mirror*vec2(1.7,.7)))*.22*(1.0-base.a);
    }
    rgb=mix(rgb*ao*seamTint+emission,vec3(.144,.166,.19),dist*.006);
    if(layer==0) {
        color=display(rgb);
        if(projection!=0)color.a=projection==1?1.:linearTarget?dist:dist/64.;
        else if(block==43)color.a=1.;
        return;
    }
    if(layer==1) rgb=pow(base.rgb,vec3(.4545));
    if(layer==2) rgb=.5+.5*n;
    if(layer==3) rgb=vec3(base.a);
    if(layer==4) rgb=vec3(ao);
    if(layer==5) rgb=vec3(dist/35.0);
    if(layer==6) rgb=vec3(spec);
    if(layer==7) rgb=incident;
    color=vec4(rgb,1);
}
