#version 300 es
// See debris.metal. Each instance is one authoritative neu_debris_event.
layout(location=0) in vec4 hitAge;
layout(location=1) in vec4 wall;
layout(location=2) in vec4 info;
layout(location=3) in vec4 response;
uniform vec4 boundsTable[42], heights[11];
uniform vec4 p[15];
uniform bool mirrored;
flat out vec3 pieceNormal,tint;
flat out vec2 extent;
flat out float style;
out vec2 uv;
out vec3 point;
out vec2 tile;
flat out vec4 relief;

vec3 debrisRotate(vec3 v,vec3 angle){
    v.yz=rotate2(v.yz,angle.x);
    v.xy=rotate2(v.xy,angle.y);
    v.xz=rotate2(v.xz,angle.z);
    return v;
}

void main() {
    int vid=gl_VertexID;
    bool loose=info.x>0.,monitor=info.x==2.,rotor=info.x>=3.;
    const vec2 quad[6]=vec2[6](vec2(-1.0,-1.0),vec2(1.0,-1.0),vec2(-1.0,1.0),vec2(-1.0,1.0),vec2(1.0,-1.0),vec2(1.0,1.0));
    const int contacts=48*6;
    bool shadow=vid<contacts;
    int k=shadow?vid/6:(vid-contacts)/36;
    bool lamp=loose && !monitor && !rotor;
    bool chip=lamp && info.z>=8.;
    float node=chip?info.z-8.:info.z;
    int section=0;
    int id=int(wall.w);
    if(lamp){
        if(chip)k+=12;
        section=chip?int(node):k==0?int(node+.5):(k-1)%8;
    }
    if(monitor){
        // Distinct shards sample the hit cell and its horizontal and vertical neighbours.
        k+=int(info.z);
        int side=id%4;
        int adjacent=(side==3 || (side>0 && k%2==0))?id-1:id+1;
        section=k%3==0?id:k%3==1?adjacent:(id^4);
    }
    vec4 bounds=boundsTable[id];
    float height=heights[id/4][id%4];
    vec2 mid=(bounds.xy+bounds.zw)*.5;
    vec2 span=(bounds.zw-bounds.xy)*.5;
    vec3 hit=hitAge.xyz;
    float t=hitAge.w;
    int seed=id*271+int(abs(hit.x*341.0+hit.z*747.0));
    float a=vmNoise(ivec2(k,seed)), b=vmNoise(ivec2(k+91,seed)), c=vmNoise(ivec2(k+49,seed));
    vec3 halfBox,center;
    float yaw=0.0,tilt=0.0;
    vec3 paint=mix(vec3(.092,.112,.14),yardColor(mid)*vec3(.085,.115,.16),.54);
    vec3 base=paint*(.81+.42*b);
    // A single vane breaks free on a glancing hit. Bearing failure
    // scatters several more vanes, guard wires and bits of copper.
    bool vane=rotor && (k==0 || (info.x==4. && k<4));
    if(rotor){
        center=hit+wall.xyz*(.04+.05*c);
        center.yz+=vec2(a-.5,b-.5)*.18;
        tilt=1.57;
        yaw=1.57;
        if(vane){
            halfBox=vec3(.112+.06*b,.004,.046+.027*c);
            base=vec3(.19,.18,.16)*(.67+a);
        }else if(k<15){
            halfBox=vec3(.04+.055*a,.003,.003);
            base=vec3(.22,.23,.25);
        }else{
            halfBox=vec3(.006+.018*b,.002,.004+.008*a);
            base=k%5==0?vec3(.46,.14,.035):vec3(.098,.102,.12);
        }
    }else if(loose){
        // Thin diffuser splinters, bent clips and the two snapped end pieces.
        vec3 normal=wall.xyz;
        vec3 tangent=vec3(0.0);
        tangent[int(info.y)]=1.;
        float shift=lamp?(float(section)-node)*.024+(b-.5)*.017:(b-.5)*.135;
        center=hit+normal*(.046+.019*c)+tangent*shift;
        halfBox=k<2?vec3(.047+.032*a,.0035,.023):
            vec3(.007+.026*a,.0014+.001*c,.003+.012*b);
        tilt=1.57*(1.-abs(normal.y));
        yaw=abs(tangent.y)>.5?0.:atan(tangent.z,tangent.x);
        base=k%9==4?vec3(.18,.15,.13):vec3(.52,.72,.81)*(.48+b*.55);
        if(monitor){
            // Sheets and slivers of dark glass, torn white diffuser and
            // chips of circuit board, from all over the hole.
            center+=tangent*((b-.5)*.11)+vec3(0.0,(a-.5)*.17,0.0);
            center+=tangent*((float(section%4)-float(id%4))*.048)
                   +vec3(0,(float(section/4)-float(id/4))*.073,0);
            halfBox=k<4?vec3(.022+.036*a,.0017,.014+.024*c):
                vec3(.005+.024*a*a,.0012+.001*c,.003+.014*b);
            base=k%6==1?vec3(.03,.115,.06):k%6==3?vec3(.50,.55,.58):vec3(.045,.055,.072);
        }
    }else if(k<8){
        vec2 tile=span/vec2(4.0,2.0);
        halfBox=vec3(tile.x,.026,tile.y);
        center=vec3(0.0,height-halfBox.y,0.0);
        center.xz=mid+tile*vec2(float(k%4)*2.0-3.0,float(k/4)*2.0-1.0);
    }else if(k<24){
        int panel=(k-8)%8;
        bool side=panel>=5;
        float signFace=k<16?-1.0:1.0;
        float count=side?3.0:5.0;
        float pitch=(side?span.y:span.x)/count;
        halfBox=vec3(pitch*.99,.024,(height-.079)*.5);
        center=vec3(0.0,height*.5,0.0);
        vec2 offset=vec2(pitch*(2.0*float(side?panel-5:panel)+1.0-count),((side?span.x:span.y)-.025)*signFace);
        center.xz=mid+(side?offset.yx:offset);
        tilt=signFace*1.5707963;
        yaw=side?1.5707963:0.0;
    }else if(k<32){
        bool side=(k&2)!=0;
        vec2 offset=vec2(0.0,((side?span.x:span.y)-.056)*(((k&1)!=0)?1.0:-1.0));
        center=vec3(0.0,k<28?.075:.889,0.0);
        center.xz=mid+(side?offset.yx:offset);
        halfBox=vec3((side?span.y:span.x)*(.46+.31*b),.029,.049);
        yaw=side?1.5707963:0.0;
        base=vec3(.023,.027,.035);
    }else{
        center=vec3(0.0,.33+.58*a,0.0);
        center.xz=mid+span*vec2(2.0*c-1.0,((k&1)!=0)?1.:-1.);
        halfBox=vec3(.032+.065*b,.012,.019+.038*c);
        base=k%4==0?vec3(.48,.18,.01):vec3(.23,.251,.26);
    }
    // The eight responses are in the same order as fracture.c. Read the
    // nearest corner, diffuser section or LCD cell before moving any of the pieces.
    float energy=.5;
    if(!rotor){
        if(!loose)section=(center.x>mid.x?1:0)+(center.z>mid.y?2:0)+(center.y>=height*.5?4:0);
        int pairCode=int(response[section/2]);
        energy=float((pairCode>>((section&1)*8))&255)/255.;
        // The loaded side releases first. Keep the delay short enough
        // that a player can move through the opening immediately.
        t=max(0.,t-(loose?.065:.115)*(1.-min(1.,energy*1.6)));
    }
    // One strip remains attached until the bent clip gives way.
    // Compute the release pose at the same tick for every observer, then
    // integrate its free fall from there, like the other fragments.
    bool strip=lamp && k==0;
    vec3 hinge=vec3(0.0);
    if(strip){
        vec3 outward=wall.xyz;
        vec3 along=vec3(0.0);
        along[int(info.y)]=info.z>3.5?-1.:1.;
        bool upright=abs(along.y)>.5;
        float release=.68-.4*energy;
        float elapsed=min(t,release);
        float swing=1.37*(1.-cos(11.*elapsed)*exp(-4.2*elapsed));
        vec3 horizontal=upright?outward:along;
        float angle=upright?1.56-.68*sin(8.*elapsed)*exp(-1.7*elapsed):swing;
        vec3 pivot=hit+outward*.047+(upright?vec3(0.0,.125,0.0):along*.166);
        halfBox=vec3(.121,.006,.022);
        yaw=atan(-horizontal.z,-horizontal.x);
        if(upright)yaw+=3.14159;
        tilt=1.13+.32*sin(elapsed*8.);
        hinge=vec3(tilt,-angle,yaw);
        center=pivot+debrisRotate(vec3(halfBox.x,0.0,0.0),hinge);
        if(!upright)center+=outward*.022*sin(elapsed*5.);
        base=vec3(.38,.49,.54);
        t=max(0.,t-release);
    }
    vec3 rest=center,turn=vec3(tilt,0.0,yaw);
    float impulse=1./(.5+distance(hit,center));
    float speed=(.18+.61*a)*impulse+(k>=32?1.67:0.0);
    if(loose)speed=.12+1.41*c+1.54*wall.y;
    if(!loose)speed=speed*(.55+.9*energy)+.68*energy;
    if(lamp || monitor)speed+=.82*(energy-.5);
    if(strip)speed=-.34;
    float drop=max(.003,center.y-halfBox.y-deckHeight(center.xz));
    float flight=(speed+sqrt(speed*speed+19.62*drop))/9.81;
    float u=clamp(t/flight,0.0,1.0);
    float settle=smoothstep(0.,1.,u);
    float after=max(0.,t-flight);
    float rebound=max(0.,after*(.61+.43*b-4.905*after));
    vec2 kick=(vec2(a,c)-.5)*1.63-.17*wall.xz;
    vec2 drift=kick*(.39+.33*impulse)*(k>=32?2.36:1.0);
    if(!loose)drift=drift*(.58+energy)+(center.xz-mid)*(.14+.28*energy);
    vec2 target=clamp(center.xz+drift,bounds.xy-.29,bounds.zw+.29);
    if(loose){
        vec2 normal=wall.xz;
        vec2 spray=(vec2(a,c)-.5)*(k<2?.86:2.26);
        if(lamp || monitor)spray*=.55+.78*energy;
        target=center.xz+spray+normal*(.25+.92*b-dot(spray,normal));
        if(lamp || monitor)target+=normal*(.38*(energy-.5));
    }
    center.xz=mix(center.xz,target,u*(1.25-.25*u));
    vec3 angle=vec3(mix(tilt,(c-.5)*.17,settle)+(b-.5)*2.89*u*(1.0-u),
                        (a-.5)*(.25*settle+2.4*u*(1.0-u)),
                        yaw+(b-.5)*3.65*u+rebound*3.8);
    if(loose)angle+=vec3(19.*a,21.*b,14.*c)*u*(1.-u);
    if(!rotor)angle.y+=(a-.5)*12.*energy*u*(1.-u);
    if(strip)angle=mix(hinge,vec3(.04,.07,yaw+.83),settle)+vec3(4.,.75,4.)*u*(1.-u);
    // Project all three half axes on the ground normal so even an inclined
    // plate comes to rest on an edge, without sinking into the concrete.
    vec3 rise=halfBox*vec3(sin(angle.y),cos(angle.x)*cos(angle.y),sin(angle.x)*cos(angle.y));
    float clearance=dot(abs(rise),vec3(1.));
    if(vane){
        // Evaluate both ends of the tapered, twisted vane against the floor.
        float across=rise.z+.28*rise.x;
        clearance=abs(rise.y)+max(-rise.x+abs(across+1.6*rise.y),
                                   rise.x+.44*abs(across-1.6*rise.y));
    }
    float ground=deckHeight(center.xz);
    center.y=max(ground+clearance,center.y+t*(speed-4.905*t))+rebound;
    vec2 q=quad[vid%6];
    vec3 vertexPos;
    pieceNormal=vec3(0.0,1.0,0.0);
    extent=vec2(0.0);
    tile=vec2(0.0);
    relief=vec4(0.0);
    if(shadow){
        vertexPos=vec3(0.0,ground+.003,0.0);
        vertexPos.xz=center.xz+rotate2(q*(halfBox.xz+(loose?.009:.064+.12*(center.y-ground))),angle.z);
        style=-1.0;
        tint=vec3(.65/(1.+6.*(center.y-ground)));
    }else{
        int face=((vid-contacts)/6)%6;
        int axis=face/2, iu=(axis+1)%3, iv=(axis+2)%3;
        vec3 n=vec3(0.0);
        n[axis]=((face&1)!=0)?1.0:-1.0;
        // Drop the faces of a closed box that turn away from the eye, or from
        // the mirrored eye in the floor's reflection, before they are shaded.
        // Lens splinters are bent out of a box, so keep all of theirs.
        if(!loose){
            vec3 view=vec3(p[0].x,1.5+p[4].z,p[0].y);
            vec3 side=debrisRotate(n,angle),middle=center+debrisRotate(halfBox*n,angle);
            if(mirrored){side.y=-side.y;middle.y=-middle.y;}
            if(dot(side,middle-view)>=0.0){gl_Position=vec4(2.0,2.0,2.0,1.0); return;}
        }
        vec3 point=n;
        point[iu]=q.x;
        point[iv]=q.y;
        if(vane){
            point.z*=.72+.28*point.x;
            point.y+=point.z*point.x*1.6;
            point.x+=point.z*.28;
        }else if(rotor && k<15){
            point.z+=point.x*point.y*.36;
        }else if(strip){
            point.x+=point.z*.12;
            point.z*=.84-.16*point.x;
        }else if(loose){
            point.z*=point.x>0.0?.035:1.;
            point.x+=point.z*(a-.5)*.87;
        }
        vertexPos=center+debrisRotate(halfBox*point,angle);
        pieceNormal=debrisRotate(n,angle);
        extent=vec2(halfBox[iu],halfBox[iv]);
        tint=base;
        style=vane && axis==1?12.0:rotor?11.0:strip?9.0:monitor?10.0:loose?8.0:axis!=1?0.0:k<24?1.0:k<32?2.0:3.0;
        if(!loose && k<24 && axis==1) {
            vec3 side=round(debrisRotate(n,turn));
            if(dot(side,k<8 ? vec3(0,1,0) : rest-vec3(mid.x,rest.y,mid.y))>0.0) {
                vec3 middle=rest+debrisRotate(halfBox*n,turn);
                vec2 direction;
                bool turned;
                vec2 at=caseTile(id,bounds,middle,side,direction,turned);
                vec3 along=abs(side.x)>.5?vec3(0,0,1):vec3(1,0,0);
                vec3 up=side.y>.5?vec3(0,0,1):vec3(0,1,0);
                vec3 right=direction.x*(turned?up:along);
                vec3 above=direction.y*(turned?along:up);
                vec3 offset=debrisRotate(halfBox*(point-n),turn);
                tile=(at+vec2(dot(offset,right),-dot(offset,above))*800.)/2048.;
                mat3 whole=mat3(debrisRotate(vec3(1,0,0),turn),debrisRotate(vec3(0,1,0),turn),
                                debrisRotate(vec3(0,0,1),turn));
                vec3 tangent=debrisRotate(right*whole,angle);
                float hand=dot(cross(pieceNormal,tangent),debrisRotate(above*whole,angle));
                relief=vec4(tangent,sign(hand)*(k<8?9.:8.));
            }
        }
    }
    uv=q;
    point=vertexPos;
    if(mirrored) vertexPos.y=-vertexPos.y;
    vec3 delta=vertexPos-vec3(p[0].x,1.5+p[4].z,p[0].y);
    gl_Position=projectEye(eyeDir(delta,p[0].zw,p[3].xy),p[9].y);
}
