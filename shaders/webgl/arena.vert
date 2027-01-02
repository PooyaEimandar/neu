#version 300 es
precision highp float;
layout(location=0) in vec4 rect;
layout(location=1) in vec4 heights; // base, near top, far top, block ID
uniform highp ivec2 raster;
uniform vec4 p[15];
uniform highp int projection;
uniform vec4 profiles[86];
uniform highp uvec4 unlit[43], lensBase[43];
uniform highp uvec2 mounts[28];
flat out vec4 lamp;
flat out highp uint broken, firstLens;
flat out highp uvec3 panel;
out vec3 point, normal;
flat out int block;
flat out vec4 bounds;
#ifdef RADIANCE
uniform highp usampler2D charts;
flat out vec4 chartUV;
flat out highp ivec3 chartImage;
flat out highp ivec3 chartMeta;
#endif

void describeFace(int axis,int face) {
#ifdef RADIANCE
    // volume.c orders the shell, gallery, blocks and two shutter regions
    // after air. Its faces run -X, +X, -Z, +Z, -Y, +Y.
    int region = block < 42 ? block+3 : block==42 ? (p[2].x>0.0 ? 46 : 45) :
                 block>=47 ? block : block==46 ? 2 : 1;
    int sheet = 6*region+(axis==0 ? 0 : axis==1 ? 4 : 2)+face%2;
    chartUV = uintBitsToFloat(texelFetch(charts,ivec2(0,sheet),0));
    uvec4 image = texelFetch(charts,ivec2(1,sheet),0);
    chartImage = ivec3(uintBitsToFloat(image.xy),image.z);
    int kind=int(uintBitsToFloat(texelFetch(charts,ivec2(2,sheet),0).w));
    chartMeta=ivec3(sheet,kind,int(uintBitsToFloat(image.w)));
    if(kind==2 && p[2].x==0.0) chartImage.z+=chartImage.x*chartImage.y;
#endif
    // Only the perimeter boxes represent NEU_SOLID_OUTER. Gates, ramps
    // and horizontal surfaces have no wall circuits.
    int id=block==45 ? 42 : block;
    lamp=vec4(0);
    broken=firstLens=0u;
    panel=uvec3(0);
    if(axis!=1 && (block<42 || block==45)) {
        int wall=(axis==0 ? 0 : 2)+face%2;
        lamp=profiles[2*id+(axis==0 ? 1 : 0)];
        broken=unlit[id][wall];
        firstLens=lensBase[id][wall];
        // neu_damage_panels orders the four cabinets, two returns, then the perimeter.
        int row=id>=40 ? id-36 : id>=12 && id<=15 ? id-12 : -1;
        if(row>=0) {
            int index=4*row+wall;
            panel=uvec3(mounts[index],uint(index));
        }
    }
}

#ifdef RADIANCE
// One vertex per half-resolution mirror texel. Fetch the first visible
// ground pixel in camera order, as in volumeMirror. Reuse the room instance
// buffer to intersect the bent ray with cover and suspended fixtures.
struct Solid { vec4 box, height; };
layout(std140) uniform RoomSolids { Solid solids[139]; };
uniform int solidCount;
uniform highp sampler2D mirror, aggregateMap;
flat out vec4 secondary;

void traceFloor() {
    gl_PointSize=1.;
    gl_Position=vec4(2,2,2,1);
    ivec2 size=raster;
    ivec2 cell=ivec2(gl_VertexID%(size.x/2),gl_VertexID/(size.x/2));
    ivec2 pixel;
    for(int k=0;k<4;k++){
        pixel=cell*2+ivec2(k%2,1-k/2);
        if(texelFetch(mirror,pixel,0).r>.5)break;
        if(k==3)return;
    }
    float zoom=1.-.24*smoothstep(0.,1.,p[9].y);
    vec2 screen=((vec2(pixel)+.5)/vec2(size)-.5)*vec2(1.52,.855)*zoom;
    float f=p[3].y-screen.y*p[3].x;
    vec3 ray=normalize(vec3(f*p[0].z+screen.x*p[0].w,p[3].x+screen.y*p[3].y,
                            f*p[0].w-screen.x*p[0].z));
    float range=-(1.5+p[4].z)/ray.y;
    vec2 spot=p[0].xy+range*ray.xz;
    vec2 fine=textureLod(aggregateMap,spot*.305,log2(max(.74,range*.71))).rg;
    vec2 low=textureLod(aggregateMap,spot*.46*.305,log2(max(.74,range*4.26))).rg;
    vec3 origin=vec3(spot.x,.002,spot.y);
    vec3 d=ray*vec3(1,-1,1);
    d.xz+=.042*(low-.5)+.031*.28*(fine-.5);
    d=normalize(d);
    vec3 inv=1./mix(d,vec3(.000001),lessThan(abs(d),vec3(.000001)));
    float hit=100.;
    int index=-1,axis=0;
    for(int k=0;k<solidCount;k++) {
        vec4 box=solids[k].box,h=solids[k].height;
        if(h.w==43. || h.w==46.)continue;
        vec3 lo=(vec3(box.x,h.x,box.y)-origin)*inv;
        vec3 hi=(vec3(box.z,h.y,box.w)-origin)*inv;
        vec3 enter=min(lo,hi),leave=max(lo,hi);
        float t=max(max(enter.x,enter.y),enter.z);
        if(t<=0. || t>=hit || t>=min(min(leave.x,leave.y),leave.z))continue;
        index=k;
        hit=t;
        axis=enter.x==t?0:enter.y==t?1:2;
    }
    if(index<0)return;
    int side=d[axis]<0.?1:0;
    normal=vec3(0);
    normal[axis]=float(2*side-1);
    bounds=solids[index].box;
    block=int(solids[index].height.w);
    point=origin+hit*d;
    // The rising ramp can intercept a shallow ray from the lower floor.
    for(int j=-1;j<=1;j+=2) {
        float slope=float(j)*1.5/7.;
        float denom=d.y+slope*d.z;
        if(denom>=-.000001)continue;
        float t=(abs(slope)*12.-origin.y-slope*origin.z)/denom;
        if(t<=.0001 || t>=hit)continue;
        vec3 at=origin+d*t;
        if(at.x<11.8 || float(j)*at.z<5. || float(j)*at.z>12.)continue;
        hit=t;
        point=at;
        block=46;
        axis=1;
        side=1;
        normal=normalize(vec3(0,1,slope));
    }
    describeFace(axis,axis*2+side);
    secondary=vec4(-d,range+hit);
    float z=(range+hit)*inversesqrt(1.+dot(screen,screen));
    gl_Position=vec4((vec2(cell)+.5)*4./vec2(size)-1.,1.-.09/z,1.);
}
#endif

void main() {
#ifdef RADIANCE
    if(projection==1) {
        traceFloor();
        return;
    }
    secondary=vec4(0);
#endif
    // Six faces of one collision solid. Top heights differ on the ramps.
    int face = gl_VertexID / 6;
    int axis = face/2;
    float side = float(face%2);
    int corner = gl_VertexID%6;
    vec3 unit;
    unit[axis] = side;
    unit[(axis+1)%3] = float(corner==1 || corner==2 || corner==4);
    unit[(axis+2)%3] = float(corner==2 || corner==4 || corner==5);
    normal = vec3(0);
    normal[axis] = 2.0*side-1.0;
    if (face==3) normal = normalize(vec3(0,rect.w-rect.y,heights.y-heights.z));
    block = int(heights.w);
    bounds = rect;
    describeFace(axis,face);
    point.xz = mix(rect.xy, rect.zw, unit.xz);
    point.y = mix(heights.x, mix(heights.y,heights.z,unit.z),unit.y);
    vec3 camera=vec3(p[0].x,1.5+p[4].z,p[0].y);
    vec3 delta=point-camera;
    // All solid faces have outward normals, including the inward-facing
    // sides of the perimeter boxes. Cull before running the surface decoder.
    if (dot(normal,delta)>=0.0) {
        gl_Position=vec4(2,2,2,1);
        return;
    }
    if(projection>=2) {
        // Cube faces use OpenGL's +X, -X, +Y, -Y, +Z, -Z convention.
        vec3 d=delta;
        vec3 eye=projection==2 ? vec3(-d.z,-d.y,d.x) :
                 projection==3 ? vec3(d.z,-d.y,-d.x) :
                 projection==4 ? vec3(d.x,d.z,d.y) :
                 projection==5 ? vec3(d.x,-d.z,-d.y) :
                 projection==6 ? vec3(d.x,-d.y,d.z) : vec3(-d.x,-d.y,-d.z);
        gl_Position=vec4(eye.xy,eye.z-.09,eye.z);
        return;
    }
    float z = dot(delta.xz,p[0].zw);
    vec3 eye = vec3(dot(delta.xz,vec2(p[0].w,-p[0].z)),
                    delta.y*p[3].y-z*p[3].x, z*p[3].y+delta.y*p[3].x);
    float zoom = 1.0-0.24*smoothstep(0.0,1.0,p[9].y);
    gl_Position = vec4(eye.xy/(vec2(.76,.4275)*zoom),eye.z-.09,eye.z);
}
