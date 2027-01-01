// A case breaks into 8 lid panels, 16 side plates, 8 rails and 16 small
// fittings. Evaluate a piece from the authoritative impact, independent
// of frame rate, camera, decal lifetime and the selected lighting model.
struct DebrisOut {
    float4 position [[position]];
    float3 eye;
    float2 uv;
    float3 base [[flat]];
    float3 normal [[flat]];
    float2 size [[flat]];
    float style [[flat]];
    float mirror [[flat]];
    // The outside of a lid panel or a side plate shows its part of the case. This is
    // the place in the tile. Then the axis of its slopes to the right, which has
    // turned with the piece, and the layer: below zero if the axis up lies the other
    // way round, and 0 if there is no tile. Four numbers, because the pieces of a
    // case fill the screen and every one more costs time.
    float2 st;
    half4 relief [[flat]];
};
inline float3 debrisRotate(float3 v,float3 angle){
    v.yz=rotate2(v.yz,angle.x);
    v.xy=rotate2(v.xy,angle.y);
    v.xz=rotate2(v.xz,angle.z);
    return v;
}
vertex DebrisOut debrisVertex(uint vid [[vertex_id]],constant float4 *p [[buffer(1)]],
                              constant float4 *events [[buffer(3)]],uint instance [[instance_id]]){
    constant float4 *event=events+4*instance;
    bool loose=event[2].x>0,monitor=event[2].x==2,rotor=event[2].x>=3;
    constexpr float2 quad[]={{-1,-1},{1,-1},{-1,1},{-1,1},{1,-1},{1,1}};
    constexpr uint contacts=CASE_PIECES*6;
    bool shadow=vid<contacts;
    uint k=shadow?vid/6:(vid-contacts)/36;
    bool lamp=loose && !monitor && !rotor;
    bool chip=lamp && event[2].z>=8.f;
    float node=chip?event[2].z-8.f:event[2].z;
    uint section=0u;
    uint id=uint(event[1].w);
    if(lamp){
        if(chip)k+=12u;
        section=chip?uint(node):k==0?uint(node+.5f):(k-1u)%8u;
    }
    if(monitor){
        // Distinct shards sample the hit cell and its horizontal and vertical neighbours.
        k+=uint(event[2].z);
        uint side=id%4u;
        uint adjacent=(side==3u || (side>0u && k%2u==0u))?id-1u:id+1u;
        section=k%3u==0u?id:k%3u==1u?adjacent:(id^4u);
    }
    float4 bounds=yardBoxes[id];
    float height=yardTops[id];
    float2 mid=(bounds.xy+bounds.zw)*.5f;
    float2 span=(bounds.zw-bounds.xy)*.5f;
    float3 hit=event[0].xyz;
    float t=event[0].w;
    uint seed=id*271u+uint(abs(hit.x*341+hit.z*747));
    float a=vmNoise(uint2(k,seed)), b=vmNoise(uint2(k+91,seed)), c=vmNoise(uint2(k+49,seed));
    float3 halfBox,center;
    float yaw=0,tilt=0;
    float3 paint=mix(float3(.092f,.112f,.14f),yardColor(mid)*float3(.085f,.115f,.16f),.54f);
    float3 base=paint*(.81f+.42f*b);
    // A single vane breaks free on a glancing hit. Bearing failure
    // scatters several more vanes, guard wires and bits of copper.
    bool vane=rotor && (k==0 || (event[2].x==4.f && k<4));
    if(rotor){
        center=hit+event[1].xyz*(.04f+.05f*c);
        center.yz+=float2(a-.5f,b-.5f)*.18f;
        tilt=1.57f;
        yaw=1.57f;
        if(vane){
            halfBox=float3(.112f+.06f*b,.004f,.046f+.027f*c);
            base=float3(.19f,.18f,.16f)*(.67f+a);
        }else if(k<15){
            halfBox=float3(.04f+.055f*a,.003f,.003f);
            base=float3(.22f,.23f,.25f);
        }else{
            halfBox=float3(.006f+.018f*b,.002f,.004f+.008f*a);
            base=k%5==0?float3(.46f,.14f,.035f):float3(.098f,.102f,.12f);
        }
    }else if(loose){
        // Thin diffuser splinters, bent clips and the two snapped end pieces.
        float3 normal=event[1].xyz;
        float3 tangent=0;
        tangent[uint(event[2].y)]=1.f;
        float shift=lamp?(float(section)-node)*.024f+(b-.5f)*.017f:(b-.5f)*.135f;
        center=hit+normal*(.046f+.019f*c)+tangent*shift;
        halfBox=k<2?float3(.047f+.032f*a,.0035f,.023f):
            float3(.007f+.026f*a,.0014f+.001f*c,.003f+.012f*b);
        tilt=1.57f*(1.f-abs(normal.y));
        yaw=abs(tangent.y)>.5f?0.f:atan2(tangent.z,tangent.x);
        base=k%9==4?float3(.18f,.15f,.13f):float3(.52f,.72f,.81f)*(.48f+b*.55f);
        if(monitor){
            // Sheets and slivers of dark glass, torn white diffuser and
            // chips of circuit board, from all over the hole.
            center+=tangent*((b-.5f)*.11f)+float3(0,(a-.5f)*.17f,0);
            center+=tangent*((float(section%4u)-float(id%4u))*.048f)
                   +float3(0,(float(section/4u)-float(id/4u))*.073f,0);
            halfBox=k<4?float3(.022f+.036f*a,.0017f,.014f+.024f*c):
                float3(.005f+.024f*a*a,.0012f+.001f*c,.003f+.014f*b);
            base=k%6==1?float3(.03f,.115f,.06f):k%6==3?float3(.50f,.55f,.58f):float3(.045f,.055f,.072f);
        }
    }else if(k<8){
        float2 tile=span/float2(4,2);
        halfBox=float3(tile.x,.026f,tile.y);
        center=float3(0,height-halfBox.y,0);
        center.xz=mid+tile*float2(float(k%4)*2-3,float(k/4)*2-1);
    }else if(k<24){
        uint panel=(k-8)%8;
        bool side=panel>=5;
        float signFace=k<16?-1:1;
        float count=side?3:5;
        float pitch=(side?span.y:span.x)/count;
        halfBox=float3(pitch*.99f,.024f,(height-.079f)*.5f);
        center=float3(0,height*.5f,0);
        float2 offset=float2(pitch*(2*(side?panel-5:panel)+1-count),((side?span.x:span.y)-.025f)*signFace);
        center.xz=mid+(side?offset.yx:offset);
        tilt=signFace*1.5707963f;
        yaw=side?1.5707963f:0;
    }else if(k<32){
        bool side=(k&2)!=0;
        float2 offset=float2(0,((side?span.x:span.y)-.056f)*((k&1)?1:-1));
        center=float3(0,k<28?.075f:.889f,0);
        center.xz=mid+(side?offset.yx:offset);
        halfBox=float3((side?span.y:span.x)*(.46f+.31f*b),.029f,.049f);
        yaw=side?1.5707963f:0;
        base=float3(.023f,.027f,.035f);
    }else{
        center=float3(0,.33f+.58f*a,0);
        center.xz=mid+span*float2(2*c-1,(k&1)?1.f:-1.f);
        halfBox=float3(.032f+.065f*b,.012f,.019f+.038f*c);
        base=k%4==0?float3(.48f,.18f,.01f):float3(.23f,.251f,.26f);
    }
    // The eight responses are in the same order as fracture.c. Read the
    // nearest corner, diffuser section or LCD cell before moving any of the pieces.
    float energy=.5f;
    if(!rotor){
        if(!loose)section=(center.x>mid.x?1u:0u)+(center.z>mid.y?2u:0u)+(center.y>=height*.5f?4u:0u);
        uint pairCode=uint(event[3][section/2u]);
        energy=float((pairCode>>((section&1u)*8u))&255u)/255.f;
        // The loaded side releases first. Keep the delay short enough
        // that a player can move through the opening immediately.
        t=max(0.f,t-(loose?.065f:.115f)*(1.f-min(1.f,energy*1.6f)));
    }
    // One strip remains attached until the bent clip gives way.
    // Compute the release pose at the same tick for every observer, then
    // integrate its free fall from there, like the other fragments.
    bool strip=lamp && k==0;
    float3 hinge=0;
    if(strip){
        float3 outward=event[1].xyz;
        float3 along=0;
        along[uint(event[2].y)]=event[2].z>3.5f?-1.f:1.f;
        bool upright=abs(along.y)>.5f;
        float release=.68f-.4f*energy;
        float elapsed=min(t,release);
        float swing=1.37f*(1.f-cos(11.f*elapsed)*exp(-4.2f*elapsed));
        float3 horizontal=upright?outward:along;
        float angle=upright?1.56f-.68f*sin(8.f*elapsed)*exp(-1.7f*elapsed):swing;
        float3 pivot=hit+outward*.047f+(upright?float3(0,.125f,0):along*.166f);
        halfBox=float3(.121f,.006f,.022f);
        yaw=atan2(-horizontal.z,-horizontal.x);
        if(upright)yaw+=3.14159f;
        tilt=1.13f+.32f*sin(elapsed*8.f);
        hinge=float3(tilt,-angle,yaw);
        center=pivot+debrisRotate(float3(halfBox.x,0,0),hinge);
        if(!upright)center+=outward*.022f*sin(elapsed*5.f);
        base=float3(.38f,.49f,.54f);
        t=max(0.f,t-release);
    }
    float3 rest=center,turn=float3(tilt,0,yaw);
    float impulse=1.f/(.5f+distance(hit,center));
    float speed=(.18f+.61f*a)*impulse+(k>=32?1.67f:0);
    if(loose)speed=.12f+1.41f*c+1.54f*event[1].y;
    if(!loose)speed=speed*(.55f+.9f*energy)+.68f*energy;
    if(lamp || monitor)speed+=.82f*(energy-.5f);
    if(strip)speed=-.34f;
    float drop=max(.003f,center.y-halfBox.y-deckHeight(center.xz));
    float flight=(speed+sqrt(speed*speed+19.62f*drop))/9.81f;
    float u=saturate(t/flight);
    float settle=smoothstep(0.f,1.f,u);
    float after=max(0.f,t-flight);
    float rebound=max(0.f,after*(.61f+.43f*b-4.905f*after));
    float2 kick=(float2(a,c)-.5f)*1.63f-.17f*event[1].xz;
    float2 drift=kick*(.39f+.33f*impulse)*(k>=32?2.36f:1);
    if(!loose)drift=drift*(.58f+energy)+(center.xz-mid)*(.14f+.28f*energy);
    float2 target=clamp(center.xz+drift,bounds.xy-.29f,bounds.zw+.29f);
    if(loose){
        float2 normal=event[1].xz;
        float2 spray=(float2(a,c)-.5f)*(k<2?.86f:2.26f);
        if(lamp || monitor)spray*=.55f+.78f*energy;
        target=center.xz+spray+normal*(.25f+.92f*b-dot(spray,normal));
        if(lamp || monitor)target+=normal*(.38f*(energy-.5f));
    }
    center.xz=mix(center.xz,target,u*(1.25f-.25f*u));
    float3 angle=float3(mix(tilt,(c-.5f)*.17f,settle)+(b-.5f)*2.89f*u*(1-u),
                        (a-.5f)*(.25f*settle+2.4f*u*(1-u)),
                        yaw+(b-.5f)*3.65f*u+rebound*3.8f);
    if(loose)angle+=float3(19.f*a,21.f*b,14.f*c)*u*(1.f-u);
    if(!rotor)angle.y+=(a-.5f)*12.f*energy*u*(1.f-u);
    if(strip)angle=mix(hinge,float3(.04f,.07f,yaw+.83f),settle)+float3(4.f,.75f,4.f)*u*(1.f-u);
    // Project all three half axes on the ground normal so even an inclined
    // plate comes to rest on an edge, without sinking into the concrete.
    float3 rise=halfBox*float3(sin(angle.y),cos(angle.x)*cos(angle.y),sin(angle.x)*cos(angle.y));
    float clearance=dot(abs(rise),float3(1.f));
    if(vane){
        // Evaluate both ends of the tapered, twisted vane against the floor.
        float across=rise.z+.28f*rise.x;
        clearance=abs(rise.y)+max(-rise.x+abs(across+1.6f*rise.y),
                                   rise.x+.44f*abs(across-1.6f*rise.y));
    }
    float ground=deckHeight(center.xz);
    center.y=max(ground+clearance,center.y+t*(speed-4.905f*t))+rebound;
    float2 q=quad[vid%6];
    float3 vertexPos;
    DebrisOut o={};
    if(shadow){
        vertexPos=float3(0,ground+.003f,0);
        vertexPos.xz=center.xz+rotate2(q*(halfBox.xz+(loose?.009f:.064f+.12f*(center.y-ground))),angle.z);
        o.style=-1;
        o.base=float3(.65f/(1.f+6.f*(center.y-ground)));
    }else{
        uint face=((vid-contacts)/6)%6;
        uint axis=face/2, iu=(axis+1)%3, iv=(axis+2)%3;
        float3 n=0;
        n[axis]=(face&1)?1:-1;
        // Drop the faces of a closed box that turn away from the eye, or from
        // the mirrored eye in the floor's reflection, before they are shaded.
        // Lens splinters are bent out of a box, so keep all of theirs.
        if(!loose){
            float3 view=float3(p[0].x,1.5f+cameraFloor(p),p[0].y);
            float3 side=debrisRotate(n,angle),middle=center+debrisRotate(halfBox*n,angle);
            if(event[2].w>0){side.y=-side.y;middle.y=-middle.y;}
            if(dot(side,middle-view)>=0){o.position=float4(0,0,-1,1);return o;}
        }
        float3 point=n;
        point[iu]=q.x;
        point[iv]=q.y;
        if(vane){
            point.z*=.72f+.28f*point.x;
            point.y+=point.z*point.x*1.6f;
            point.x+=point.z*.28f;
        }else if(rotor && k<15){
            point.z+=point.x*point.y*.36f;
        }else if(strip){
            point.x+=point.z*.12f;
            point.z*=.84f-.16f*point.x;
        }else if(loose){
            point.z*=point.x>0?.035f:1.f;
            point.x+=point.z*(a-.5f)*.87f;
        }
        vertexPos=center+debrisRotate(halfBox*point,angle);
        o.normal=debrisRotate(n,angle);
        o.size=float2(halfBox[iu],halfBox[iv]);
        o.base=base;
        o.style=vane && axis==1?12:rotor?11:strip?9:monitor?10:loose?8:axis!=1?0:k<24?1:k<32?2:3;
        float3 side=round(debrisRotate(n,turn));
        if(!loose && k<24 && axis==1 && dot(side,k<8?float3(0,1,0):rest-float3(mid.x,rest.y,mid.y))>0){
            // Where the middle of the piece was says which part, and the rest of
            // it follows without the cut that a face has where its tile is wider.
            Hit h={0,side,32+int(id)};
            float3 middle=rest+debrisRotate(halfBox*n,turn);
            uint layer=CaseSides;
            BoxSpot spot=boxSpot(boxFace(h,middle),h,middle,layer);
            float3 along=abs(side.x)>.5f?float3(0,0,1):float3(1,0,0);
            float3 up=side.y>.5f?float3(0,0,1):float3(0,1,0);
            float3x3 whole=float3x3(debrisRotate(float3(1,0,0),turn),debrisRotate(float3(0,1,0),turn),
                                    debrisRotate(float3(0,0,1),turn));
            // The slopes of a tile go right and up in it, and its rows run down.
            float3 right=spot.direction.x*(spot.turned?up:along),above=spot.direction.y*(spot.turned?along:up);
            float3 offset=debrisRotate(halfBox*(point-n),turn);
            o.st=spot.st+float2(dot(offset,right),-dot(offset,above))*(800.f/2048.f);
            float3 first=debrisRotate(right*whole,angle);
            float hand=dot(cross(o.normal,first),debrisRotate(above*whole,angle));
            o.relief=half4(half3(first),half(hand>0?float(layer):-float(layer)));
        }
    }
    float3 camera=float3(p[0].x,1.5f+cameraFloor(p),p[0].y);
    o.eye=vertexPos-camera; // unmirrored, for cover and lighting
    // The host repeats each event with this flag to draw the fragments
    // below the ground floor, as the polished concrete reflects them.
    o.mirror=event[2].w;
    float3 seen=o.eye;
    if(o.mirror>0)seen.y=-vertexPos.y-camera.y;
    float3 eye=toEyeDir(seen,p);
    float zoom=1.f-.24f*smoothstep(0.f,1.f,p[9].y);
    o.position=float4(eye.xy/(float2(.76f,.4275f)*zoom),eye.z-.05f,eye.z);
    o.uv=q;
    return o;
}
// Room light on a piece at x. Every piece takes the armor's light model:
// bounce from the probe volume, the four nearest ceiling banks at their
// present power and the room cubemap. A piece lies under the fitting or
// beside the case it came from, so it dims with the floor around it when
// those tubes die. With the floor's albedo that model matches the floor.
struct DebrisRoom {
    float3 x;
    constant float4 *p,*room;
};
inline half4 debrisShade(DebrisOut in,texture2d<float> map,texture2d_array<float> colors,
                         texture2d_array<float> details,DebrisRoom at,
                         texture3d<half> probes,texture3d<half> fixtures,texturecube<half> cube){
    if(in.style<0){
        float2 a=1-smoothstep(.62f,1.f,abs(in.uv));
        return half4(0,0,0,half(in.base.x*a.x*a.y));
    }
    constexpr sampler tile(filter::linear,mip_filter::linear,address::repeat);
    float2 xy=in.uv*in.size;
    float4 wear=map.sample(tile,xy*1.4f);
    float2 lip=in.size-abs(xy);
    float edge=min(lip.x,lip.y);
    float3 base=in.base;
    if(in.style==2 && abs(in.uv.x)<.51f)base*=1.44f;
    if(in.style==0)base=mix(base,float3(.121f,.127f,.13f),.5f);
    // The lining of the case.
    if(in.style==1)base=.4f*base+.012f;
    float exposed=(1-smoothstep(.001f,.009f,edge))*(.21f+.68f*wear.r);
    float3 v=normalize(-in.eye);
    GearMaterial m;
    m.normal=dot(in.normal,v)<0?-in.normal:in.normal;
    m.metal=0;
    m.paint=0;
    m.ao=1;
    if(in.relief.w!=0){
        // As applyYardTile() paints the whole case, with each piece's own shade.
        uint layer=uint(abs(in.relief.w));
        float3 along=float3(in.relief.xyz),up=cross(in.normal,along)*sign(float(in.relief.w));
        float footprint=length(in.eye)*(1.52f/NEU_WORLD_WF)*rsqrt(max(.12f,abs(dot(m.normal,v))))/scanLooks[CaseSides].metres;
        float4 color=colors.sample(tile,in.st,layer,level(scanLod(footprint,colors)));
        float4 data=details.sample(tile,in.st,layer,level(scanLod(footprint,details)));
        float2 slope=data.rg*2.f-1.f;
        slope*=rsqrt(max(.16f,1.f-dot(slope,slope)));
        float3 paint=kitPaint(color.rgb,data.a);
        m.normal=normalize(m.normal+along*slope.x+up*slope.y);
        m.metal=saturate(2.f*data.a-1.f);
        // Fallen panels sit against the floor. Their underside cannot
        // see the room probe, even when direct light reaches the top.
        m.ao=.72f*data.b;
        m.rough=clamp(color.a,.2f,.9f);
        m.base=color.rgb-paint+8.f*in.base*paint;
        m.base=mix(m.base,float3(.228f,.246f,.24f),exposed);
        m.metal=max(m.metal,.8f*exposed);
        GearTerms light=gearTerms(m,v,at.x,at.p,probes,fixtures,cube,1.f,at.room);
        float ambient=mix(.58f,1.f,smoothstep(.15f,.7f,at.x.y));
        return half4(half3(gearLight(light,float3(ambient,ambient,1))),1.h);
    }
    base=mix(base,float3(.228f,.246f,.24f),exposed);
    if(in.style>=8){
        if(in.style>=11){
            if(in.style==12){
                float burn=smoothstep(-.97f,-.36f,in.uv.y+.06f*sin(in.uv.x*18.f));
                base*=mix(.18f,1.f,burn)*(.84f+.31f*in.uv.x+.32f*wear.b);
            }
            m.base=base;
            m.rough=.35f;
            m.metal=.81f;
            return half4(half3(gearLight(m,v,at.x,at.p,probes,fixtures,cube,1.f,at.room)),1.h);
        }
        if(in.style==9){
            // Ribbed cover: the ribs and the two rails catch a little more.
            float ridges=smoothstep(.22f,.47f,grid(in.uv.y*5.f));
            m.base=in.base*(.48f+.23f*ridges+.25f*step(.84f,abs(in.uv.y)));
            m.rough=.42f;
            return half4(half3(gearLight(m,v,at.x,at.p,probes,fixtures,cube,1.f,at.room)),.94h);
        }
        if(in.style==10){
            // Opaque: panel glass is backed by its own black layers.
            float broken=1.f-smoothstep(.0002f,.0012f,edge);
            m.base=in.base+float3(.16f,.21f,.24f)*(broken*step(in.base.y,.06f));
            m.rough=in.base.y<.06f?.12f:.55f;
            return half4(half3(gearLight(m,v,at.x,at.p,probes,fixtures,cube,1.f,at.room)),1.h);
        }
        // A splinter is translucent face on. Its broken rim scatters light.
        float fresnel=powr(saturate(1.f-abs(dot(m.normal,v))),3.f);
        float rim=1.f-smoothstep(.0001f,.0016f,edge);
        m.base=in.base*(.68f+.45f*rim);
        m.rough=.3f;
        float opacity=saturate(.56f+.38f*fresnel+.3f*rim);
        return half4(half3(gearLight(m,v,at.x,at.p,probes,fixtures,cube,1.f,at.room)*opacity),half(opacity));
    }
    // Powder coat, as on the intact case. The scan varies its grime and
    // gloss. Chipped edges show bare aluminium; the rubber rails stay matte.
    m.ao=.68f;
    m.base=base*(.68f+.54f*wear.b);
    m.metal=.8f*exposed;
    m.rough=clamp((in.style==2?.64f:.4f)+.3f*(.5f-wear.a)-.15f*exposed,.2f,.85f);
    return half4(half3(gearLight(m,v,at.x,at.p,probes,fixtures,cube,1.f,at.room)),1.h);
}
fragment half4 debrisFragment(DebrisOut in [[stage_in]],constant float4 *p [[buffer(0)]],
                              texture2d<float> map [[texture(0)]],
                              texture3d<half> probes [[texture(2)]],
                              texture2d<float> surfaces [[texture(3)]],
                              texture3d<half> fixtures [[texture(6)]],
                              texturecube<half> cube [[texture(7)]],
                              texture2d_array<float> floorColor [[texture(8)]],
                              texture2d_array<float> boxDetail [[texture(11)]],
                              constant float4 *room [[buffer(8)]],
                              device const half4 *scene [[buffer(4)]]){
    uint2 px=min(uint2(in.position.xy*NEU_WORLD_PER_OUTPUT),uint2(NEU_WORLD_LAST_X,NEU_WORLD_LAST_Y));
    float d=float(scene[px.x+px.y*NEU_WORLD_W].w);
    DebrisRoom at={float3(p[0].x,1.5f+cameraFloor(p),p[0].y)+in.eye,p,room};
    if(in.mirror==0){
        if(length(in.eye)>d+.006f+.003f*d)discard_fragment();
        return debrisShade(in,map,floorColor,boxDetail,at,probes,fixtures,cube);
    }
    // Follow the sightline to the floor, then up to the fragment. Only the
    // ground floor is polished. Reject a spot behind a wall and a fragment
    // hidden from that spot. The world depth is sampled at the world extent, so allow
    // for one pixel of range along a grazing floor.
    float3 cam=float3(p[0].x,1.5f+cameraFloor(p),p[0].y);
    float3 toFloor=float3(in.eye.x,-in.eye.y-2*cam.y,in.eye.z);
    float3 spot=cam-toFloor*(cam.y/toFloor.y);
    float range=length(spot-cam);
    float incidence=-normalize(toFloor).y;
    if(deckHeight(spot.xz)>.001f || range>d+.006f+.003f*d+d*(1.52f/NEU_WORLD_WF)/max(incidence,.02f) ||
       yardHidden(spot,cam+in.eye-spot,p))discard_fragment();
    // Match the sheen of a reflected fighter on the same floor scan.
    float4 stoneTex=paving(surfaces,spot.xz,range);
    float footprint=range*(1.52f/NEU_WORLD_WF)*rsqrt(max(.12f,incidence));
    stoneTex.a=saturate(stoneTex.a-floorAbrasion(spot.xz,footprint,floorColor));
    // The virtual camera below the floor sees the highlights.
    in.eye.y+=2*cam.y;
    bool traced=tracedGrid(probes);
    half limit=traced?4.h:1.48h;
    float amount=traced?radianceSheen(stoneTex,incidence):sheen(stoneTex,incidence);
    return min(debrisShade(in,map,floorColor,boxDetail,at,probes,fixtures,cube),half4(limit,limit,limit,1.h))*half(amount);
}
