// Frontline: the same Hybrid material network, fed by a larger light volume.
// Store a soft visibility term in alpha for the world shading pass.
template<int rays>
inline half4 yardProbe(float3 x,constant float4 *p) {
    float3 light=0;
    float visible=0,total=0;
    float2 anchor=yardGrid(x.xz);
    for(int z=-1;z<=1;z++)for(int j=-1;j<=1;j++){
        float2 c=anchor+float2(j*5,z*6);
        if(abs(c.x)>yardX || abs(c.y)>yardZ)continue;
        float3 dir=float3(c.x,4.96f,c.y)-x;
        float w=1.f/(1+dot(dir,dir));
        total+=w;
        if(!yardHidden(x,dir,p)){
            visible+=w;
            light+=w*mix(lampColor(c.y),yardColor(c),.22f);
        }
    }
    float3 spill=0;
    for(int k=0;k<rays;k++){
        float y=(k+.5f)*(2.f/rays)-1.f;
        float2 d=rotate2(float2(sqrt(1-y*y),0),k*2.399963f);
        Ray r=ray(x,float3(d.x,y,d.y));
        Hit h=yardHit(r,p);
        float3 b=x+h.t*r.d;
        float2 delta=yardGrid(b.xz)-b.xz;
        float3 tint=h.id==1?float3(.19f):mix(float3(.38f),yardColor(b.xz),b.y<1.32f?.6f:.14f);
        spill+=tint*lampColor(b.z)*smoothstep(.06f,1.38f,h.t)/(1.f+.14f*dot(delta,delta));
    }
    return half4(half3(.012f+.27f*light+(.352f/rays)*spill+lampBounce(x,p)),half(visible/max(total,.0001f)));
}
kernel void bakeYard(constant float4 *p, texture3d<half,access::write> lut [[texture(0)]],
                     uint i [[thread_position_in_grid]]) {
    uint3 size=uint3(lut.get_width(),lut.get_height(),lut.get_depth()/2);
    uint3 cell=uint3(i%size.x,(i/size.x)%size.y,i/(size.x*size.y));
    float3 x=(float3(cell)+.5f)/float3(size)*float3(2*yardX,yardH,2*yardZ)-float3(yardX,0,yardZ);
    cell.z+=uint(p[2].x)*size.z;
    lut.write(yardProbe<16>(x,p),cell);
}

inline Hit yardArchitecture(Ray r,constant float4 *p,int past=-1){
    Hit h=yardHit(r,p,past);
    // All of these hang above the players: skip them for a ray that doesn't.
    if(max(r.o.y,r.o.y+h.t*r.d.y)<2.70f)return h;
    // Structural ceiling beams and paired service runs clear player movement.
    for(int k=-3;k<4;k++)box(r,h,float3(0,4.96f,k*6.f+2.42f),float3(yardX,.297f,.142f),Beam);
    for(int k=-3;k<=3;k++){
        conduit(r,h,float2(5*k+.37f,4.91f),.132f);
        conduit(r,h,float2(5*k+.67f,4.91f),.082f);
    }
    // A gantry above the turbine and a contrasting pair of overhead signs.
    for(int k=-1;k<=1;k+=2){
        box(r,h,float3(8.63f,4.13f,2.26f*k),float3(3.51f,.264f,.225f),24);
        box(r,h,float3(5.2f,3.07f,5.24f*k),float3(.164f,.366f,1.74f),25);
        box(r,h,float3(-5.2f,3.07f,5.24f*k),float3(.164f,.366f,1.74f),25);
        box(r,h,float3(14.93f,3.60f,11.87f*k),float3(3.12f,.42f,.15f),26);
    }
    box(r,h,float3(0,3.12f,0),float3(1.64f,.37f,.23f),27);
    box(r,h,float3(-6.775f,3.12f,0),float3(1.44f,.37f,.23f),27);
    box(r,h,float3(-14.98f,3.41f,0),float3(3.01f,.135f,12.42f),28);
    return h;
}

// Hall paint is a finite row of whole chevrons. Choose the nearest
// complete mark by its tip, so the row cannot cut through a wing.
// Marks 7 and 8 straddle the drain at 14.58 m without touching it.
inline float hallChevron(float2 xz,float3 direction,float pixel) {
    float across=abs(abs(xz.y)-13.11f);
    float along=abs(xz.x)-across-5.60f;
    float slot=clamp(round(along/1.18f),0.f,10.f);
    float slopeEdge=abs(along-slot*1.18f)-.093f;
    float endEdge=across-.31f;
    // Integrate the two edges over the projected pixel. At grazing
    // angles, only the component along the view needs a wider filter.
    float2 gradient=float2(sign(xz.x),-sign(xz.y)*sign(abs(xz.y)-13.11f));
    float2 projection=float2(dot(gradient,direction.xz),direction.z)
                     /max(abs(direction.y),.035f);
    float2 width=clamp(.60f*pixel*sqrt(float2(2,1)+projection*projection),.0003f,.13f);
    float2 cover=1.f-smoothstep(-width,width,float2(slopeEdge,endEdge));
    return cover.x*cover.y;
}

// Neural Shading takes the hybrid form, whose light is analytic. The other
// one leaves the light to the Frontline CNN and the path tracer: it has no
// light that stands for bounces, `diffuse` holds the part of surface.ao that
// stands for the corners of the room, which the tracer finds itself, `spec`
// the part of the indirect light that strips bring, and `lamp` that light
// without the shade of fighters.
template<bool hybrid,YardLamps lamps=Lit>
inline BayLight yardLight(Ray r,Hit h,constant float4 *p,texture2d<float> map,
                          texture3d<half> probes,texture2d<float> finish,
                          texture2d_array<float> colors,texture2d_array<float> detail,
                          float travel,thread float4 &tex,bool atlas=false,float floorTexel=0.f,bool finishCase=true){
    float3 x=r.o+h.t*r.d;
    float a=abs(x.x),z=abs(x.z),y=x.y;
    float dist=travel+h.t;
    float pixel=dist*(1.52f/NEU_WORLD_WF)*(1.f-.24f*smoothstep(0.f,1.f,p[9].y));
    float aa=clamp(.61f*pixel*rsqrt(max(.08f,abs(dot(h.n,r.d)))),.0003f,.024f);
    bool side=abs(h.n.x)>.5f;
    float3 tangent=side?float3(0,0,1):float3(1,0,0);
    float3 up=abs(h.n.y)>.5f?float3(0,0,1):float3(0,1,0);
    float2 uv=float2(dot(x,tangent),dot(x,up));
    Footprint foot=footprintOn(float2(dot(r.d,tangent),dot(r.d,up)),abs(dot(h.n,r.d)),pixel);
    tex=paving(map,uv,dist);
    constexpr sampler tile(filter::linear,mip_filter::linear,address::repeat);
    float4 extra=map.sample(tile,uv*float2(1.93f,.172f),level(log2(max(32.f,dist*1.39f))));
    float4 finishTex=finish.sample(tile,uv*.749f,level(log2(max(1.f,dist*.91f))));
    float gloss=0;
    float wear=tex.b+.72f*(extra.b-.5f)+.53f*(tex.a-.5f);
    float intact=smoothstep(.16f,.41f,wear);
    float3 band=yardColor(x.xz+.02f*h.n.xz);
    float3 ivory=float3(2.45f,2.12f,1.86f);
    float3 yellow=float3(2.61f,1.18f,.044f);
    Surface s={4,float3(1),float3(0),1,.55f,float2(0),0};
    bool shaped=boxKit(h);
    bool kit=shaped;
    BoxSpot box={};
    // The scan of what the surface is of, and which part of it.
    uint layer=SheetSteel;
    float2 shift=0;
    if(h.id==1){
        s.tint=float3(.45f,.42f,.39f);
        s.rough=.50f-.16f*smoothstep(.2f,.8f,tex.a);
        float2 joint=grid(uv.x*.5f)*float2(2.f,0);
        joint.y=2*grid(uv.y*.5f);
        float seam=min(joint.x,joint.y);
        s.tilt=.17f*(1-smoothstep(.001f,.008f,joint));
        float slab=slabSeed(uv);
        FloorScan scan=floorScan(uv,slab);
        layer=scan.layer;
        shift=slab*SLAB_SHIFT;
        // The bays in the west have a painted floor.
        if(layer==PaintedWall)s.tint=float3(.33f,.45f,.44f);
        s.tint*=.76f+.34f*slab;
        float edge=min(yardX-a,yardZ-z);
        int2 halfSize=int2(yardX,yardZ);
        int2 cell=clamp(int2(floor(x.xz))+halfSize,int2(0),halfSize*2-1);
        uint2 masks=floorTiles[cell.x+cell.y*2*halfSize.x];
        float wreck=100;
        for(int group=0;group<2;group++){
            for(uint mask=masks[group];mask!=0;mask&=mask-1){
                int block=group*32+ctz(mask);
                float4 b=yardBoxes[block];
                if(missingCase(block,p)){
                    wreck=min(wreck,max(max(b.x-x.x,x.x-b.z),max(b.y-x.z,x.z-b.w)));
                    continue;
                }
                edge=min(edge,length(max(max(b.xy-x.xz,x.xz-b.zw),0.f)));
            }
        }
        float4 gate=p[2].x==0?p[8]:serviceGate;
        edge=min(edge,length(max(max(gate.xy-x.xz,x.xz-gate.zw),0.f)));
        s.ao=.16f+.84f*smoothstep(0.f,.6f,edge);
        // Aggregate collects beside the curb. Traffic polishes the exposed
        // floor in two broken wheel tracks, including through the main gate.
        float grime=1-smoothstep(.013f,.18f+.33f*finishTex.a,edge);
        float tire=abs(abs(x.x-.19f*sin(z*.63f))-.81f);
        float trail=(1-smoothstep(.066f,.114f,tire))*smoothstep(.33f,.64f,finishTex.a)
                   *(.68f+.32f*finishTex.b)*(1-smoothstep(10.f,15.f,z));
        s.tint*=1.f-.26f*grime-.32f*trail;
        s.tint*=1.f+.22f*finishTex.g;
        if(x.x>5.f){
            // Oil has soaked into the floor of the turbine hall.
            float oil=smoothstep(.52f,.68f,finishTex.a);
            s.tint*=1-float3(.42f,.45f,.50f)*oil;
            trail+=.7f*oil;
        }
        tex.a=saturate(tex.a+.19f*trail-.31f*grime);
        s.rough=clamp(s.rough-.12f*trail+.22f*grime,.22f,.84f);
        float stripe=min(abs(a-1.36f),abs(x.x-(x.x<0?-13.08f:10.88f)));
        if(stripe<.045f || (stripe<.17f && stripe>.13f && grid(z*1.34f)<.24f))coat(s,ivory,intact*.78f);
        if(abs(z-5.62f)<.073f && a>3.1f && a<13.55f)coat(s,yardColor(float2(sign(x.x)*8,3))*1.86f,intact);
        if(abs(z-13.76f)<.064f && a<8.65f)coat(s,band*1.4f,intact);
        if(abs(z-15.f)<.24f && a<7 && grid((x.x+x.z)*1.47f)<.24f)coat(s,yellow,intact);
        if(z<.48f && grid((a-z)*1.92f)<.25f)coat(s,yellow,.74f*intact);
        // An illuminated route ribbon in each hall leads toward the gallery.
        if(a>5.f && abs(z-13.11f)<.45f){
            float coverage=hallChevron(x.xz,r.d,max(pixel,floorTexel));
            // Worn pigment may fade, but a broad wear patch must not erase
            // the center of a route marker or detach its wings.
            float pigment=mix(.72f,1.f,intact);
            coat(s,x.x>0?yellow:float3(.12f,1.93f,1.68f),coverage*pigment);
        }
        if(z>11.9f && z<12.56f && x.x>deckX && grid((x.x+z)*1.7f)<.265f)coat(s,yellow,intact);
        if(x.x<-5.4f && x.x>-8.15f && abs(z-2.24f)<.12f)coat(s,p[2].x>0?float3(2.8f,.05f,.02f):band,intact);
        // Flush grating, drain rails and stamped pedestrian stripes.
        if(abs(a-4.48f)<.135f || abs(a-14.58f)<.125f){
            layer=SheetSteel;
            s.mat=0;s.rough=.27f;s.tint=float3(.74f);
            if(grid(z*13)<.29f)s.tint*=.12f;
        }
        s.tint*=.37f+.63f*smoothstep(.001f,.011f,seam);
        // Dirt, paint flakes and occlusion below the fallen hardware.
        if(wreck<.37f) {
            float ash=(1-smoothstep(-.14f,.36f,wreck))*(.34f+.66f*tex.a);
            s.tint*=1-.78f*ash;
            tex.a*=1-.71f*ash;
            float2 coord=uv*13.5f;
            float seed=hash21(floor(coord));
            float2 chip=rotate2(fract(coord)-.5f,seed*9.f);
            float profile=max(abs(chip.x)-.29f,abs(chip.y+chip.x*.18f)-.065f-seed*.12f);
            if(profile<.051f && seed<ash*.34f){
                s.tint*=.19f;
                if(profile<0){
                    s.mat=0;s.rough=.37f;
                    s.tint=profile>-.026f?float3(.7f):mix(float3(.18f),band,seed);
                    s.tilt=chip*(.72f+seed);
                }
            }
        }
    }else if(h.id==2){
        layer=Clad;
        s.mat=0;s.tint=float3(1.30f,1.27f,1.01f);s.rough=.46f;
    }else if(h.id==22){
        // Non-slip gallery deck. Traction strips run across each incline.
        layer=TreadPlate;
        shift=deckSeed(uv)*SLAB_SHIFT;
        s.mat=0;s.rough=.41f;s.tint=float3(1.10f,.88f,.67f);
        up=float3(0,-h.n.z,h.n.y);
        float sideEdge=min(x.x-deckX,yardX-x.x);
        if(sideEdge<.26f || abs(z-landingZ)<.11f || abs(z-11.72f)<.11f)
            s.tint=grid((x.x+x.z)*1.82f)<.25f?yellow:float3(.079f);
        if(grid(x.x*.795f)<.009f || grid(z*.53f)<.007f)s.tint*=.24f;
        if(z>landingZ && grid(z*2.12f)<.026f)s.tint*=1.68f;
        if(abs(x.x-14.51f)<.082f)coat(s,ivory,intact);
        s.ao=.36f+.64f*smoothstep(.04f,.64f,sideEdge);
    }else if(h.id==24){
        layer=CoatedSteel;
        s.mat=0;s.tint=yellow;
        float dy=abs(y-4.13f);
        if(dy>.185f || grid(x.x*.53f)<.027f)s.tint=float3(.16f);
        if(dy<.089f && grid((x.x+y)*2)<.27f)s.tint=float3(.06f);
    }else if(h.id>=25 && h.id<=27){
        bool crossLink=h.id==25, gallerySign=h.id==26, service=x.x< -3.f;
        float u=crossLink?(x.z-sign(x.z)*5.24f)*sign(h.n.x):
                -(x.x-(gallerySign?14.93f:service?-6.775f:0.f))*sign(h.n.z);
        float v=y-(crossLink?3.07f:gallerySign?3.6f:3.12f);
        int label=crossLink?(x.x*h.n.x>0?7:(x.x<0?5:1)):gallerySign?4:service?6:7;
        bool ok=service?p[2].x==0:p[2].x>0;
        float3 ink=h.id==27?(ok?float3(.02f,1,.61f):float3(1,.023f,.012f)):
                    (x.x<0?float3(.01f,1,.79f):float3(1,.54f,.04f));
        s.tint=float3(.095f,.13f,.17f);
        if(abs(v)>.282f)s.tint=ink;
        if(abs(v+.277f)<.027f)s.emission=2.6f*ink;
        if(abs(h.n.y)<.2f) {
            float text=yardLabel(float2(u,v),label,gallerySign?.081f:.066f,2.f*aa);
            s.emission=mix(s.emission,float3(1.98f)+ink*.55f,text);
        }
        if(gallerySign && abs(abs(u)-2.26f)<.36f && abs(v)<.206f
                && grid((abs(u)+abs(v))*2.86f)<.136f)s.emission=ink*2.1f;
    }else if(h.id==28){
        layer=Clad;
        s.mat=0;s.tint=float3(.33f,.40f,.48f);
        if(grid(z*.78f)<.036f || grid(x.x*.49f)<.025f)s.tint*=.17f;
    }else if(h.id==8 || h.id==23){
        // The two gates are roller shutters. The scan has the slats.
        layer=Shutter;
        float c=abs(h.id==23?x.x+6.775f:x.x);
        s.tint=float3(.51f,.47f,.42f);s.rough=.42f;
        if(c>1.29f || y<.146f)s.tint*=.16f;
        if(abs(y-.352f)<.124f && grid((c-y)*2.3f)<.238f)coat(s,yellow,intact);
        // No entry.
        if(abs(y-1.58f)<.395f && c<.405f)
            coat(s,abs(y-1.58f)<.057f && c<.26f?ivory:float3(1.64f,.086f,.026f),intact);
        s.ao=.14f+.86f*smoothstep(0.f,.37f,min(min(y,2.75f-y),1.5f-c));
    }else if(h.id==Beam || h.id==Pipe){
        // ceilingFinish() paints both.
        s.mat=0;s.rough=.33f;s.tint=float3(2.92f,2.65f,2.30f);
        if(grid(x.x*.5f)<.021f)s.tint*=.26f;
    }else if(kit){
        BoxFace face=boxFace(h,x);
        s=boxSurface(face,h,x,band,aa);
        box=boxSpot(face,h,x,layer);
    }else{
        int id=h.id-32;
        float4 b=id>=0?yardBoxes[max(0,id)]:float4(-yardX,-yardZ,yardX,yardZ);
        float2 interval=side?b.yw:b.xz;
        float halfSpan=.5f*(interval.y-interval.x);
        float u=(uv.x-.5f*(interval.x+interval.y))*sign(h.n.x-h.n.z);
        float rim=halfSpan-abs(u);
        float2 panel=float2(uv.x*.625f,y*.83f);
        float2 gap=abs(fract(panel)-.5f);
        float d=min(.5f-gap.x,.5f-gap.y);
        float pour=hash21(floor(panel));
        s.tint=float3(1.31f,1.14f,.98f)*(.83f+.3f*pour);
        s.tint*=.82f+.4f*extra.a;
        bool machine=id==10 || id==11;
        bool start=id==18 || id==19;
        layer=CastWall;
        // Every panel shows another part of the scan, so no repeat shows.
        shift=(pour+.61f*float(id)+.3f*(h.n.x-h.n.z))*SLAB_SHIFT;
        // Paint follows the pores, with most abrasion confined to the
        // lower panels. Filter coverage in metres instead of thresholding it.
        intact=smoothstep(.078f,.265f,wear-.086f*(1-smoothstep(.12f,.62f,y)));
        float stripe=min(y-1.30f,abs(y-1.414f)-.033f)+.004f*(tex.b-.5f);
        // Blue pigments take up more light than the oxides and yellows.
        gloss=intact*(1-smoothstep(-aa,aa,stripe));
        coat(s,band*(1.76f-.55f*band.b),gloss);
        // Water runs down from the steel strip and from every joint. It
        // leaves dust and rust in streaks that fade out below.
        float fall=max(exp(-1.3f*abs(2.93f-y)),.45f*exp(-2.6f*(1.f-fract(panel.y))));
        s.tint*=1-float3(.42f,.50f,.58f)*fall*smoothstep(.47f,.66f,extra.a+.13f*(finishTex.b-.5f));
        if(y<.14f || abs(y-3.07f)<.14f){
            layer=SheetSteel;
            s.mat=0;s.tint=float3(.49f,.54f,.63f);
        }
        if(y>3.21f){
            // Ribbed sheets clad the hall above the steel strip. The booth has
            // vents there, in flat ones.
            layer=id==31?CoatedSteel:Clad;shift=0;
            s.mat=0;s.rough=.47f;
            s.tint=float3(1.55f,1.42f,.98f);
        }
        if(rim<.158f){
            layer=CoatedSteel;gloss=0;
            s.tint=float3(.095f);
            // Counted from the edge, the stripes go on around the corner.
            float ink=(grid((y+copysign(rim,-u)*.69f)*2.5f)-.26f)/2.5f;
            coat(s,yellow,intact*(1-smoothstep(-aa,aa,max(max(rim-.126f,y-1.34f),ink))));
            s.tint*=1.f+1.8f*(1-smoothstep(.011f-aa,.011f+aa,abs(rim-.098f)));
            // The guard is a folded plate that stands off the concrete.
            s.tilt.x-=.7f*sign(uv.x-.5f*(interval.x+interval.y))*smoothstep(.150f-aa,.156f,rim);
        }
        if((machine || start) && halfSpan>1.36f && rim>.16f){
            float center=start?0.f:2.33f;
            int label=start?(x.z<0?2:3):(x.x<0?0:1);
            if(start){
                if(y>.2f && y<2.94f){
                    coat(s,band*1.74f,intact);
                    gloss=intact;
                }
                float number=1.58f*bayNumberDistance(float2(u,y-1.77f)/1.58f,x.z>0);
                float direction=arrowDistance(float2(abs(u)-2.36f,y-1.68f));
                coat(s,ivory,intact*(1-smoothstep(-aa,aa,min(number,direction))));
                center=.62f;
            }else{
                if(y<2.f){
                    // Fan housings or coolant risers, one next to the other.
                    kit=true;
                    float2 v=x.x>0?turbinePoint(u,y):float2((fract(u*.573f+.5f)-.5f)*1.745f,y-1.f);
                    box=x.x>0?moduleSpot(v.x,v.y+1.f,true,h):moduleSpot(u,y,false,h);
                    layer=Machines;
                    s={0,float3(1.24f,1.19f,.80f),float3(0),1,.28f,float2(0),0};
                    if(id==11){
                        // Coolant occupies 736 rows over 1.8 m. Keep the
                        // footprint in the same units as moduleSpot.
                        foot.across.y*=408.9f/640.f;
                        foot.along.y*=408.9f/640.f;
                        float line=abs(y-1.47f);
                        float glass=1-smoothstep(-aa,aa,max(line-.050f,abs(v.x)-.74f));
                        s.emission=band*((1.2f-12.f*line)*glass);
                    }else if(abs(length(v)-.727f)<.011f)s.emission=band*.68f;
                }else if(y<2.91f)s.tint=band*1.46f;
            }
            coat(s,ivory,intact*yardLabel(float2(u,y-center),label,min(.090f,(halfSpan-.23f)/18),2.f*aa));
        }else if(halfSpan>1.16f){
            if(id>=20 && id<=23){
                float edge=max(abs(u)-1.06f,abs(y-1.78f)-.68f);
                float field=intact*(1-smoothstep(-aa,aa,edge));
                coat(s,band*1.57f,field);
                gloss=max(gloss,field);
                float number=bayNumberDistance(float2(u,y-1.78f),x.z>0);
                coat(s,ivory,intact*(1-smoothstep(-aa,aa,number)));
            }
        }
        if(halfSpan<.53f && rim>=.158f && y<2.87f){
            layer=SheetSteel;
            s.mat=0;s.tint=float3(.67f,.63f,.6f);
        }
        if(id<2 && id>=0 && y<2.75f && a<1.82f)s.tint=float3(.155f);
        // Recessed form ties and a two-sided chamfer on the casting joints.
        // Use metric distances so tie holes are round on both panel axes.
        if(s.mat==4 && rim>.158f){
            float2 cell=fract(panel)-.5f;
            float2 scale=float2(1.6f,1.f/.83f);
            float2 offset=(cell-sign(cell)*float2(.426f,.416f))*scale;
            float radius=length(offset);
            float2 joint=(.5f-gap)*scale;
            float groove=min(joint.x,joint.y);
            float close=1-smoothstep(.004f,.013f,aa);
            float cut=1-smoothstep(.004f-aa,.006f+aa,groove);
            float bevel=1-smoothstep(.006f,.015f+aa,groove);
            s.tint*=1.f-.63f*cut-.12f*bevel+.12f*close*(1-smoothstep(.001f,.005f,abs(groove-.015f)));
            s.tilt+=.47f*sign(cell)*(1-smoothstep(.005f,.015f+aa,joint));
            if(radius<.046f){
                float hole=1-smoothstep(.014f-aa,.016f+aa,radius);
                float lip=1-smoothstep(.002f,.006f+aa,abs(radius-.019f));
                float2 radial=offset/max(radius,.001f);
                s.tint*=1.f-hole*.77f+lip*(.09f-.29f*radial.y)*close;
                s.tilt-=radial*lip*.49f*close;
            }
        }
        // Steel kick strip and a thin return over each panel joint.
        if(y<.14f){
            s.tint*=y>.117f?1.97f:.64f;
            if(y<.032f || grid(uv.x*1.25f)<.006f)s.tint*=.16f;
        }else if(s.mat==4){
            float rust=smoothstep(.53f,.82f,finishTex.a+.38f*(finishTex.b-.5f));
            float stain=(1-smoothstep(.14f,.61f,y))+.57f*(1-smoothstep(.0f,.156f,d));
            s.tint*=1-float3(.24f,.37f,.51f)*rust*stain;
            // The mop leaves a dark foot, and boots and cases their black
            // marks above it.
            float foot=1-smoothstep(.10f,.30f+.42f*finishTex.a,y);
            s.tint*=1-float3(.36f,.40f,.44f)*foot;
            s.tint*=1-.62f*finishTex.g*(1-smoothstep(.42f,.80f,y));
            if(layer==CastWall && gloss>.5f)layer=PaintedWall;
            // The paint lies on the wall as a skin. Where it ends, its edge
            // catches the light.
            s.tint*=1+1.1f*gloss*(1-gloss)*(1-smoothstep(.0008f,.004f,aa));
        }
        if(id==30){
            // The orange lip marks the exact upper edge of the overlooking wall.
            layer=CoatedSteel;
            s.mat=0;s.rough=.29f;s.tilt=0;
            s.tint=float3(.235f,.261f,.29f);
            if(y>1.43f){
                float post=grid(u*.6f);
                float line=min((post-.044f)/.6f,min(abs(y-1.62f)-.062f,abs(y-2.04f)-.086f));
                coat(s,yellow,1-smoothstep(-aa,aa,line));
                if(y>1.74f && y<1.915f && post>.051f)
                    s.tint*=.11f+.89f*smoothstep(.16f-9.73f*aa,.16f+9.73f*aa,grid((u+y)*6.88f));
            }else {
                float seam=min((grid(u*1.2f)-.07f)/1.2f,(grid(y*.78f)-.03f)/.78f);
                s.tint*=.12f+.88f*smoothstep(-aa,aa,seam);
            }
        }else if((id==12 || id==13 || id==14 || id==15 || id==40 || id==41
               || (id<0 && x.x< -17.9f && z<12.4f)) && rim>.12f && y>.13f && y<2.85f){
            // Workshop lockers, ventilation slots and instrument panels.
            float u0=fract(uv.x*.922f)-.5f;
            float pick=hash21(float2(floor(uv.x*.922f),float(id)));
            s.mat=0;s.rough=.42f;s.tilt=0;
            s.tint=mix(float3(1.08f,.94f,.72f),float3(2.06f,1.77f,1.34f),pick);
            box=lockerSpot(u0/.922f,y,h);
            if(abs(h.n.y)<.1f)instrument(s,float2(u0/.922f,y-1.51f),floor(uv.x*.922f),id,h.n,r,dist,pick,finishTex,x,p,atlas);
            // A monitor in the door has a material of its own.
            kit=s.rough==.42f;
            layer=kit?Machines:CoatedSteel;
        }else if(id==31 && rim>.13f){
            // The screened operator booth on the landing.
            float hgt=y-rise;
            if(hgt>.79f && hgt<2.19f){
                s.mat=0;s.tint=float3(.066f,.105f,.153f);s.rough=.14f;s.tilt=0;
                if(grid(u*.84f)<.044f || abs(hgt-1.73f)<.034f)s.tint=float3(.4f,.43f,.44f);
                // Frosted panes with the office light on behind them, two to a
                // bay, in rubber seals. Blinds hang half down over a counter.
                // Kept short: more here slows every pixel of the pass.
                float seal=min(.243f-grid(u*1.68f-.5f)/1.68f,.27f-abs(hgt-1.38f));
                if(seal>0){
                    float pane=hash21(float2(floor(u*1.68f),dot(h.n,float3(3,0,7))));
                    float slat=mix(.42f+.58f*fract(hgt*16.f),.71f,saturate(65.f*aa));
                    float lit=hgt>1.27f+.24f*pane?slat:hgt>1.19f?hgt-.45f:.27f;
                    s.tint=float3(.03f);
                    s.emission=float3(.23f,.36f,.39f)*(lit*(.62f+.5f*pane));
                }
            }else{
                // A folded steel frame holds the panels.
                float2 frame=float2(grid(u*1.05f)-.051f,grid(hgt*.64f)-.042f)/float2(1.05f,.64f);
                float fold=min(frame.x,frame.y);
                if(fold<0){
                    s.mat=0;s.rough=.46f;s.tint=float3(1.32f,1.12f,.90f);
                    float turn=1-smoothstep(.002f,.010f+aa,-fold);
                    if(frame.x<frame.y)s.tilt=float2(sign(uv.x-.5f*(interval.x+interval.y))*
                        sign(fract(abs(u)*1.05f+.5f)-.5f)*turn*.8f,0);
                    else s.tilt=float2(0,sign(fract(hgt*.64f+.5f)-.5f)*turn*.8f);
                    s.tint*=1+.5f*turn;
                }else s.tint*=.55f+.45f*smoothstep(0.f,.028f,fold);
                if(hgt>1.83f && hgt<2.345f && grid(u*1.05f)>.12f){
                    float v=(fract(hgt*14.f+.5f)-.5f)/14.f;
                    float vent=1-smoothstep(.011f-aa,.014f+aa,abs(v));
                    float lip=1-smoothstep(.002f,.007f+aa,abs(v+.018f));
                    s.tint*=1.f-.92f*vent+.45f*lip;
                    s.tilt.y+=.48f*lip;
                    s.rough=mix(s.rough,.95f,vent);
                }
                if(abs(hgt-2.57f)<.05f && grid((u+hgt)*3)<.21f)coat(s,yellow,intact);
            }
        }
        if(id>=0 && yardCargo[id]==0){
            // Nothing cast or folded ends in a perfect edge: a small round
            // catches the light, and what brushes past wears it.
            float4 b=yardBoxes[id];
            bool lid=h.n.y>.5f;
            float2 away=lid?min(x.xz-b.xy,b.zw-x.xz):float2(rim,yardTops[id]-y);
            float2 bend=1-smoothstep(0.f,.013f+aa,away);
            s.tilt+=bend*(lid?sign(x.xz-.5f*(b.xy+b.zw)):float2(sign(uv.x-.5f*(interval.x+interval.y)),1))*.85f;
            float bare=saturate(max(bend.x,bend.y)*2.f)*smoothstep(.34f,.62f,finishTex.b+.5f*(wear-.5f));
            s.tint=mix(s.tint,float3(.93f,.84f,.76f),bare*.6f);
        }
        s.ao=(.25f+.75f*smoothstep(.0f,.5f,min(y,yardH-y)))*(.52f+.48f*smoothstep(0.f,.52f,rim));
    }
    float room=s.ao;
    bool metal=s.mat==0 && s.rough>.12f && !kit;
    float grain=metal?.19f:(s.mat==4?.38f:.82f);
    if(metal){
        float scuff=finishTex.g*smoothstep(.28f,.58f,finishTex.a);
        s.tint*=.98f+.45f*(finishTex.r-.5f)+.31f*(finishTex.a-.5f);
        s.tint+=float3(1.17f,1.04f,.91f)*scuff;
        s.rough=clamp(s.rough+.28f*(finishTex.a-.5f)-.15f*scuff,.13f,.82f);
        s.tilt.y+=.13f*(finishTex.r-.5f);
    }
    if(!kit)s.tint*=max(.19f,1.f+(tex.b-.5f)*grain);
    applyYardTile(s,h,uv,layer,shift,foot,kit,box,colors,detail,tex);
    // Apply damage after the scan, including its unpainted labels and fittings.
    if(finishCase && shaped && yardCargo[h.id-32]!=0)
        s.tint*=caseFinish(x,h.id-32,p,aa);
    if(layer==Machines && h.id==42){
        int fan=x.z>0?1:0;
        float2 slope=r.d.zy/max(.04f,abs(r.d.x));
        turbineRotor(s,turbinePoint(x.z,y),slope,aa,p[98+fan],p[100+fan],as_type<uint>(p[254][2+fan]),fan==0?p[255].xy:p[255].zw);
    }
    // Paint fills the pores: it has a soft shine where concrete has none.
    if(s.mat==4)s.rough=mix(s.rough,.30f+.24f*s.rough,gloss);
    if(h.id==2 || h.id==Beam || h.id==Pipe || h.id==24 || h.id==28)
        ceilingFinish(s,h,x,-r.d,aa,finishTex.r,p,hybrid,lamps);
    if(abs(h.n.y)<.1f && (h.id==3 || h.id>=32)){
        int block=h.id-32;
        if(block<0 || yardCargo[max(0,block)]==0){
            YardLamp lamp=wallLamp(block,side,side?x.x:x.z,uv.x);
            float2 eye=-float2(dot(r.d,tangent),r.d.y),place=uv;
            float facing=saturate(-dot(h.n,r.d));
            if(shaped){
                // Only boxRefine moved the hit behind a folded face. Flat
                // workshop lockers also use the kit textures, even on the
                // outer wall where there is no yardBoxes entry.
                float4 b=yardBoxes[block];
                float2 out=h.n.xz*(select(b.xy,b.zw,h.n.xz>0)-x.xz);
                place+=eye*((out.x+out.y)/max(.05f,facing));
            }
            uint face=side?uint(h.n.x>0):2u+uint(h.n.z>0);
            bool failed=lamps==Dark || lampOut(faceCircuits(block,face,p),lamp.slot);
            lampFinish(s,lamp,place,eye,facing,aa,finishTex.r,failed,
                       lensBase[4*(block<0?YARD_COUNT:block)+face]+lamp.slot,p,lamps==Lit);
        }
    }
    float2 slope=(tex.rg-.5f)*(metal || kit?.027f:.059f)+s.tilt;
    float3 n=normalize(h.n+tangent*slope.x+up*slope.y);
    constexpr sampler interp(filter::linear,address::clamp_to_edge);
    float3 v=(x+.17f*h.n+float3(yardX,0,yardZ))/float3(2*yardX,yardH,2*yardZ);
    v.z=.5f*(clamp(v.z,.004f,.996f)+p[2].x);
    float4 probe=float4(probes.sample(interp,v,level(0)));
    float3 open=probe.rgb;
    // Projected shadows cover the floor. Walls and cover take theirs here.
    // Without a strip the bounce is like that of any wall with no fitting,
    // which the learned surface models know. Bounce scaled down under dead
    // tubes is not: only the analytic shader takes that as an input, and
    // the callers of the models remove it from the decoded color instead.
    uint cast=castersAt(x,h.n,p);
    if(hybrid)probe=relight(false,probes,probe,x+.17f*h.n,p,cast);
    else if(cast!=0u || anyOutage(p)){
        bool strips=anyOutage(p) && deadStripNear(true,x+.17f*h.n,p);
        if(strips || cast!=0u)probe=relight(true,probes,probe,x+.17f*h.n,p,strips,false,cast);
    }
    // The cool half of the building fades into the warm one.
    float3 lamp=mix(mix(lampColor(-1),lampColor(1),smoothstep(-1.7f,1.7f,x.z)),band,.11f);
    float direct=0;
    float3 spec=0;
    float2 corner=floor(x.xz/float2(5,6)-float2(.5f,0))*float2(5,6)+float2(2.5f,0);
    if(hybrid)for(int k=0;k<4;k++){
        float2 c=corner+float2(5*(k%2),6*(k/2));
        if(abs(c.x)>yardX || abs(c.y)>yardZ)continue;
        float3 delta=float3(c.x,4.96f,c.y)-x;
        float power=13.9f*bankPower(bankOut(c,p))/(1.2f+dot(delta,delta));
        float3 dir=normalize(delta);
        float incoming=power*saturate(dir.y)*saturate(dot(n,dir));
        if(cast!=0u)incoming*=1.f-fighterShade(x,delta,p,cast);
        direct+=incoming;
        spec+=incoming*frontGloss(n,-r.d,dir,s.rough,frontF0(s));
    }
    float light=.15f+.85f*probe.a;
    float3 accents=p[2].z*float3(.62f,.22f,.045f)*s.tint*saturate(1-h.t*.32f)*saturate(dot(n,-r.d));
    if(hybrid && abs(x.z)<.74f && a<1.9f)accents+=(p[2].x>0?float3(.02f,.44f,.55f):float3(.8f,.036f,0))*.24f*exp(-3.f*abs(y-2.8f));
    // Approximate the broad ambient reflection of the metal in shadow.
    accents+=s.metallic*frontF0(s)*(hybrid?probe.rgb+.094f:BOUNCE_SCALE*probe.rgb);
    if(hybrid){
        accents+=lamp*spec*light;
        s.tint*=1-s.metallic;
    }
    return {s,n,probe.rgb,hybrid?lamp:open,accents,dist,hybrid?direct*light:room,hybrid?0.f:probe.a,powr(1.f-saturate(dot(n,-r.d)),4.f)};
}
// The floor around each fighter in the caster atlas: square tiles, three in
// a row.
constant float CASTER_REACH=2.f;

// The share of the light the fighters leave a floor point (caster.metal). In
// a duel there is one fighter, at p[1].xy, if any (bit 9 of p[203].z).
inline float teamShadow(float2 x,constant float4 *p,texture2d<half> shadow) {
    constexpr sampler s(filter::linear,address::clamp_to_edge);
    bool duel=p[2].y==0;
    int count=duel?int(as_type<uint>(p[203].z)>>9&1u):int(p[2].y)-1;
    float2 atlas=float2(shadow.get_width(),shadow.get_height());
    float side=atlas.y*.5f;
    half result=1;
    for(int i=0;i<count;i++) {
        float4 pair=duel?p[1]:p[5+i/2];
        float2 d=x-((i&1)?pair.zw:pair.xy);
        if(dot(d,d)>=CASTER_REACH*CASTER_REACH)continue;
        // Half a texel inside the tile keeps its neighbors out.
        float2 at=clamp((d/CASTER_REACH*.5f+.5f)*side,.5f,side-.5f);
        result=min(result,shadow.sample(s,(float2(i%3,i/3)*side+at)/atlas,level(0)).r);
    }
    return float(result);
}
// One pixel of the world. Without `neural` no network runs, and the weights go
// unread.
template<bool neural>
inline half4 yardPixel(uint i,constant half4 *weights,constant float4 *p,texture2d<float> map,texture3d<half> probes,
                       texture2d_array<float> colors,texture2d_array<float> detail,texture2d<float> finish,
                       texture2d<half> shadow) {
    Ray r=bayRay(i,p,rasterOffset(i,p));
    // Share the full material code between the primary and the reflected
    // ray. A second pass is only needed for the polished ground floor.
    float3 color=0;
    float depth=0, reflectance=0;
    #pragma clang loop unroll(disable)
    for(int bounceIndex=0; bounceIndex<2; bounceIndex++){
        Hit h;
        int past=-1;
        // A ray that passes over the edge of a box goes on behind it. The
        // reflection in the floor is too blurred to show the shape of one.
        #pragma clang loop unroll(disable)
        for(int walk=0;;walk++){
            h=yardArchitecture(r,p,past);
            if(bounceIndex!=0 || walk==1 || !boxKit(h) || boxRefine(r,h))break;
            past=h.id-32;
        }
        float4 tex;
        float3 lit=shade<neural>(yardLight<true>(r,h,p,map,probes,finish,colors,detail,depth,tex),weights);
        if(bounceIndex){
            color=mix(color,min(lit,1.48f),reflectance);
            break;
        }
        depth=h.t;
        color=lit;
        if(h.id==1 || h.id==22)color*=teamShadow((r.o+depth*r.d).xz,p,shadow);
        if(h.id!=1)break;
        reflectance=sheen(tex,-r.d.y);
        r=floorRay(r,h,tex,map);
    }
    return half4(half3(color),half(depth));
}
kernel void frontline(device half4 *hdr,constant half4 *weights,constant float4 *p,
                     texture2d<float> map [[texture(0)]],texture3d<half> probes [[texture(1)]],
                     texture2d_array<float> colors [[texture(5)]],texture2d_array<float> detail [[texture(6)]],
                     texture2d<float> finish [[texture(4)]],texture2d<half> shadow [[texture(2)]],uint i [[thread_position_in_grid]]) {
    if(outsideRaster(i,p))return;
    hdr[i]=yardPixel<true>(i,weights,p,map,probes,colors,detail,finish,shadow);
}
kernel void frontlinePlain(device half4 *hdr,constant half4 *weights,constant float4 *p,
                     texture2d<float> map [[texture(0)]],texture3d<half> probes [[texture(1)]],
                     texture2d_array<float> colors [[texture(5)]],texture2d_array<float> detail [[texture(6)]],
                     texture2d<float> finish [[texture(4)]],texture2d<half> shadow [[texture(2)]],uint i [[thread_position_in_grid]]) {
    if(outsideRaster(i,p))return;
    hdr[i]=yardPixel<false>(i,weights,p,map,probes,colors,detail,finish,shadow);
}
