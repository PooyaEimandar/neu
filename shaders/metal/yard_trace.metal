// The footprint, top of each blocker, interlock and ramp dimensions are
// compiled from neu/world. The last two yard parameters hold floor heights.
inline float cameraFloor(constant float4 *p){return p[4].z;}
inline float botFloor(constant float4 *p){return p[4].w;}
inline float deckHeight(float2 q){
    return q.x<deckX ? 0.f : rise*saturate((rampEnd-abs(q.y))/(rampEnd-landingZ));
}
inline float2 slab(Ray r,float4 rect) {
    float2 a=(rect.xy-r.o.xz)*r.inv.xz,b=(rect.zw-r.o.xz)*r.inv.xz;
    float2 n=min(a,b),f=max(a,b);
    return float2(max(n.x,n.y),min(f.x,f.y));
}
inline float2 yardSpan(Ray r,float4 rect,float top){
    float2 t=slab(r,rect);
    if(top<yardH){
        float2 h=(float2(0,top)-r.o.y)*r.inv.y;
        t=float2(max(t.x,min(h.x,h.y)),min(t.y,max(h.x,h.y)));
    }
    return t;
}
// A continuous landing between two planar ramps. The side faces are
// bounded by the parapet and the full-height ramp partitions.
inline void gallery(Ray r,thread Hit &h){
    if(r.o.x<deckX && r.o.x+r.d.x*h.t<deckX)return;
    for(int j=-1;j<=1;j++){
        float slope=float(j)*rise/(rampEnd-landingZ);
        float denom=r.d.y+slope*r.d.z;
        float t=((j==0?rise:abs(slope)*rampEnd)-r.o.y-slope*r.o.z)/min(-.000001f,denom);
        if(denom>=0 || t<.0001f || t>=h.t)continue;
        float2 pos=r.o.xz+t*r.d.xz;
        float z=j*pos.y;
        if(pos.x>=deckX && (j==0?abs(pos.y)<=landingZ:z>=landingZ && z<=rampEnd))
            h={t,normalize(float3(0,1,slope)),22};
    }
}
inline bool gateOrRamp(Ray r,constant float4 *p){
    float2 t=slab(r,p[2].x==0?p[8]:serviceGate);
    if(t.x<t.y && t.y>.0001f && t.x<.9999f)return true;
    Hit ground={1.f,float3(0),0};
    gallery(r,ground);
    return ground.t<.9999f;
}
inline bool missingCase(int id,constant float4 *p){
    return (uint(p[7].z)&yardCargo[id])!=0;
}
inline bool yardBlocks(Ray r,uint k,constant float4 *p){
    float2 t=yardSpan(r,yardBoxes[k],yardTops[k]);
    return t.x<t.y && t.y>.0001f && t.x<.9999f && !missingCase(k,p);
}
inline bool yardHidden(float3 x,float3 v,constant float4 *p){
    Ray r=ray(x,v);
    for(int k=0;k<YARD_COUNT;k++) {
        if(yardBlocks(r,k,p))return true;
    }
    return gateOrRamp(r,p);
}
// `past` is the block that a ray has gone by, over an edge that is cut away.
inline Hit yardHit(Ray r,constant float4 *p,int past=-1){
    float3 extent=float3(yardX,yardH*.5f,yardZ);
    float3 center=float3(0,extent.y,0);
    float t=vmin((center-r.o)*r.inv+extent*abs(r.inv));
    int block=-1;
    // yardSpan for every block. What only the ray decides is worked out before.
    float2 start=r.o.xz*r.inv.xz,wide=abs(r.inv.xz);
    float level=r.o.y*r.inv.y;
    for(int k=0;k<YARD_COUNT;k++){
        float4 b=yardBoxes[k];
        float2 middle=fma(.5f*(b.xy+b.zw),r.inv.xz,-start),reach=.5f*(b.zw-b.xy)*wide;
        float2 n=middle-reach,f=middle+reach;
        float2 interval=float2(max(n.x,n.y),min(f.x,f.y));
        if(yardTops[k]<yardH){
            float high=fma(yardTops[k],r.inv.y,-level);
            interval=float2(max(interval.x,min(-level,high)),min(interval.y,max(-level,high)));
        }
        if(interval.x>0 && interval.x<interval.y && interval.x<t && k!=past && !missingCase(k,p)){
            t=interval.x;block=k;
        }
    }
    float3 x=r.o+t*r.d;
    float3 n=-face((x-center)/extent);
    int id=n.y>.5f?1:(n.y<-.5f?2:3);
    if(block>=0){
        float4 w=yardBoxes[block];
        float2 q=(2*x.xz-w.xy-w.zw)/(w.zw-w.xy);
        n=face(float3(q.x,2*x.y/yardTops[block]-1,q.y));
        id=32+block;
    }
    Hit h={t,n,id};
    gallery(r,h);
    for(int k=0;k<2;k++){
        float4 b=k==0?p[8]:serviceGate;
        float low=2.75f*abs(p[2].x-float(k));
        box(r,h,float3(.5f*(b.x+b.z),.5f*(yardH+low),0),float3(.5f*(b.z-b.x),.5f*(yardH-low),b.w),k==0?8:23);
    }
    return h;
}
// The steel boxes of the arena are drawn as what they are built of. A block is
// what stops a fighter and a bullet. What is drawn lies on it or up to 3 cm
// inside: its castings reach the block, posts and rails lie a hair behind them,
// chamfered where two faces meet, and the panels lie in between. These are the
// measures of the tiles in the kit (research/arena/boxes_models.py), in metres.
// `rim` is the distance from the nearer upright edge of a face, or on a lid from
// each of its edges, and depths count from the face of the block.
struct BoxShape {
    float2 cast;   // the castings: their rim and their height
    float rail;    // the depth of posts and rails
    float cut;     // where the depths behind two faces add up to this, a chamfer lies
    float4 panel;  // the panel below: its rim, foot, top and depth
    float4 upper;  // the foot and top of the one above, the half width of the plate
                   // in the middle and the pitch of the folds in a sheet
    float4 latch;  // a latch over the seam: its rim from and to, its foot and top
    float4 foot;   // a hollow at the floor: its rim from and to, its foot and top
};
enum BoxKind : uint { CaseLong, CaseHeavy, CabinetSide, ContainerSide, LidLong, LidWide };
constant BoxShape boxShapes[]={
    {float2(.150f,.155f),.0012f,.029f,float4(.098f,.122f,.832f,.020f),float4(.928f,1.072f,.25f,0),
        float4(.150f,.296f,.782f,.978f),float4(.235f,9,-1,.050f)},
    {float2(.132f,.116f),.0008f,.029f,float4(.104f,.136f,.898f,.020f),float4(9,9,.25f,0),
        float4(.176f,.254f,.792f,9),float4(.272f,.448f,.024f,.104f)},
    {float2(0),.0008f,.029f,float4(.061f,.110f,2.510f,.0125f),float4(9,9,-9,0),
        float4(9),float4(.014f,9,-1,.092f)},
    {float2(.178f,.118f),.0008f,.029f,float4(.180f,.142f,2.522f,.0245f),float4(9,9,-9,.275f),
        float4(9),float4(9)},
    {float2(.150f,.150f),.0012f,.029f,float4(.060f,0,0,.014f),float4(0),float4(9),float4(9)},
    {float2(.132f,.132f),.0010f,.029f,float4(.075f,0,0,.012f),float4(0),float4(9),float4(9)},
};
inline bool boxShaped(int block){
    return yardCargo[block]!=0 || block==16 || block==17 || (block>=24 && block<=27);
}
inline bool boxKit(Hit h){
    return h.id>=32 && boxShaped(h.id-32);
}
inline uint boxKind(int block,bool lid){
    bool longCase=block<4,tall=yardCargo[block]==0;
    return lid?(longCase?LidLong:LidWide):longCase?CaseLong:!tall?CaseHeavy:block<24?ContainerSide:CabinetSide;
}
// How deep a hollow lets a ray in. `room` is how far the ray is from each of its
// walls and `speed` how fast it nears them, for each metre of depth. The walls
// rise by `steep`, so the hollow is convex and the first of its planes counts.
inline float hollow(float4 room,float4 speed,float steep,float deep){
    return min(deep,vmin4(steep*room/max(.02f,1.f+steep*speed)));
}
// How deep a ray goes that enters a block at q, in metres from the middle of the
// face and up from the floor (from the middle too on a lid), and drifts by v for
// each metre of depth. Without a drift that is how deep the surface lies at q.
// Below zero, the ray passes over an edge of the box.
inline float boxDepth(uint kind,float2 q,float2 size,float2 v){
    constant BoxShape &b=boxShapes[kind];
    bool lid=kind>=LidLong;
    float2 at=lid?q:float2(q.x,q.y-size.y);
    float2 rim=size-abs(at),out=select(-v,v,at>0);
    bool floored=!lid && at.y<0; // no chamfer where a side meets the floor
    bool corner=all(rim<b.cast);
    float rail=corner?0.f:b.rail,cut=corner?.010f:b.cut;
    // The rim shrinks as the ray goes in, and the chamfer is met where the depth
    // makes up for it. A ray that drifts out faster than it goes in never does.
    float2 slant=(cut-rim)/max(1-out,.001f);
    if(floored)slant.y=0;
    float s=max(rail,max(slant.x,slant.y));
    float2 left=rim-out*s;
    if(floored)left.y=1;
    bool gone=any(left<rail-.0001f) || any(left+s<cut-.0001f);
    if(!corner){
        // The side of a casting stands in the way of a ray along a rail.
        float2 reach=max(rim-b.cast,0.f)/max(out,.0001f);
        float cast=max(reach.x,reach.y);
        if(cast<(gone?.1f:s) && all(rim-out*cast>=0))return cast;
    }
    if(gone)return -1;
    if(s>rail || corner)return s;
    q+=v*s;
    rim=left;
    float4 room,speed=float4(out.x,-out.x,-v.y,v.y);
    float deep=b.panel.w,steep=1;
    if(lid){
        room=float4(rim-b.panel.x,1,1);
        speed=float4(out,0,0);
    }else if(b.upper.w>0){
        // The folds of a container: hollows side by side, whole ones to a face.
        // Half a hollow lies at each post, whose side stops the ray.
        float span=2*(size.x-b.panel.x),pitch=span/round(span/b.upper.w);
        float d=rim.x-b.panel.x;
        deep=min(deep,rail+max(0.f,d)/max(out.x,.0001f));
        d-=pitch*round(d/pitch);
        room=float4(.329f*pitch+float2(d,-d),2*float2(q.y-b.panel.y,b.panel.z-q.y));
        steep=.527f;
    }else if(q.y<b.foot.w){
        room=float4(rim.x-b.foot.x,b.foot.y-rim.x,q.y-b.foot.z,b.foot.w-q.y);
        deep=.027f;
    }else{
        bool above=q.y>b.upper.x-.04f,latch=rim.x>b.latch.x && rim.x<b.latch.y;
        float2 span=above?float2(latch?b.latch.w:b.upper.x,b.upper.y):float2(b.panel.y,latch?b.latch.z:b.panel.z);
        room=float4(rim.x-b.panel.x,size.x-b.upper.z-rim.x,q.y-span.x,span.y-q.y);
    }
    return vmin4(room)<=0?s:s+hollow(room,speed,steep,deep-rail);
}
// Move a hit on a box to what is drawn there. The normal stays that of the face:
// the slopes are in the tile. False if the ray misses the box. Trace the same ray
// again without that block, and not a new one from behind it: what lies there has
// to look the same to the last bit once the box is broken, for the view memory.
inline bool boxRefine(Ray r,thread Hit &h){
    int id=h.id-32;
    float4 b=yardBoxes[id];
    float3 x=r.o+h.t*r.d;
    bool lid=h.n.y>.5f,side=abs(h.n.x)>.5f;
    float2 size=.5f*(b.zw-b.xy),q=x.xz-.5f*(b.xy+b.zw),v=r.d.xz;
    if(!lid){
        q=float2(side?q.y:q.x,x.y);
        v=float2(side?v.y:v.x,r.d.y);
        size=float2(side?size.y:size.x,.5f*yardTops[id]);
    }
    float into=max(.0001f,-dot(r.d,h.n));
    float s=boxDepth(boxKind(id,lid),q,size,v/into);
    if(s<0)return false;
    h.t+=s/into;
    return true;
}
// How far behind the face of a block, at x with the normal n, the surface lies.
inline float boxInset(int block,float3 x,float3 n){
    Hit h={0,n,32+block};
    return boxRefine(ray(x,-n),h)?h.t:0.f;
}
inline float3 yardColor(float2 x){
    float3 base=x.y<0?float3(.048f,.55f,.98f):float3(1.f,.185f,.039f);
    if(abs(x.y)>12.3f || abs(x.x)<5.2f)return base;
    if(x.x>0)return x.x>=deckX?float3(1.f,.36f,.018f):float3(1.f,.55f,.022f);
    return x.x< -12.45f?float3(.27f,.50f,1.f):float3(.018f,.94f,.72f);
}
inline float2 yardGrid(float2 p){
    return (floor(p/float2(5,6)+float2(0,.5f))+float2(.5f,0))*float2(5,6);
}
