// Recessed service instruments. Physical panel IDs use the same wall, face
// and world-space column as neu/world/arena/battle/damage.h. One panel is one
// piece of glass.
inline float panelBox(float2 q,float2 h,float radius,float aa) {
    float2 d=abs(q)-h+radius;
    return 1-smoothstep(-aa,aa,length(max(d,0.f))+min(max(d.x,d.y),0.f)-radius);
}
inline float panelDigit(float2 q,int n,float aa) {
    constexpr uint digits[]={0x77,0x24,0x5d,0x6d,0x2e,0x6b,0x7b,0x25,0x7f,0x6f};
    uint bits=digits[n];
    int row=int(clamp(round(1-q.y),0.f,2.f));
    int seg=(q.y>0?1:4)+(q.x>0?1:0);
    float horizontal=(bits&(1u<<(row*3)))?panelBox(q-float2(0,1-row),float2(.43f,.09f),.045f,aa):0;
    float vertical=(bits&(1u<<seg))?panelBox(abs(q)-.5f,float2(.09f,.41f),.045f,aa):0;
    return max(horizontal,vertical);
}
// Three instruments share one cut-out. Each cabinet has a fixed channel,
// engineering units and scale. All layout below uses front-facing coordinates.
inline bool panelType(float2 uv,int channel){
    constexpr uint P=0xe99e88u,A=0x00759fu,R=0xe99ea9u,M=0x9ff999u,
                   L=0x88888fu,S=0x78861eu,slash=0x112448u;
    constexpr uint glyphs[]={R,P,M,L,slash,S,P,A,0};
    if(any(uv<0)||uv.x>=15 || uv.y>=6)return false;
    int x=int(uv.x),y=int(uv.y);
    return x%5!=4 && ((glyphs[3*channel+x/5]>>(23-y*4-x%5))&1);
}
inline float3 panelReadout(float2 v,int channel,float pick,float clock,float aa,float3 ink) {
    float3 paper=float3(.55f,.71f,.76f);
    float3 amber=float3(.98f,.39f,.058f);
    float3 col=float3(.002f,.006f,.01f)+ink*.009f;
    float2 g=abs(v);
    float reading=136.f+738.f*pick+3.f*sin(floor(clock*4)*.1309f+pick);
    if(v.y>.73f) {
        col+=ink*(.042f+.032f*(1-v.x));
        if(abs(v.y-.746f)<.006f)col+=ink*.55f;
        if(yardStencil((v-float2(-.566f,.866f))*float2(56,51),5))col+=paper;
        if(v.x>.58f && v.x<.927f && grid(v.x*19)<.335f && abs(v.y-.864f)<.038f)
            col+=ink*(v.x<.79f+.12f*pick?.85f:.15f);
        if(abs(v.x+.938f)<.009f && abs(v.y-.865f)<.068f)col+=ink*1.12f;
    } else if(v.y>-.379f && g.x<.929f){
        float2 plot=float2(v.x,v.y-.169f);
        float2 boundary=float2(.915f,.47f)-abs(plot);
        float2 coord=(plot+float2(.916f,.47f))*float2(6.f,8.5f);
        float2 lines=float2(grid(coord.x),grid(coord.y));
        if(min(boundary.x,boundary.y)>0){
            col+=ink*(.016f+.067f*(1-smoothstep(.008f,.037f,min(lines.x,lines.y))));
            if((boundary.x<.021f && grid(coord.y*5)<.087f) ||
               (boundary.y<.024f && grid(coord.x*5)<.081f))col+=paper*.42f;
            float t=plot.x*7.5f+pick*16+clock*1.57f;
            float wave=.125f*sin(t)+.061f*sin(t*1.71f)+.082f*cos(t*.35f);
            float pulse=wave+.047f*sin(t*3.4f)+.014f*sin(t*11)+.039f*cos(t*1.7f);
            float r=plot.y-pulse;
            if(channel==0){
                float2 dial=plot*float2(1.16f,1.f);
                float radius=length(dial);
                float angle=atan2(dial.x,dial.y);
                if(abs(angle)<2.36f && radius<.44f){
                    float level=(angle+2.36f)/4.72f;
                    float3 color=level>.8f?amber:ink;
                    if(radius>.344f && grid(level*49)<.416f)
                        col+=color*(level<reading*.001f?.93f:.105f);
                    if(radius<.3f && radius>.248f && grid(level*10)<.021f)col+=paper;
                    float theta=reading*.00472f-2.36f;
                    if(abs(theta-angle)*radius<.009f)col+=amber;
                    if(radius<.048f)col+=ink*.73f;
                }
            }else if(channel==1){
                float slot=floor(coord.x*3);
                float val=.17f+hash21(float2(slot,pick))*.59f+.16f*sin(clock*2+slot*.52f);
                float level=coord.y*.125f;
                if(grid(coord.x*3)<.38f && grid(level*24)<.39f){
                    col+=level<val?ink*(.22f+.91f*level):ink*.027f;
                    if(abs(level-val-.057f)<.018f)col+=amber;
                }
            }else{
                // A live pressure trace and a slowly varying set point.
                col+=ink*(1.04f*(1-smoothstep(.003f,.011f+aa*3,abs(r)))+.15f*exp(-abs(r)*44));
                col+=ink*.076f*step(r,0.f)*saturate(.56f+plot.y);
                float target=abs(plot.y+.206f+.041f*cos(t*.73f));
                col+=amber*.73f*(1-smoothstep(.002f,.011f+aa*2,target));
                if(abs(plot.y-.327f)<.005f && grid(v.x*18)<.32f)col+=amber*.39f;
            }
        }
    }else if(v.y<-.397f && v.y>-.935f && g.x<.93f){
        col+=ink*.036f;
        float2 digit=(v-float2(-.794f,-.668f))*float2(9.3f,6.65f);
        int pos=int(floor(digit.x/1.47f+.5f));
        int n=int(reading);
        if(pos>=0 && pos<3)col+=paper*panelDigit(digit-float2(1.47f*pos,0),pos==0?n/100:pos==1?(n/10)%10:n%10,aa*27);
        if(panelType(float2(v.x+.379f,-.70f-v.y)*float2(82,76),channel))col+=ink*.75f;
        if(v.x>-.109f && v.x<.87f){
            float row=(v.y+.875f)*7.2f;
            int bar=int(floor(row));
            float span=.21f+.61f*fract(pick+.41f*bar)+.036f*sin(clock*2+bar);
            if(row>=0 && bar<3 && grid(row)>.215f && grid(v.x*29)<.36f)
                col+=(bar==0?amber:ink)*(v.x<span?.66f:.071f);
        }
    }
    return col;
}
// What the hits have broken of one monitor, from the record of five words
// that the host keeps for each monitor hit (struct neu_wreck). A monitor that is
// broken without a record, as in the field capture, was hit in the middle.
constant uint WRECK_HITS=8,WRECK_WORDS=5;
// Bilinear interpolation on the same two rows of four as the impact graph.
inline float panelStress(float2 q,uint state) {
    float x=clamp(1.5f+q.x*(1.5f/.30369f),0.f,3.f);
    float y=clamp(.5f+q.y/.54f,0.f,1.f);
    uint a=2u*uint(x);
    uint b=min(a+2u,6u);
    float lower=mix(float((state>>a)&3u),float((state>>b)&3u),fract(x));
    float upper=mix(float((state>>(a+8u))&3u),float((state>>(b+8u))&3u),fract(x));
    return mix(lower,upper,y)/3.f;
}

struct Wreck {
    uint hits,stress;
    float tick,seed;
    float2 at[WRECK_HITS];
};
inline Wreck panelWreck(uint word,uint column,constant float4 *p) {
    Wreck w={};
    w.hits=1;
    w.seed=hash21(float2(word,column));
    uint key=word*32u+(column%32u);
    constant uint *record=(constant uint *)(p+38);
    for(uint i=0;i<uint(p[23].z);i++,record+=WRECK_WORDS){
        uint head=record[0];
        if((head&2047u)!=key)continue;
        w.hits=(head>>11)&15u;
        w.tick=float(head>>16);
        w.stress=(as_type<uint>(p[245+i/8][(i/2)%4])>>(16*(i%2)))&65535u;
        for(uint k=0;k<WRECK_HITS;k++)
            w.at[k]=float2(as_type<char2>(ushort(record[1+k/2]>>(16*(k%2)))))*.0025f;
        break;
    }
    return w;
}
// Metres to the edge of the glass still in the frame, negative where it has
// fallen out. The first hit only cracks it. Each later one knocks out a
// polygon of its own and widens the others, until only teeth are left along
// the frame.
inline float wreckGap(float2 q,thread const Wreck &w) {
    float gap=1,hits=float(w.hits);
    if(w.hits<2)return gap;
    float stress=panelStress(q,w.stress);
    for(uint i=0;i<w.hits;i++){
        float2 d=q-w.at[i];
        float reach=.019f+.044f*stress+.0085f*hits+.0115f*(hits-1.f-float(i));
        float r=length(d);
        if(r>1.5f*reach){
            gap=min(gap,r-1.45f*reach);
            continue;
        }
        constexpr float sides=9;
        float pick=w.seed+.618f*float(i);
        float turn=(atan2(d.y,d.x)*.159155f+.5f+fract(pick*7.f))*sides;
        float2 corner=floor(turn)+float2(0,1);
        float2 angle=(corner/sides-.5f-fract(pick*7.f))*6.283185f;
        float2 ends=reach*float2(.5f+.95f*hash21(float2(fmod(corner.x,sides),pick)),
                                 .5f+.95f*hash21(float2(fmod(corner.y,sides),pick)));
        float2 a=ends.x*float2(cos(angle.x),sin(angle.x));
        float2 side=ends.y*float2(cos(angle.y),sin(angle.y))-a;
        gap=min(gap,dot(d-a,normalize(float2(side.y,-side.x))));
    }
    if(w.hits>5){
        float2 lip=float2(.30435f,.27f)-abs(q);
        float along=(lip.x<lip.y?q.y:q.x+1.f)*21.f+w.seed*9.f;
        float tooth=(1.f-abs(fract(along)*2.f-1.f))*hash21(float2(floor(along),w.seed));
        float left=float(WRECK_HITS-w.hits);
        gap=min(gap,.002f+.024f*left+(.034f+.022f*left)*tooth-min(lip.x,lip.y));
    }
    return gap;
}
// The housing behind the missing glass at q, along a sightline that moves by
// slope for each metre of depth: the torn sheets of the panel, two circuit
// boards on the back plate, burnt where they were hit, and severed leads.
struct Innards {
    float3 tint;
    float2 tilt;
    float rough,metallic;
};
inline Innards wreckInside(float2 q,float2 slope,float gap,thread const Wreck &w,float aa) {
    constexpr float deep=.052f;
    constexpr float2 room=float2(.2995f,.2655f);
    float hits=float(w.hits);
    float fray=.5f+.5f*sin(q.x*173.f+2.3f*sin(q.y*131.f)+w.seed*40.f);
    float film=(.007f+.017f*fray)*saturate((7.5f-hits)*.2f);
    if(-gap<film){
        // The crystal layer peels off dark from the white diffuser sheets.
        float bare=smoothstep(.0015f,.0045f+aa,-gap);
        return {mix(float3(.035f,.024f,.055f),float3(.56f,.61f,.65f)*(.62f+.38f*fray),bare),
                float2(.4f*(fray-.5f)),.55f,0};
    }
    // Two severed leads hang from the top, in front of the boards.
    float2 c=q+slope*.016f;
    for(int k=0;k<3 && w.hits>2;k++){
        float pick=hash21(float2(k,w.seed));
        float end=.12f-.23f*pick;
        float line=-.19f+.17f*float(k)+.05f*pick+.016f*sin(c.y*(19.f+9.f*pick)+pick*30.f);
        float away=abs(c.x-line);
        if(c.y<end || away>.0032f+.5f*aa)continue;
        float3 cover=k==0?float3(.62f,.05f,.028f):k==1?float3(.06f,.15f,.52f):float3(.66f,.47f,.05f);
        if(c.y<end+.017f)cover=float3(.86f,.43f,.17f);
        return {cover*(1.12f-.6f*away/.0032f),float2((c.x-line)*240.f,0),.38f,c.y<end+.017f?.5f:0.f};
    }
    float2 wall=(room-sign(slope)*q)/max(abs(slope),1e-4f);
    float depth=min(wall.x,wall.y);
    if(depth<deep){
        float2 inward=wall.x<wall.y?float2(-sign(slope.x),0):float2(0,-sign(slope.y));
        return {float3(.33f,.35f,.37f)*mix(.72f,.2f,saturate(depth/deep)),inward*2.4f,.46f,.45f};
    }
    float2 b=q+slope*deep;
    float fine=1.f-smoothstep(.0014f,.005f,aa);
    Innards s={float3(.31f,.33f,.35f),float2(0),.5f,.5f};
    // The back plate, with stamped vents along its top.
    if(b.y>.19f && abs(b.x)<.25f){
        float vent=grid(b.x*24.f);
        s.tint*=vent<.21f?.16f:1.f;
        s.tilt.x=.5f*step(vent,.27f)*step(.21f,vent);
    }
    float2 main=b-float2(-.09f,-.015f),supply=b-float2(.172f,-.045f);
    float mainEdge=max(abs(main.x)-.152f,abs(main.y)-.178f);
    float supplyEdge=max(abs(supply.x)-.084f,abs(supply.y)-.142f);
    s.tint*=.34f+.66f*smoothstep(0.f,.02f,min(mainEdge,supplyEdge));
    bool board=true;
    if(mainEdge<0){
        s={float3(.03f,.125f,.066f),float2(0),.42f,0};
        float lane=main.y*58.f;
        float2 run=float2(floor(main.x*13.f),floor(lane));
        s.tint+=float3(.05f,.12f,.055f)*(fine*step(.42f,hash21(run+w.seed))*(1.f-smoothstep(.1f,.24f,abs(fract(lane)-.5f))));
        float2 cell=floor(main/.061f),at=(fract(main/.061f)-.5f)*.061f;
        float kind=hash21(cell+3.7f);
        float2 size=float2(.011f+.013f*fract(kind*7.f),.009f+.014f*fract(kind*13.f));
        float chip=max(abs(at.x)-size.x,abs(at.y)-size.y);
        if(kind>.38f && chip<.0032f){
            bool legs=chip>0;
            s.tint=legs?float3(.52f,.53f,.5f)*(grid((abs(at.x)>size.x?at.y:at.x)*210.f)<.25f?1.f:mix(.55f,.18f,fine)):
                float3(.022f,.023f,.026f);
            if(!legs && abs(at.y-.4f*size.y)<.0014f && abs(at.x)<.6f*size.x)s.tint=mix(s.tint,float3(.4f),fine);
            s.rough=.36f;
            if(chip>-.0022f && !legs)s.tilt=.6f*(abs(at.x)-size.x>abs(at.y)-size.y?float2(sign(at.x),0):float2(0,sign(at.y)));
        }else{
            float2 small=floor(main/.0155f),off=(fract(main/.0155f)-.5f)*.0155f;
            float part=hash21(small+19.f);
            if(part>.7f && max(abs(off.x)-.0042f,abs(off.y)-.0024f)<0)
                s.tint=abs(off.x)>.0028f?float3(.55f,.54f,.5f):part>.86f?float3(.33f,.21f,.1f):float3(.03f);
        }
        if(mainEdge>-.0035f)s.tint=float3(.42f,.29f,.09f);
    }else if(supplyEdge<0){
        s={float3(.23f,.13f,.045f),float2(0),.55f,0};
        float2 core=abs(supply-float2(-.018f,.082f));
        float2 at=(fract(supply/.049f)-.5f)*.049f;
        float r=length(at);
        if(max(core.x-.043f,core.y-.036f)<0){
            s.tint=core.x<.028f?float3(.55f,.37f,.06f)*(.75f+.25f*step(.25f,grid(supply.y*160.f))):float3(.05f,.052f,.056f);
            s.tilt=float2(sign(supply.x+.018f)*step(.036f,core.x),sign(supply.y-.082f)*step(.029f,core.y))*.7f;
        }else if(supply.y<.03f && r<.019f && hash21(floor(supply/.049f)+5.f)>.3f){
            // Capacitors, seen on their scored tops.
            s.tint=r<.0145f?float3(.62f,.64f,.66f):float3(.03f,.045f,.1f);
            if(r<.0115f && min(abs(at.x),abs(at.y))<.0011f)s.tint*=mix(1.f,.25f,fine);
            s.tilt=at*step(.0135f,r)*60.f;
            s.metallic=r<.0145f?.5f:0.f;
        }
    }else board=false;
    // A flat cable joins the boards.
    float sag=b.y-.052f-.009f*sin(b.x*36.f);
    if(abs(sag)<.019f && b.x>.034f && b.x<.112f){
        s={float3(.42f,.44f,.47f)*mix(1.f,.55f+.45f*step(.2f,grid(sag*290.f)),fine),float2(0,.2f*cos(b.x*36.f)),.5f,0};
        board=false;
    }
    float2 rim=room-abs(b);
    s.tint*=.3f+.7f*smoothstep(0.f,.06f,min(rim.x,rim.y));
    float burn=0;
    for(uint i=0;i<w.hits;i++){
        float2 v=b-w.at[i];
        float phi=atan2(v.y,v.x),pick=w.seed*31.f+2.1f*float(i);
        float r=length(v)*(1.f+.21f*sin(5.f*phi+pick)+.13f*sin(11.f*phi-pick));
        // The first shots spend themselves on the glass.
        float force=saturate((hits-float(i)+1.f)*.25f)*(i==0?.6f:1.f);
        burn=max(burn,force*(1.f-smoothstep(.012f,.06f+.013f*hits,r)));
        if(board && w.hits>3 && r<(.008f+.0036f*hits)*force){
            s={float3(.018f),float2(0),.8f,0};
            board=false;
        }
    }
    s.tint*=1.f-.9f*burn;
    s.rough=mix(s.rough,.82f,burn);
    s.metallic*=1.f-burn;
    return s;
}
struct GlassFault {
    float dead,leak,grain,glint,cover;
    float3 fault;
};
inline GlassFault crackField(float2 q,float2 hit,float pick,float aa,float stress) {
    float2 delta=q-hit;
    float r=length(delta), theta=atan2(delta.y,delta.x);
    // Straight runs joined by small kinks, partial concentric fractures
    // and a crushed centre. Evaluate in metres to keep the cracks fixed.
    float2 grain=floor(q*920);
    float grit=hash21(grain);
    float spokes=theta*2.387324f+pick*6;
    float sector=floor(spokes);
    float rand=hash21(float2(sector,pick));
    float wobble=abs(fract(r*21+rand)-.5f)*.08f+abs(fract(r*58+rand)-.5f)*.037f;
    float line=(fract(spokes)-.18f-.64f*rand+wobble+sin(r*42+rand*92)*.071f)*r*.419f;
    float strength=1-smoothstep(.05f+rand*.35f,.12f+rand*.46f,r/(.68f+1.32f*stress));
    float branch=abs(line-(r-.036f-rand*.07f)*(.2f+rand*.5f));
    float arc=log(max(r,.003f))*3.6f+.22f*abs(fract(spokes+.21f)-.5f)+.19f*sin(theta*7);
    float scratch=grid(arc)*r*.27f;
    float fracture=1-smoothstep(.00005f,.00043f+aa,min(abs(line),branch+.0014f*rand));
    fracture=max(fracture,(1-smoothstep(.0001f,.00037f+aa,scratch))*(1-smoothstep(.038f,.185f*rand+.04f,r)));
    float2 stripId=floor(delta*float2(660,810));
    float vLine=hash21(float2(stripId.x,pick));
    float hLine=hash21(float2(pick,stripId.y));
    float inkRadius=.052f+.013f*sin(7*theta+pick)+.007f*cos(13*theta);
    float leak=smoothstep(inkRadius,inkRadius+.017f,r+.009f*grit);
    // Failed driver columns interrupt the picture in strips. Fractured
    // glass catches the light independently of the dark fluid underneath.
    float driver=hash21(float2(floor(delta.x*67),pick));
    float dead=mix(.056f,.81f,smoothstep(.012f,.14f,abs(delta.x)+.077f*driver));
    if(delta.y>0 && abs(delta.x)<.083f)dead*=.22f;
    if(delta.y<-.009f && delta.y>-.044f)dead*=.06f;
    float3 fault=float3(step(.949f,vLine),step(.957f,hLine),step(.927f,vLine))*.25f;
    fault*=1-smoothstep(.012f,.101f,min(abs(delta.x),abs(delta.y)));
    float debris=(1-smoothstep(.004f,.029f,r))*(.02f+.58f*grit*grit);
    float glint=fracture*strength*(.044f+rand*.19f+grit*.18f)+debris;
    return {dead,leak,rand,glint,smoothstep(.005f,.013f,r+.005f*grit),fault};
}

// The glass that is left in a wrecked monitor. Its later hits crack it too,
// each in the cell of glass nearest to it, and a broken edge catches light.
inline GlassFault wreckGlass(float2 q,thread const Wreck &w,float gap,float aa) {
    float stress=panelStress(q,w.stress);
    GlassFault f=crackField(q,w.at[0],w.seed,aa,stress);
    if(w.hits<2)return f;
    uint near=0;
    float best=1e9f;
    for(uint i=0;i<w.hits;i++){
        float r=distance_squared(q,w.at[i]);
        if(r<best){best=r;near=i;}
    }
    if(near>0){
        GlassFault own=crackField(q,w.at[near],fract(w.seed+.382f*float(near)),aa,stress);
        f.glint=max(f.glint,own.glint);
        f.grain=own.grain;
    }
    float chip=hash21(floor(q*430.f));
    // Keep its light the same as the pixels outgrow it.
    float lip=.0026f/(.0026f+aa);
    f.glint=max(f.glint,(1.f-smoothstep(.0006f,.0026f+aa,gap))*lip*(.1f+.34f*chip*chip));
    return f;
}

// Both active pixels and the entire bezel use the same column decision
// as neu/world. No fragments of an LCD can wrap around a cabinet corner.
inline bool lcdMounted(uint panel,uint face,int column){
    if(face>=4 || column<0 || column>=64)return false;
    return (lcdMounts[4*panel+face][uint(column)/32] & (1u<<uint(column%32)))!=0;
}

inline void instrument(thread Surface &s,float2 q,float column,int wall,float3 normal,
                       Ray rayIn,float dist,float pick,float4 finish,float3 x,constant float4 *p,bool atlas) {
    float aa=clamp(dist*.0007f,.00065f,.01f);
    float2 d=abs(q);
    bool side=abs(normal.x)>.5f;
    uint face=side?uint(normal.x>0):2u+uint(normal.z>0);
    uint index=wall<0?6u:(wall>=40?uint(wall-36):uint(wall-12));
    uint bit=uint(int(column)+24);
    if(!atlas && !lcdMounted(index,face,int(bit)))return;
    float2 housing=float2(.362f,.33f);
    float2 lip=housing-d;
    float edge=min(lip.x,lip.y);
    if(edge<-.024f)return;
    if(panelBox(q,housing,.023f,aa)<.01f){
        s.tint*=.27f+.73f*smoothstep(0.f,.024f,-edge);
        return;
    }
    uint word=(4u*index+face)*2u+bit/32u;
    bool broken=(as_type<uint>(p[24+word/4][word%4])&(1u<<(bit%32u)))!=0;
    bool blackout=(as_type<uint>(p[102+word/4][word%4])&(1u<<(bit%32u)))!=0;
    int channel=int(bit%3u);
    float3 ink=channel==0?float3(.99f,.436f,.078f):
               channel==1?float3(.05f,.45f,.89f):float3(.024f,.74f,.62f);
    float handed=sign(normal.x-normal.z);
    float2 local=float2(q.x*handed,q.y);
    s.mat=0; s.rough=.33f;
    s.tilt=0;
    s.tint=float3(.54f,.56f,.55f)*(.73f+.52f*pick);
    float seam=max(d.x-.30435f,d.y-.27f);
    if(seam>0){
        float bevel=1-smoothstep(.0f,.013f,edge);
        s.tilt+=.72f*sign(q)*step(lip,lip.yx)*bevel;
        s.tint*=mix(1.f,q.y>0?3.42f:.68f,bevel);
        if(edge<.003f || abs(edge-.016f)<.0015f || seam<.011f)s.tint*=.18f;
        if(!blackout && seam<.016f)s.emission=ink*(broken?.004f:.014f)*(1-seam/.016f);
        float2 screw=d-float2(.332f,.299f);
        float r=length(screw);
        if(r<.014f){
            s.tint=float3(r<.009f?1.84f:.102f);
            if(r<.0065f && min(abs(screw.x+screw.y),abs(screw.x-screw.y))<.0021f)s.tint*=.04f;
            s.tilt=screw*47;
        }
        if(q.y<-.28f && q.y>-.308f && abs(local.x-.124f)<.135f && grid(q.x*68.f)<.22f)s.tint*=.067f;
        float led=length(local-float2(-.26f,-.298f));
        if(led<.012f){
            s.tint*=.15f;
            s.emission=blackout?float3(0):(broken?float3(.85f,.133f,.018f):float3(.09f,.67f,.29f))*(1-smoothstep(.004f,.007f,led));
        }
        return;
    }
    float clock=p[23].w/60.f;
    float facing=saturate(dot(-rayIn.d,normal));
    Wreck wreck={};
    float gap=1;
    if(broken){
        wreck=panelWreck(word,bit,p);
        clock=wreck.tick/60.f;
        gap=wreckGap(q,wreck);
        if(gap<0){
            float2 slope=float2(side?rayIn.d.z:rayIn.d.x,rayIn.d.y)/max(facing,.12f);
            Innards inside=wreckInside(q,slope,gap,wreck,aa);
            // A material of its own: no scanned sheet steel or concrete.
            s.mat=1; s.tint=inside.tint; s.tilt=inside.tilt;
            s.rough=inside.rough; s.metallic=inside.metallic; s.emission=0;
            return;
        }
    }
    // Approximate the two reflected tube lights at the actual fixture spacing.
    // A separate, broad highlight covers the workshop's hanging canopy.
    float3 reflection=reflect(rayIn.d,normal);
    float2 view=float2(side?reflection.z:reflection.x,reflection.y);
    float scatter=finish.a+.22f*(finish.r-.5f);
    float glare=.003f+.21f*powr(1-facing,4.f);
    float2 canopy=x.xz+reflection.xz*((3.28f-x.y)/max(.04f,view.y));
    float2 strip=abs(canopy-yardGrid(canopy));
    float tube=(1-smoothstep(.055f,.13f,abs(strip.x-.125f)))*(1-smoothstep(1.23f,1.48f,strip.y));
    float sky=smoothstep(.065f,.46f,view.y);
    glare+=sky*(.092f*tube+.032f*(1-smoothstep(.03f,.26f,abs(canopy.x+14.13f)))+.018f);
    glare*=.46f+scatter+.11f*finish.g;
    float3 glass=float3(.57f,.77f,1.f)*glare;
    s.tint=float3(.038f,.047f,.061f); s.rough=.095f;
    float2 uv=(q-.005f*view/max(.18f,facing))*float2(handed,1);
    float2 v=uv/float2(.285f,.246f);
    float mask=panelBox(uv,float2(.285f,.246f),.007f,aa);
    float3 screen=panelReadout(v,channel,pick,clock,aa,ink);
    float scan=1-.123f*smoothstep(.1f,.46f,grid(uv.y*264))*saturate(1-dist*.52f);
    screen*=mask*scan*(.55f+.45f*facing)*(1-.17f*dot(v,v));
    s.emission=glass+screen;
    if(!broken){
        if(blackout)s.emission=glass;
        return;
    }
    GlassFault f=wreckGlass(q,wreck,gap,aa);
    float dead=f.dead, leak=f.leak,rand=f.grain,glint=f.glint;
    float3 fault=f.fault;
    float3 damaged=(screen*dead+fault*mask)*leak+glass*(.31f+.93f*rand);
    damaged+=float3(.085f,.013f,.135f)*leak*(1-leak);
    if(blackout)damaged=glass*(.31f+.93f*rand);
    s.emission=(damaged+float3(.59f,.8f,.91f)*glint)*f.cover;
    s.tint*=.31f+rand;
}
