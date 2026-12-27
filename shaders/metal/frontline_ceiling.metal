// World-aligned ceiling panels, recessed air returns, structural beams
// and paired service pipes. Pipe centers match yardArchitecture.
inline float3 pipeProfile(float x) {
    float origin=5.f*round((x-.52f)*.2f);
    return x-origin<.52f?float3(origin+.37f,4.91f,.132f):float3(origin+.67f,4.91f,.082f);
}

// `fill` adds the light that stands for bounces.
inline void ceilingFinish(thread Surface &s,Hit h,float3 x,float3 eye,float aa,float grit,constant float4 *p,
                          bool fill=true,YardLamps lamps=Lit) {
    float facing=saturate(dot(h.n,eye));
    float2 gridCenter=yardGrid(x.xz);
    float2 q=x.xz-gridCenter;
    float2 a=abs(q);
    float3 alloy=float3(1.16f,1.04f,.92f);
    float3 dark=float3(.16f,.18f,.20f);
    if(h.id==2){
        float2 pitch=float2(1.25f,1.5f);
        float2 local=(fract(x.xz/pitch+float2(0,.5f))-.5f)*pitch;
        float2 seam=.5f*pitch-abs(local);
        float gap=min(seam.x,seam.y);
        float lip=1-smoothstep(.002f,.008f+aa,abs(gap-.024f));
        s.tint*=1.12f+.23f*hash21(floor(x.xz/pitch+float2(0,.5f)));
        s.tint*=.17f+.83f*smoothstep(.007f-aa,.016f+aa,gap)+lip*.54f;
        s.tilt+=sign(local)*lip*.38f*step(seam,seam.yx);
        float bolt=length(seam-.065f);
        if(bolt<.021f)s.tint=bolt<.012f?alloy*2.1f:dark;
        // Paired return grilles, with sloping louvers set into dark recesses.
        float vent=abs(a.x-2.32f);
        if(vent<.172f){
            float slot=fract(x.z*12.f+.5f)-.5f;
            s.tint=dark;
            if(vent>.141f || seam.y<.039f)s.tint=alloy*.74f;
            else {
                float fin=1-smoothstep(.12f,.18f+aa*6,abs(slot));
                s.tint*=.38f+fin*(2.1f+slot*4.f);
                s.tilt.y+=fin*.57f;
            }
        }
        float3 tint=lampColor(gridCenter.y);
        // Light rolls off along the sheet instead of a screen-space halo.
        float2 delta=max(a-float2(.25f,1.34f),0.f);
        // The sheet lights the room too. The recess doesn't: its lens does.
        uint outage=bankOut(gridCenter,p);
        bool recess=a.x<.34f && a.y<1.48f;
        if(lamps!=Dark || !recess)
            s.emission+=tint*bankPower(outage)*frontDiffuse(s)*((fill?.105f:0.f)+.81f/(1.f+dot(delta,delta)*8.f));
        if(recess){
            s.tint=dark;
            float d=min(.34f-a.x,1.48f-a.y);
            if(abs(d-.026f)<.012f)s.tint=alloy*1.6f;
            if(a.x<.012f)s.tint=alloy;
            YardLamp light={float2(copysign(.125f,q.x),0),1.39f,.112f,tint,true,0};
            lampFinish(s,light,q,eye.xz,facing,aa,grit,lamps==Dark || (outage&(q.x<0?1u:2u))!=0,
                       bankBit(gridCenter)+uint(q.x>=0),p);
        }
    }else if(h.id==Beam){
        float y=abs(x.y-4.96f);
        float z=abs(x.z-2.42f-round((x.z-2.42f)/6.f)*6.f);
        float joint=grid((x.x-1.25f)/2.5f)*2.5f;
        bool flange=y>.232f;
        s.tint*=flange?1.53f:.65f;
        if(flange && z<.088f)s.tint*=.48f;
        if(abs(y-.232f)<.014f || abs(z-.095f)<.008f)s.tint=alloy*1.96f;
        if(joint<.154f){
            s.tint*=joint<.142f?.71f:.13f;
            float screw=length(float2(joint-.086f,flange?z-.075f:y-.147f));
            if(screw<.03f)s.tint=screw<.019f?alloy*2.5f:dark;
        }
        if(fill)s.emission+=frontDiffuse(s)*.21f;
    }else if(h.id==Pipe){
        float3 pipe=pipeProfile(x.x);
        float run=grid(x.z/1.5f)*1.5f;
        float rim=1-smoothstep(.004f,.014f+aa,abs(run-.063f));
        s.mat=5;s.metallic=.12f;s.rough=.36f;
        s.tint=(pipe.z>.1f?yardColor(float2(pipe.x,x.z)):float3(.61f,.66f,.70f))*(.85f+.23f*grit);
        if(run<.08f){
            s.mat=0;s.tint=alloy*(.41f+rim*2.52f);s.rough=.23f;
        }
        float highlight=1-smoothstep(.018f,.15f,abs(h.n.x+.42f));
        if(fill)s.emission+=frontDiffuse(s)*(.13f+.25f*saturate(-h.n.y))+.044f*highlight;
    }else if(h.id==28 || h.id==24){
        bool canopy=h.id==28;
        float2 v=canopy?x.xz:x.zx;
        float center=canopy?-14.13f:copysign(2.26f,x.z);
        float span=canopy?2.27f:2.34f;
        float c=canopy?round(v.y/span)*span:8.63f+round((v.y-8.63f)/span)*span;
        float strip=abs(v.x-center);
        if(strip>.21f && grid(v.x*3.2f)<.04f)s.tint*=.32f;
        if(h.n.y<-.9f && abs(c)<(canopy?12.f:11.9f)){
            YardLamp light={float2(center,c),span*.41f,.109f,float3(.70f,.83f,1.f),true,0};
            int bit=canopy?11+int(round(c/span)):1+int(round((c-8.63f)/span))+(center>0?3:0);
            bool failed=lamps==Dark || (as_type<uint>(p[203].x)&(1u<<bit))!=0;
            lampFinish(s,light,v,canopy?eye.xz:eye.zx,facing,aa,grit,failed,128u+uint(bit),p,lamps==Lit);
        }
    }
}
