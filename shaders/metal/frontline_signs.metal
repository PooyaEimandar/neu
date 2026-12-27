// Wall and gantry lettering in local paint coordinates. The instrument
// readouts have a separate bitmap font. Negative distance is inside ink.
inline float signBox(float2 q,float2 halfSize) {
    float2 d=abs(q)-halfSize;
    return min(max(d.x,d.y),0.f)+length(max(d,0.f));
}

inline float signLetter(float2 q,char c) {
    float x=q.x,y=q.y;
    float2 a=abs(q);
    float left=signBox(q+float2(1.48f,0),float2(.52f,3));
    float top=signBox(q-float2(0,2.5f),float2(2,.5f));
    float foot=signBox(q+float2(0,2.5f),float2(2,.5f));
    float mid=signBox(q,float2(2,.5f));
    float uprights=signBox(float2(a.x-1.48f,y),float2(.52f,3));
    float oval=abs(signBox(q,float2(.42f,1.44f))-1.06f)-.52f;
    switch(c) {
        case 'O': return oval;
        case 'C': return max(oval,min(x,a.y-1.11f));
        case 'G': return min(max(oval,min(x,1.10f-abs(y-1.11f))),
                            signBox(q-float2(1,-.43f),float2(1,.48f)));
        case 'U': return max(abs(signBox(float2(x,min(y,0.f)),float2(.42f,1.44f))-1.06f)-.52f,y-3.f);
        case 'S': {
            float upper=abs(signBox(q-float2(0,1.25f),float2(.53f,.29f))-.96f)-.5f;
            float lower=abs(signBox(q+float2(0,1.25f),float2(.53f,.29f))-.96f)-.5f;
            return min(max(upper,min(x-.53f,1.76f-y)),max(lower,min(-x-.53f,1.76f+y)));
        }
        case 'R': case 'P': case 'B': {
            float2 v=float2(x,(c=='B'?a.y:y)-1.25f);
            float bowl=abs(signBox(v,float2(.5f,.28f))-.97f)-.5f;
            float leg=max(abs(x+.49f*y)-.57f,max(y,-3.f-y));
            return min(min(left,bowl),c=='R'?leg:4.f);
        }
        case 'L': return min(left,foot);
        case 'T': return min(top,signBox(q,float2(.53f,3)));
        case 'I': return min(min(top,foot),signBox(q,float2(.53f,3)));
        case 'H': return min(uprights,mid);
        case 'E': case 'F': return min(min(left,top),min(max(mid,x-1.38f),c=='E'?foot:4.f));
        case 'N': return min(uprights,max(a.y-3.f,abs(x+.50f*y)-.54f));
        case 'A': case 'V': {
            float leg=max(a.y-3.f,abs(a.x-.93f+(c=='A'?.20f:-.20f)*y)-.52f);
            return c=='A'?min(leg,signBox(q+float2(0,.86f),float2(1.15f,.47f))):leg;
        }
        case 'Y': return min(signBox(q+float2(0,1.38f),float2(.53f,1.62f)),
                    max(abs(y-1.5f)-1.5f,abs(a.x-.49f*y)-.56f));
        default: return 4.f;
    }
}

inline float yardLabel(float2 uv,int label,float unit,float pixel) {
    constexpr char letters[]={
        'C','O','O','L','A','N','T', 'T','U','R','B','I','N','E',
        'S','O','U','T','H',0,0,     'N','O','R','T','H',0,0,
        'G','A','L','L','E','R','Y', 'F','I','L','T','E','R','S',
        'S','E','R','V','I','C','E', 'B','A','Y','S',0,0,0
    };
    float2 q=uv/unit;
    if(label==7)q.x-=2.5f;
    if(abs(q.y)>3.5f || abs(q.x)>=17.5f)return 0;
    int slot=int(floor(q.x*.2f+.5f));
    q.x-=5*slot;
    int center=label==2 || label==3 || label==7?2:3;
    int index=slot+center;
    if(index<0 || index>=7)return 0;
    float aa=clamp(.62f*pixel/unit,.008f,.49f);
    return 1-smoothstep(-aa,aa,signLetter(q,letters[7*label+index]));
}

// A compact stencil alphabet. Each row occupies a nibble, top row first.
inline bool yardStencil(float2 q,int label){
    constexpr uint C=0x788887u,O=0x699996u,L=0x88888fu,A=0x699f99u,N=0x9ddbb9u,
        T=0xf66666u,U=0x999996u,R=0xe99ea9u,B=0xe9e99eu,I=0xf6666fu,E=0xf8e88fu,
        S=0x78861eu,H=0x99f999u,F=0xf88e88u,P=0xe99e88u,
        G=0x788b97u,Y=0x996222u,V=0x999966u;
    constexpr uint glyphs[]={C,O,O,L,A,N,T,T,U,R,B,I,N,E,0,S,O,U,T,H,0,0,N,O,R,T,H,0,G,A,L,L,E,R,Y,F,I,L,T,E,R,S,S,E,R,V,I,C,E,0,B,A,Y,S,0,0,0,0,P,I,T,0,0};
    float2 uv=float2(q.x+17.f,3.f-q.y);
    if(any(uv<0) || uv.x>=35.f || uv.y>=6.f)return false;
    int x=int(uv.x),y=int(uv.y);
    if(x%5==4)return false;
    return ((glyphs[label*7+x/5]>>(23-y*4-x%5))&1)!=0;
}
