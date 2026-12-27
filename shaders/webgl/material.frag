#version 300 es
// Bake the two Frontline finish maps once, as in lighting.metal.
precision highp float;
precision highp int;
uniform bool finish;
out vec4 tile;
vec2 rotate2(vec2 v,float angle) {
    float c=cos(angle),s=sin(angle);
    return mat2(c,s,-s,c)*v;
}
float hash21(vec2 q) {
    vec3 a=fract(q.xyx*.1031);
    a+=dot(a,a.yzx+33.33);
    return fract((a.x+a.y)*a.z);
}
float periodic(vec2 uv,float scale) {
    vec2 point=uv*scale,f=fract(point);
    vec2 a=fract(floor(point)/scale)*scale,b=fract((floor(point)+1.)/scale)*scale;
    f=f*f*(3.-2.*f);
    return mix(mix(hash21(a),hash21(vec2(b.x,a.y)),f.x),
               mix(hash21(vec2(a.x,b.y)),hash21(b),f.x),f.y);
}
float stone(vec2 uv) {
    return .22*periodic(uv,32.0)+.28*periodic(uv,128.0)+.30*periodic(uv,512.0)
          +.20*periodic(uv,1024.0);
}

vec4 concrete(vec2 p) {
    vec2 uv=p/2048.0;
    float z=stone(uv);
    vec2 slope=vec2(stone(uv+vec2(1./2048.,0.0)),stone(uv+vec2(0,1./2048.)))-z;
    float broad=.4*periodic(uv,4.0)+.32*periodic(uv,8.0)+.28*periodic(uv,16.0);
    float chip=periodic(uv,256.0);
    float grit=hash21(vec2(p));
    float pits=smoothstep(.76,.89,chip+.12*(grit-.5));
    float pigment=.5+.7*(broad-.5)+.92*(z-.5)+.22*(grit-.5)-.28*pits;
    return vec4(.5+slope*2.5,pigment,.62*broad+.38*chip);
}
vec4 coating(vec2 uv) {
    float brush=.57*periodic(uv*vec2(1,32.0),32.0)+.43*periodic(uv*vec2(1,16.0),16.0);
    float nick=0.;
    // Stagger three periodic grids. Each short score has its own direction
    // and fades to a point before reaching the edge of its cell.
    for(int k=0;k<3;k++){
        float scale=float(8<<k);
        vec2 q=uv*scale+vec2(.39,.63)*float(k);
        vec2 cell=fract(floor(q)/scale)*scale;
        float seed=hash21(cell+float(k*317));
        vec2 d=rotate2(fract(q)-.5,hash21(cell+56.0)*3.14159);
        float w=abs(d.y)+d.x*d.x*.13;
        nick=max(nick,smoothstep(.65,.92,seed)*(1.-smoothstep(.001,.009+float(k)*.005,w)));
    }
    float wash=.57*periodic(uv*vec2(16,1.0),8.0)+.43*periodic(uv*vec2(8,1.0),32.0);
    float patina=.44*periodic(uv,4.0)+.26*periodic(uv,16.0)+.18*periodic(uv,64.0)
                +.12*periodic(uv,256.0);
    return vec4(brush,nick,wash,patina);
}
void main() {
    tile=finish ? coating(gl_FragCoord.xy/1024.0) : concrete(floor(gl_FragCoord.xy));
}
