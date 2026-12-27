#version 300 es
// materialMap from viewmodel.metal, shared by fire and fragment wear.
out vec4 material;
void main() {
    ivec2 xy=ivec2(gl_FragCoord.xy);
    float grain=vmNoise(xy),line=vmNoise(ivec2(xy.x/32,xy.y)),nick=0.;
    for(int k=0;k<4;k++){
        ivec2 b=ivec2(xy.x+k*291,xy.y+xy.x*(1+5*k)/16)&2047;
        nick=max(nick,smoothstep(.973,.998,vmNoise(ivec2(b.x/64,b.y))));
    }
    material=vec4(grain,vmNoise(xy.yx+49),.59*grain+.22*line+.19*vmNoise(xy/5),nick);
}
