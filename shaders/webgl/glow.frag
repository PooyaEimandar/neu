#version 300 es
precision highp float;
uniform highp sampler2D world;
uniform bool linearTarget;
out vec4 color;

// Match the 4 x 4 highlight prefilter of finish.metal in linear light.
void main() {
    ivec2 start=4*ivec2(gl_FragCoord.xy);
    vec3 sum=vec3(0);
    for(int i=0;i<16;i++) {
        vec3 v=texelFetch(world,start+ivec2(i%4,i/4),0).rgb;
        if(!linearTarget)v=4.0*v*v;
        sum+=v*smoothstep(.54,1.8,max(v.x,max(v.y,v.z)));
    }
    color=vec4(linearTarget ? sum/16. : sqrt(sum/16.)*.5,1);
}
