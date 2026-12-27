#version 300 es
precision highp float;
precision highp sampler2D;
uniform sampler2D weights;
out vec4 result;

// The NEUL material network in trace.metal. Only three continuous inputs
// vary in practice.metal. Sample their cube once per material at load time.
// X packs material and fill, Y packs specular and diffuse.
vec4 row(int i) { return texelFetch(weights, ivec2(i,0), 0); }
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    int material = p.x / 16;
    vec3 light = vec3(p.x % 16, p.y % 16, p.y / 16) / 15.0;
    vec4 a[8];
    for (int i=0; i<8; i++) {
        vec4 v = row(128+i) + row(material*8+i) + light.x*row(64+i)
               + light.y*row(72+i) + light.z*row(96+i);
        a[i] = max(v, 0.0);
    }
    vec4 color = row(432);
    for (int i=0; i<8; i++) {
        vec4 v = row(392+i);
        for (int j=0; j<32; j++) v += a[j/4][j%4]*row(136+j*8+i);
        v = max(v, 0.0);
        for (int j=0; j<4; j++) color += v[j]*row(400+i*4+j);
    }
    result = vec4(clamp(color.rgb, 0.0, 1.0), 1.0);
}
