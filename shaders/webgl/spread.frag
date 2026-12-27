#version 300 es
// Same pair of kernels as glowSpread, evaluated once per 4 x 4 block.
precision highp float;
uniform highp sampler2D highlights;
uniform bool linearTarget;
out vec4 color;

void main() {
    const float offset[7]=float[7](-5.32,-3.36,-1.42,0.,1.42,3.36,5.32);
    const float nearW[7]=float[7](0.,.0177,.3277,.3092,.3277,.0177,0.);
    const float farW[7]=float[7](.069,.147,.223,.122,.223,.147,.069);
    vec2 pixel=1./vec2(textureSize(highlights,0));
    vec3 sum=vec3(0);
    for(int y=0;y<7;y++) for(int x=0;x<7;x++) {
        float w=.070*nearW[x]*nearW[y]+.064*farW[x]*farW[y];
        vec3 rgb=textureLod(highlights,(gl_FragCoord.xy+vec2(offset[x],offset[y]))*pixel,0.).rgb;
        sum+=w*(linearTarget ? rgb : 4.*rgb*rgb);
    }
    color=vec4(linearTarget ? sum : sqrt(sum),1.);
}
