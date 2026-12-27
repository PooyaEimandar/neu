#version 300 es
precision highp float;
uniform highp sampler2D scene, depthMap;
uniform vec2 frame;
uniform float exposure;
uniform int layer,stage; // 0 direct, 1 HDR scene, 2 resolved HDR with meshes
uniform bool linearTarget;
out vec4 color;

void main() {
    vec2 uv=gl_FragCoord.xy/frame;
    gl_FragDepth=stage==2 ? 1. : texture(depthMap,uv).r;
    vec3 rgb=texture(scene,uv).rgb;
    if(layer==0 && stage!=2) {
        if(texelFetch(scene,ivec2(uv*vec2(textureSize(scene,0))),0).a>.5)
            gl_FragDepth=1.;
        if(!linearTarget)rgb=4.*rgb*rgb;
    }
    if(layer==0 && stage!=1) {
        rgb=max(rgb,vec3(0));
        vec2 q=2.*uv-1.;
        rgb*=1.03-.12*dot(q,q);
        rgb=rgb*(2.51*rgb+.03)/(rgb*(2.43*rgb+.59)+.14);
        rgb=pow(clamp(rgb,0.,1.),vec3(1./2.2));
    }
    color=vec4(rgb*exposure,1.);
}
