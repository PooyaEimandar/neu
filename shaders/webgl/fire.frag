#version 300 es
flat in vec4 heat;
in vec2 uv;
out vec4 color;
void main() {
    color=particleOutput(particle(uv,heat.xyz,heat.w));
}
