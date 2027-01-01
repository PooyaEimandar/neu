// Shared by muzzle bursts, hits on fighters and strikes on the arena.
// RGB is premultiplied radiance. Zero opacity adds light without dimming
// the background. The final composite tone maps it together with the scene.
#ifdef FIRE_VERTEX
// Glancing hits carry momentum along the plate. The normal component
// throws fragments clear of it, even for a perpendicular shot.
vec3 impactVelocity(vec3 incoming,vec3 normal,vec3 radial,float a,float b) {
    vec3 skim=incoming-normal*dot(incoming,normal);
    return radial*(.75+3.7*b*b)+normal*(.6+2.55*a)+skim*(1.4+3.1*b);
}

// Make the streak follow the projected velocity. The bright end points
// forward. A spark travelling towards the eye collapses to a small dot.
vec2 sparkOffset(vec2 uv,vec3 eye,vec3 velocity,float age,float seed) {
    vec2 tangent=velocity.xy-eye.xy*(velocity.z/eye.z);
    float speed=length(tangent);
    vec2 axis=speed>.0001 ? tangent/speed : vec2(1.,0.);
    float width=max(.003+.002*seed,eye.z*.00082);
    float trail=min(.115,speed*(.006+.006*seed)*min(1.,(age+.47)*.55));
    return axis*(uv.x*(width+trail)-trail*.54)+vec2(-axis.y,axis.x)*(uv.y*width);
}
#else
uniform highp sampler2D noiseMap;
uniform bool linearOutput;

vec4 particle(vec2 q,vec3 style,float age) {
    float r2=dot(q,q),edge=max(0.,1.-r2);
    float kind=style.x,power=style.y;
    if(kind==5. || kind==6.) {
        float shard=step(abs(q.x*.38+q.y),.64-.33*q.x)*step(q.x,-q.y+.74);
        float flash=step(.87,sin(age*.64+style.z*88.));
        vec3 tint=kind==6. ? vec3(.42,.78,.94) : vec3(.22,.19,.15);
        vec3 col=tint*(.13+style.z*.56+flash*1.17);
        return vec4(col,1.)*(power*shard);
    }
    if(kind==9. || kind==10.) {
        float core=kind==9. ? edge*edge/(1.+19.*r2) : edge*max(0.,1.-abs(q.y)*1.35);
        return vec4(mix(vec3(.16,.52,1),vec3(1),core)*power*core,0);
    }
    if(kind==8.) {
        // The contact is hotter than the short, uneven flare around it.
        float flare=max(0.,1.-abs(q.y+.17*q.x)*10.)*(1.+.55*q.x);
        float core=edge*edge/(1.+33.*r2);
        float light=power*(core+.24*flare*flare*edge);
        return vec4(mix(vec3(1.,.20,.023),vec3(1.,.88,.64),edge*edge*edge)*light,0.);
    }
    if(kind==11.) {
        float across=q.y*(1.8-.7*q.x);
        float core=max(0.,1.-across*across)*edge*(.7+.65*q.x);
        float heat=clamp((.65+.35*q.x)*exp(-.095*age),0.,1.);
        vec3 hot=mix(vec3(1.,.115,.009),vec3(1.,.88,.53),heat);
        return vec4(hot*power*(core*core+.11*edge*edge),0.);
    }
    if(kind==1.)return vec4(vec3(.93,.27,.037)*power*edge*edge/(1.+17.*r2),0);
    if(kind==3.) {
        float heat=max(0.,1.-abs(q.y)*(1.5-.4*q.x))*edge*(1.+.55*q.x);
        return vec4(power*heat*vec3(1,.21+.4*heat,.035+.12*heat),0);
    }

    // Advect the same material-map samples as fire.metal. Each packet has
    // its own seed and moves with the simulation clock, including at 30 FPS.
    vec2 uv=q*2.4+style.z*127.+vec2(-.054,-.081)*age;
    vec2 warp=textureLod(noiseMap,uv/2048.,0.).rg-.5;
    float n=.53*warp.x+.27*textureLod(noiseMap,(uv+warp*.49)*.0014,0.).g
                     +.14*textureLod(noiseMap,uv*.0033,0.).r
                     +.06*textureLod(noiseMap,uv*.008,0.).g-.235;
    float gas=clamp(edge+n*1.62-.19,0.,1.)*edge;
    if(kind==12.) {
        vec3 shade=vec3(.24,.22,.19)+vec3(.64,.32,.10)*exp(-age*.73);
        return vec4(shade,1.)*(power*gas);
    }
    if(kind==0.) {
        vec3 shade=vec3(.34,.38,.42)*(.82+n)+vec3(2.8,.75,.13)*exp(-age*1.12);
        return vec4(shade,1.)*(power*gas);
    }
    float heat=gas*(1.-.43*q.x);
    vec3 flame=mix(vec3(2.65,.30,.018),vec3(6,3.9,1.38),smoothstep(.27,1.,heat));
    return vec4(power*flame*heat,0.);
}

// Without a floating-point attachment the destination has already been
// tone mapped. Keep smoke and shard coverage intact in that path too.
vec4 particleOutput(vec4 c) {
    if(linearOutput)return c;
    float coverage=c.a>0. ? c.a : 1.;
    vec2 q=gl_FragCoord.xy/vec2(960,540)-1.;
    vec3 x=c.rgb/coverage*(1.03-.12*dot(q,q));
    x=x*(2.51*x+.03)/(x*(2.43*x+.59)+.14);
    return vec4(coverage*pow(clamp(x,0.,1.),vec3(1./2.2)),c.a);
}
#endif
