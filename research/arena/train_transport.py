"""Fit small response models for shaders and armour. Run with --write to refresh inline weights.

No map captures are needed. Distances are in metres. Each example has
independent geometry so the held-out rows share no poses with the fit.
"""
import argparse
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np


def cargo(rng, n):
    # Integrate the solid angle of the visible faces. An isotropic diffuse
    # field loses that fraction of its hemisphere, less the case's own return.
    size = np.array([[2.45, 1.12, .65], [1.5, 1.12, 1.65], [1.45, 1.12, 2.1]])
    span = size[rng.integers(3, size=n)]
    face = rng.integers(3, size=n)
    x = rng.random((n, 3)) * span
    x[np.arange(n), face] = -rng.uniform(.001, 1.5, n)
    gap = -x[np.arange(n), face]
    u, v = (np.arange(n), (face + 1) % 3), (np.arange(n), (face + 2) % 3)
    area = span[u] * span[v]
    omega = np.zeros(n)
    for a in (x[u], span[u]-x[u]):
        for b in (x[v], span[v]-x[v]):
            omega += np.arctan2(a*b, gap*np.sqrt(gap**2+a*a+b*b))
    # How close the projected sample is to either edge of the face.
    edge = np.minimum(x, span-x)
    near = np.minimum(edge[u], edge[v])
    far = np.maximum(edge[u], edge[v])
    features = [area/(area+np.pi*gap**2), near/(near+gap), far/(far+gap)]
    return features, .35*omega/(2*np.pi), .28*features[0]


def fallen(rng, n):
    # Approximate the silhouettes of limbs, receivers and torsos by projected
    # ellipses. Two six-tap rings and a height test predict a wider cone integral.
    width = rng.uniform(.025, .32, n)
    length = rng.uniform(.045, .48, n)
    height = rng.uniform(.01, .62, n)
    a = rng.uniform(0, 2*np.pi, n)
    radius = rng.uniform(.05, 1.6, n)
    x, z = np.cos(a)*width*radius, np.sin(a)*length*radius

    def blocked(dx, dz):
        return ((x+dx)/width)**2 + ((z+dz)/length)**2 < 1

    phi = rng.uniform(0, 2*np.pi, n)
    rings = []
    for j, r in enumerate((.011, .035)):
        taps = [phi+(2*i+j)*np.pi/6 for i in range(6)]
        rings.append(np.mean([blocked(3.7*r*np.cos(t), 3.7*r*np.sin(t)) for t in taps], axis=0))
    # On the inner ring, count only blockers taller than the depth threshold.
    rings.append(rings[0]*(height > .24))
    total = np.zeros(n)
    for i in range(128):
        t = phi + 2.399963*i
        r = (.038 + .36*height)*np.sqrt((i+.5)/128)
        total += blocked(r*np.cos(t), r*np.sin(t))
    return rings, .79*total/128, .78*(rings[0]+rings[1])/2


def debris(rng, n):
    # Centred rectangular occluder above the floor. The fragment shader
    # applies the soft falloff away from this central sample.
    x, z = np.exp(rng.uniform(-5.8, -.55, (2, n)))
    h = np.exp(rng.uniform(-6, 1, n))
    target = .66*2/np.pi*np.arctan2(x*z, h*np.sqrt(x*x+z*z+h*h))
    small, large = np.minimum(x, z), np.maximum(x, z)
    return [small/(small+h), large/(large+h)], target, .65/(1+6*h)


def dent(rng, n):
    # Unit mass hitting a spring backed by a yielding plate. Plastic slip
    # remains when the elastic deflection unloads. A prior dent weakens it.
    cosine, compliance, fatigue = rng.random((3, n))
    speed = .8 + 4.2*cosine
    stiffness = 48000 - 18000*compliance
    limit = (.009 - .003*compliance)*(1 - .44*fatigue)
    plastic, x = np.zeros(n), np.zeros(n)
    for _ in range(80):
        x += speed*.0002
        plastic = np.maximum(plastic, x-limit)
        speed -= .0002*(stiffness*(x-plastic) + 45*speed)
    return [cosine, compliance, fatigue], np.minimum(plastic/.025, 1), np.zeros(n)


def reflection(rng, n):
    # Directional albedo of the floor coating. Sample GGX half vectors
    # and integrate valid reflections with separable Smith masking.
    v = rng.uniform(.001, 1, n)
    seal = rng.random(n)
    alpha = (.49-.34*seal)**2
    def mask(z):
        return 2*z/(z+np.sqrt(alpha**2+(1-alpha**2)*z*z))
    total = np.zeros(n)
    for i in range(128):
        u = (i+.5)/128
        h = np.sqrt((1-u)/(1+(alpha**2-1)*u))
        vh = v*h + np.sqrt((1-v*v)*(1-h*h))*np.cos(2.399963*i)
        l = np.maximum(2*vh*h-v, 0)
        total += mask(l)*np.maximum(vh, 0)*(.04+.96*(1-vh)**5)/h
    cover = .18+.70*seal
    return [seal, 1-v, (1-v)**5], cover*total*mask(v)/(128*v), cover*(.04+.96*(1-v)**5)


def ejection(rng, n):
    # Sample inclined facets within a chip. Resolve the incoming speed
    # along each normal, lose energy to yielding and sliding friction,
    # and fit the RMS exit speed relative to the original particle fan.
    cosine, hardness, size = rng.random((3, n))
    tangential = np.sqrt(1-cosine**2)
    energy = np.zeros(n)
    for i in range(64):
        slope = (.10+.42*(1-hardness))*np.sqrt((i+.5)/64)
        normal = np.clip((cosine+tangential*slope*np.cos(2.399963*i))/np.sqrt(1+slope*slope), 0, 1)
        rebound = normal*(.38+.54*hardness)
        slide = np.maximum(0, np.sqrt(1-normal**2)-(.58-.34*hardness)*normal)
        energy += np.maximum(0, rebound**2+slide**2-.16*size**2)
    return [cosine, hardness, size], .36+np.sqrt(energy/64), np.ones(n)


def fit(dataset, seed):
    rng = np.random.default_rng(seed)
    mx.random.seed(seed)
    features, truth, previous = dataset(rng, 65536)
    x, y = mx.array(np.stack(features, 1).astype('f')), mx.array(truth.astype('f'))
    net = nn.Sequential(nn.Linear(len(features), 4), nn.ReLU(), nn.Linear(4, 1))
    if dataset in (dent, reflection):
        # Start each hinge inside the sampled domain. With only four
        # units, an all-negative layer can collapse to a constant.
        first, _, last = net.layers
        first.weight = mx.array([[.5, .1, .1], [.5, .15, .1],
                                 [.15, .4, .5], [.4, .05, .45]])
        first.bias = mx.array([.01, -.4, -.4, -.62])
        last.weight = mx.array([[.3, -.2, .1, .4]])
    opt = optim.Adam(learning_rate=.008)

    def loss(model, i):
        return mx.mean(mx.square(model(x[i])[:, 0] - y[i]))

    grad = nn.value_and_grad(net, loss)
    for _ in range(3500):
        _, grads = grad(net, mx.array(rng.integers(57344, size=512, dtype=np.int32)))
        opt.update(net, grads)
        mx.eval(net.parameters(), opt.state)
    predicted = np.asarray(net(x[57344:]))[:, 0]
    target = truth[57344:]
    baseline = np.mean(np.abs(previous[57344:] - target))
    if not np.mean(np.abs(predicted - target)) < baseline:
        raise ValueError(f'{dataset.__name__} did not improve on the reference baseline')
    for label, result in [('previous', previous[57344:]), ('MLP', predicted)]:
        error = np.abs(result - truth[57344:])
        print(dataset.__name__, label, 'MAE', error.mean(), 'p95', np.quantile(error, .95))
    first, _, last = net.layers
    return np.asarray(first.weight).T, np.asarray(first.bias), np.asarray(last.weight)[0], last.bias.item()


def source(name, params, metal):
    weights, bias, out, offset = params
    vec = 'float4' if metal else 'vec4'

    def number(v):
        return f'{v:.7f}' + ('f' if metal else '')

    def row(values):
        return vec + '(' + ','.join(map(number, values)) + ')'

    inputs = 'xyz'[:len(weights)]
    args = ','.join('float '+k for k in inputs)
    lines = ['// Generated by train_transport.py', ('inline ' if metal else '') + f'float {name}({args}) {{',
             f'    {vec} h={row(bias)};']
    lines += [f'    h+={row(w)}*{k};' for w, k in zip(weights, inputs)]
    lines += [f'    return dot(max(h,{vec}(0.0)),{row(out)}) + {number(offset)};', '}']
    return '\n'.join(lines)


def dent_source(params):
    weights, bias, out, offset = params
    def row(a):
        return '(float4){ ' + ', '.join(f'{x:.7f}F' for x in a) + ' }'
    return f"""/* Generated by train_transport.py. Fraction of 25 mm retained after unloading. */
#ifndef NEU_RENDER_COLLAPSE_DENT_H
#define NEU_RENDER_COLLAPSE_DENT_H

#include "neu/base/simd.h"

static inline float neu_dent(float incidence, float compliance, float fatigue)
{{
	float4 h = {row(bias)};
	h += {row(weights[0])} * incidence;
	h += {row(weights[1])} * compliance;
	h += {row(weights[2])} * fatigue;
	return float4_sum_in_order(float4_max(h, (float4){{}}) * {row(out)}) {'-' if offset < 0 else '+'} {abs(offset):.7f}F;
}}

#endif /* NEU_RENDER_COLLAPSE_DENT_H */
"""


def train(write, only):
    shaders = Path(__file__).resolve().parents[2] / 'shaders'
    for dataset, seed, name, files in [
        (cargo, 73, 'caseLoss', ('frontline_field.metal', 'relight.frag')),
        (fallen, 74, 'fallenLoss', ('caster.metal', 'caster.frag')),
        (debris, 75, 'pieceLoss', ('debris.metal', 'debris.vert')),
        (dent, 76, 'dent', ()),
        (reflection, 77, 'reflectionWeight', ('practice.metal', 'lamps.glsl')),
        (ejection, 78, 'impactSpeed', ('fire.metal', 'particles.glsl')),
    ]:
        if only and dataset.__name__ not in only:
            continue
        params = fit(dataset, seed)
        if write and dataset is dent:
            path = shaders.parent / 'src/neu/render/collapse/dent.h'
            path.write_text(dent_source(params))
        if write:
            for folder, filename in zip(('metal', 'webgl'), files):
                path = shaders / folder / filename
                text = path.read_text()
                i = text.index('// Generated by train_transport.py')
                j = text.index('\n}', i) + 2
                path.write_text(text[:i] + source(name, params, folder == 'metal') + text[j:])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write', action='store_true')
    parser.add_argument('--only', nargs='+', choices=('cargo', 'fallen', 'debris', 'dent', 'reflection', 'ejection'))
    args = parser.parse_args()
    train(args.write, args.only)
