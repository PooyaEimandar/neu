"""Textures and samplers."""

from .syntax import CASTS, SKIP, bare
from .types import F32, U32, VOID, Stop
from .values import Handle, Value

VEC2 = ("v", 2, "f32")
OPTIONS = ("level", "bias", "gradient2d")


def given(args):
    """The arguments that the text gives, without what C++ fills in."""
    return [a for a in args if a["kind"] != "CXXDefaultArgExpr"]


class Textures:

    def value_CXXMemberCallExpr(self, node):
        method, args = node["inner"][0], node["inner"][1:]
        name = method.get("name", "")
        if name.startswith("operator "):          # packed to vector
            return self.value(method["inner"][0])
        h = self.handle(method["inner"][0])
        if name.startswith("get_"):
            return self.dimensions(h, name, given(args))
        if name == "write":
            return self.texture_write(h, args)
        if name == "read":
            return self.texture_read(h, args)
        if name in ("sample", "sample_compare"):
            return self.sample(h, name, args)
        raise Stop(f"the texture function {name}")

    def texture_read(self, h, args):
        _, shape, s, _ = h.type
        at, *rest = self.values(given(args))
        rest = [bare(e.code) for e in rest]
        if len(rest) < (2 if shape == "2d_array" else 1):
            rest.append("0")                      # the level
        code = f"textureLoad({h.name}, {bare(at.code)}, {', '.join(rest)})"
        return Value(code, F32, heavy=True) if shape == "depth_2d" else self.sampled(code, s)

    def sampled(self, code, s):
        """What a texture gives, as a vector of @s. WGSL has no textures of halves."""
        e = Value(code, ("v", 4, "f32" if s == "f16" else s), heavy=True)
        return self.convert(e, ("v", 4, s))

    def dimensions(self, h, name, args):
        level = ", " + self.value(args[0]).code if args and h.type[3] != "write" else ""
        if name == "get_num_mip_levels":
            return Value(f"textureNumLevels({h.name})", U32)
        if name == "get_array_size":
            return Value(f"textureNumLayers({h.name})", U32)
        axis = {"get_width": "x", "get_height": "y", "get_depth": "z"}[name]
        return Value(f"textureDimensions({h.name}{level}).{axis}", U32)

    def texture_write(self, h, args):
        value, *at = self.values(given(args))
        where = ", ".join(bare(e.code) for e in at)
        if self.clash([value.code], [where]):
            value = self.let(value)    # textureStore() has it last
        value = self.convert(value, ("v", 4, "f32"))
        self.out.append(f"textureStore({h.name}, {where}, {bare(value.code)});")
        return Value("", VOID)

    def option(self, node):
        """level(x) and gradient2d(x, y), beneath the conversions around them."""
        while True:
            inner = node.get("inner", ())
            if node["kind"] in SKIP or node["kind"] in CASTS:
                node = inner[0]
            elif node["kind"] == "CXXConstructExpr" and len(inner) == 1 and \
                    self.tree.type_of(node)[1] in OPTIONS and \
                    inner[0]["kind"] in CASTS | SKIP | {"CXXConstructExpr"} and \
                    self.tree.type_of(inner[0]) == self.tree.type_of(node):
                node = inner[0]
            else:
                return node, self.tree.type_of(node)[1]

    def sample(self, h, name, args):
        shape = h.type[1]
        state = dict(self.handle(args[0]).state)
        nodes = {"at": args[1]}
        rest, level, grads = args[2:], None, None
        if shape == "2d_array":
            nodes["layer"], *rest = rest
        if name == "sample_compare":
            nodes["compare"], *rest = rest
        for a in rest:
            x, kind = self.option(a)
            if kind == "level":
                nodes["level"] = x["inner"][0]
            elif kind != "gradient2d":
                raise Stop(f"the sampling option {kind}")
            elif x["kind"] == "DeclRefExpr":
                grads = self.handle(x).state
            else:
                nodes["x"], nodes["y"] = x["inner"]
        values = dict(zip(nodes, self.values(nodes.values())))
        at, layer, compare = (values.get(x) for x in ("at", "layer", "compare"))
        if "level" in values:
            level = self.convert(values["level"], F32)
        if "x" in values:
            grads = values["x"], values["y"]
        if state.pop("coord", None) == "pixel":
            at = self.binary("/", at, Value(f"vec2<f32>(textureDimensions({h.name}))", VEC2))
        zeros = state.get("address") == "clamp_to_zero"
        if zeros:
            if compare or state.get("filter") != "linear" or "anisotropy" in state or \
                    state.get("mip", "linear") != "linear":
                raise Stop("clamp_to_zero for anything but plain linear filtering")
            state["address"] = "clamp_to_edge"
            at = self.let(at)
        s = self.sampler(tuple(sorted(state.items())))
        if "linear" in (state.get("filter"), state.get("mip")) or "anisotropy" in state:
            self.module.filtered.add(h.name)
        parts = [h.name, s.name, bare(at.code)] + ([bare(layer.code)] if layer else [])
        if compare:
            return Value(f"textureSampleCompareLevel({', '.join(parts)}, {bare(compare.code)})",
                         F32, heavy=True)
        if shape == "depth_2d":
            raise Stop("a depth texture that is sampled")
        if grads:
            call, more = "textureSampleGrad", [bare(g.code) for g in grads]
        elif level or self.module.kind != "fragment":
            call, more = "textureSampleLevel", [bare(level.code) if level else "0.0f"]
        else:
            call, more = "textureSample", []
        code = f"{call}({', '.join(parts + more)})"
        if zeros:
            code = self.zeros_around(h, code, parts, at, level, grads, "mip" in state)
        return self.sampled(code, h.type[2])

    def zeros_around(self, h, code, parts, at, level, grads, mips):
        """clamp_to_zero, which WebGPU lacks. A sample fades over the half texel at the edge,
        as filtering with zeros outside does, and each of its two mip levels has texels of its
        own size: `code` has both levels, so the nearer one is taken once more to tell them
        apart."""
        size = f"vec2<f32>(textureDimensions({h.name}))"
        if not mips:
            return f"({code} * {self.module.helper('fade', F32)}({at.code}, {size}))"
        size = self.let(Value(size, VEC2)).code
        if not level and (grads or self.module.kind == "fragment"):
            grads = grads or [Value(f"{f}({at.code})", VEC2) for f in ("dpdx", "dpdy")]
            x, y = (self.let(Value(f"{g.code} * {size}", VEC2)).code for g in grads)
            level = Value(f"clamp(0.5f * log2(max(dot({x}, {x}), dot({y}, {y}))), 0.0f, "
                          f"f32(textureNumLevels({h.name}) - 1u))", F32)
        level = self.let(level or self.literal(0, F32)).code
        first = f"textureSampleLevel({', '.join(parts)}, floor({level}))"
        fades = self.let(Value(f"{self.module.helper('fades', F32)}({at.code}, {size}, {level})",
                               VEC2)).code
        return f"({code} * {fades}.x + {first} * {fades}.y)"

    def sampler(self, state):
        """The binding of a sampler, one for each state. They follow the textures."""
        samplers = self.module.samplers
        if state not in samplers:
            h = Handle("smp", self.module.unique(f"s_{len(samplers)}"), ("smp",), state)
            h.index = self.module.SECOND + len(samplers)
            samplers[state] = h
        return samplers[state]

    def sampler_state(self, node):
        """What a constexpr sampler says."""
        state, todo = {}, [node]
        while todo:
            x = todo.pop()
            if x["kind"] == "DeclRefExpr" and x["referencedDecl"]["kind"] == "EnumConstantDecl":
                d = self.tree.declarations[x["referencedDecl"]["id"]]
                names = {"compare_func": "compare", "mip_filter": "mip"}
                state[names.get(d["_enum"], d["_enum"])] = d["name"]
            elif x["kind"] == "IntegerLiteral":
                state["anisotropy"] = int(x["value"])
            todo.extend(x.get("inner", ()))
        return tuple(sorted(state.items()))
