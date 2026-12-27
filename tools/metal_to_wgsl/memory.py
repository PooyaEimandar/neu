"""Loads and stores. A load gives the same bits as Metal's, whatever the buffer is
declared as (Module.choose), and a store takes a word for a value of 8 or 16 bits."""

from .syntax import bare
from .types import (BYTES, F16, SMALL, U32, Stop, register, scalar_of, shaped, unpacked, width)
from .values import Handle, Offset, Place, Value


class Memory:

    # -- loads

    def load(self, place):
        if isinstance(place, Handle):
            raise Stop("a texture as a value")
        if place.kind == "code":
            return Value(place.code, unpacked(place.type))
        if place.kind == "buf":
            return self.fetch(place.root, place.offset, place.type, place.within)
        base, elements = place.base, place.elements
        one_by_one = base.kind == "buf" and (
            len(elements) == 1 or base.root.form and base.root.form[0] == "word")
        if not one_by_one:
            return self.pick(self.load(base), elements)
        parts = [self.load(self.element_place(base, c)) for c in elements]
        return parts[0] if len(parts) == 1 else self.vector(place.type, parts)

    def element_place(self, base, c):
        """Element @c of a vector in a buffer."""
        s = scalar_of(base.type)
        size = self.tree.layout(("s", s), base.root.beside)[0]
        return Place("buf", ("s", s), root=base.root, offset=base.offset.add(c * size),
                     within=base.within and base.within.step("." + "xyzw"[c]))

    def fetch(self, b, offset, t, within):
        """The value of type @t at an offset in a buffer."""
        heavy = b.space != "uniform"
        if self.module.recording:
            b.uses.append((offset, t, within, False))
            end = self.end_of(offset, self.tree.layout(t)[0])
            b.end = None if None in (b.end, end) else max(b.end, end)
            self.module.spell(unpacked(t))
            return Value("X", unpacked(t), heavy=heavy)
        form = b.form[0]
        if form == "struct":
            start = within.start.text(self.tree.layout(b.form[1])[0])
            return Value(f"{b.name}[{bare(start)}]{within.path}", unpacked(t), heavy=heavy)
        if t[0] == "pk" and form == "half3":
            return self.fetch_half3(b, offset)
        if t[0] in ("s", "v") or t[0] == "pk" and form == "rgb24":
            return self.fetch_flat(b, offset, t, heavy)
        offset = self.steady_offset(b, offset, t)
        if t[0] == "st":
            parts = [self.fetch(b, offset.add(start), f, None)
                     for _, f, start in self.tree.fields(t, b.beside)]
        else:
            n, inner = {"a": lambda: (t[2], t[1]), "m": lambda: (t[1], ("v", t[2], t[3])),
                        "pk": lambda: (3, ("s", t[1]))}[t[0]]()
            size = self.tree.layout(inner, b.beside)[0]
            parts = [self.fetch(b, offset.add(k * size), inner, None) for k in range(n)]
        return Value(f"{self.module.spell(t)}({', '.join(bare(p.code) for p in parts)})",
                     unpacked(t), heavy=heavy)

    def steady_offset(self, b, offset, t):
        """The offset of something that takes several loads, worked out once."""
        if len(offset.terms) <= 1 and all(code in self.frozen for code, _ in offset.terms):
            return offset
        size = self.tree.layout(t, b.beside)[0]
        if offset.terms and offset.fits(size) and size % 4 == 0:
            return Offset(0, [(self.let(Value(offset.text(size), U32)).code, size)])
        return self.freeze(offset)

    def fetch_half3(self, b, offset):
        """A packed_half3 that nobody writes here: two loads of a word, not three of a half."""
        self.module.f16 = True
        t = ("v", 3, "f16")

        def pair(at):
            return f"bitcast<vec2<f16>>({b.name}[{bare(at)}])"

        if offset.fits(12):
            offset = self.freeze(offset)
            low, high = pair(offset.text(4)), pair(offset.add(4).text(4))
            return Value(f"vec3<f16>({low}, {high}.x)", t, heavy=True)
        if offset.add(6).fits(12):
            offset = self.freeze(offset.add(-2))
            low, high = pair(offset.text(4)), pair(offset.add(4).text(4))
            return Value(f"vec3<f16>({low}.y, {high})", t, heavy=True)
        i = self.let(Value(offset.text(6), U32)).code
        k = self.let(Value(f"({i} * 3u) >> 1u", U32)).code
        low = self.let(Value(pair(k), ("v", 2, "f16"), heavy=True)).code
        high = self.let(Value(pair(f"{k} + 1u"), ("v", 2, "f16"), heavy=True)).code
        return Value(f"select(vec3<f16>({low}, {high}.x), vec3<f16>({low}.y, {high}), "
                     f"({i} & 1u) != 0u)", t, heavy=True)

    def fetch_flat(self, b, offset, t, heavy):
        """A scalar or a vector."""
        form = b.form
        if form[0] == "rgb24":
            if t == ("s", "u8"):
                return self.fetch_channel(b, offset, heavy)
            if t != ("pk", "u8"):
                raise Stop(f"{t} read from a buffer of RGB24 pixels")
            word = self.let(Value(f"{b.name}[{bare(offset.text(3))}]", U32)).code
            return Value(f"(vec3<u32>({word}, {word} >> 8u, {word} >> 16u) & vec3<u32>(255u))",
                         ("v", 3, "u8"), heavy=heavy)
        if form[0] == "wide" and scalar_of(t) != form[1]:
            raise Stop(f"{scalar_of(t)} read from a buffer of {form[1]}")
        if form[0] in ("same", "wide"):
            of = shaped(t, "u32") if form[0] == "wide" else t
            e = self.from_elements(b, offset, BYTES[form[1]], form[2], of, heavy)
            return self.signed(e, t) if form[0] == "wide" else e
        return self.from_words(b, offset, t, heavy)

    def fetch_channel(self, b, offset, heavy):
        """One byte of RGB24 pixels, which another kernel wrote as a word each."""
        whole, rest = offset.split(3)
        if whole.fits(3):
            word, shift = f"{b.name}[{bare(whole.text(3))}]", f"{8 * rest}u"
        else:
            at = self.let(Value(offset.text(1), U32)).code
            word, shift = f"{b.name}[{at} / 3u]", f"(({at} % 3u) * 8u)"
        return Value(f"(({word} >> {shift}) & 255u)", ("s", "u8"), heavy=heavy, cost=2)

    def from_elements(self, b, offset, unit, have, t, heavy):
        """Values of @unit bytes, where an element of the buffer holds @have of them."""
        n, one = width(t), ("s", scalar_of(t))
        size = unit * have
        if have == (4 if n == 3 and have == 4 else n) and offset.fits(size):
            return Value(f"{b.name}[{bare(offset.text(size))}]" + (".xyz" if n == 3 else ""), t,
                         heavy=heavy)
        if have > 1:
            whole, rest = offset.split(size)
            first = rest // unit
            if whole.fits(size) and first + n <= have:
                return Value(f"{b.name}[{bare(whole.text(size))}]." + "xyzw"[first:first + n], t,
                             heavy=heavy)
        if n > 1 or have > 1:
            offset = self.freeze(offset)
        parts = []
        for k in range(n):
            at = offset.add(k * unit).text(unit)
            if have > 1:
                at = self.let(Value(at, U32)).code
                code = f"{b.name}[{at} >> {have // 2}u][{at} & {have - 1}u]"
            else:
                code = f"{b.name}[{bare(at)}]"
            parts.append(Value(code, one, heavy=heavy))
        return parts[0] if n == 1 else self.vector(t, parts)

    def word(self, b, offset):
        """The word at an offset that is a multiple of 4 bytes."""
        if b.form[0] != "uniform":
            return f"{b.name}[{bare(offset.text(4))}]"
        whole, rest = offset.split(16)
        if whole.fits(16):
            return f"{b.name}[{bare(whole.text(16))}].{'xyzw'[rest // 4]}"
        at = self.let(Value(offset.text(4), U32)).code
        return f"{b.name}[{at} >> 2u][{at} & 3u]"

    def from_words(self, b, offset, t, heavy):
        s, n = scalar_of(t), width(t)
        if s in SMALL and b.beside:
            offset = self.freeze(offset) if n > 1 else offset
            parts = [Value(self.word(b, offset.add(4 * k)), U32, heavy=heavy) for k in range(n)]
            return self.signed(parts[0] if n == 1 else self.vector(shaped(t, "u32"), parts), t)
        if s == "f16":
            return self.halves(b, offset, t, heavy)
        if BYTES[s] == 4:
            return self.whole_words(b, offset, t, heavy)
        return self.small_values(b, offset, t, heavy)

    def whole_words(self, b, offset, t, heavy):
        """Values of 32 bits."""
        s, n, bits = scalar_of(t), width(t), None
        if b.form[0] == "uniform" and n > 1:
            whole, rest = offset.split(16)
            first = rest // 4
            if whole.fits(16) and first + n <= 4:
                part = "" if n == 4 else "." + "xyzw"[first:first + n]
                bits = f"{b.name}[{bare(whole.text(16))}]{part}"
        if not bits:
            offset = self.freeze(offset) if n > 1 else offset
            words = [self.word(b, offset.add(4 * k)) for k in range(n)]
            bits = words[0] if n == 1 else f"vec{n}<u32>({', '.join(words)})"
        code = bits if s == "u32" else f"bitcast<{self.module.spell(t)}>({bare(bits)})"
        return Value(code, t, heavy=heavy, bits=bits)

    def halves(self, b, offset, t, heavy):
        self.module.f16 = True
        n = width(t)
        if n >= 3 and offset.fits(8):
            code = f"bitcast<vec4<f16>>({self.word_pair(b, offset)})"
            return Value(code + (".xyz" if n == 3 else ""), t, heavy=heavy)
        if n == 2 and offset.fits(4):
            word = self.word(b, offset)
            return Value(f"bitcast<vec2<f16>>({word})", t, heavy=heavy, bits=word)
        offset = self.freeze(offset)
        parts = []
        for k in range(n):
            word, shift = self.word_with(b, offset.add(2 * k))
            which = f".{'xy'[shift // 16]}" if isinstance(shift, int) else f"[{shift} >> 4u]"
            parts.append(Value(f"bitcast<vec2<f16>>({word}){which}", F16, heavy=heavy))
        return parts[0] if n == 1 else self.vector(t, parts)

    def word_pair(self, b, offset):
        """The two words at an offset that is a multiple of 8 bytes."""
        if b.form[0] != "uniform":
            offset = self.freeze(offset)
            return f"vec2<u32>({self.word(b, offset)}, {self.word(b, offset.add(4))})"
        whole, rest = offset.split(16)
        if whole.fits(16):
            return f"{b.name}[{bare(whole.text(16))}].{'xy' if rest < 8 else 'zw'}"
        at = self.let(Value(offset.text(8), U32)).code
        row = self.let(Value(f"{b.name}[{at} >> 1u]", ("v", 4, "u32"))).code
        return f"select({row}.xy, {row}.zw, ({at} & 1u) != 0u)"

    def small_values(self, b, offset, t, heavy):
        """Values of 8 and 16 bits, packed as Metal has them."""
        n, size = width(t), BYTES[scalar_of(t)]
        mask = (1 << 8 * size) - 1
        if n * size == 4 and offset.fits(4):
            word = self.word(b, offset)
            by = ", ".join(f"{8 * size * k}u" for k in range(n))
            code = f"((vec{n}<u32>({word}) >> vec{n}<u32>({by})) & vec{n}<u32>({mask}u))"
            e = self.signed(Value(code, shaped(t, "u32"), heavy=heavy), t)
            e.bits = word
            return e
        offset = self.freeze(offset) if n > 1 else offset
        parts = []
        for k in range(n):
            word, shift = self.word_with(b, offset.add(size * k))
            by = f"{shift}u" if isinstance(shift, int) else shift
            down = word if shift == 0 else f"({word} >> {by})"
            parts.append(Value(f"({down} & {mask}u)", U32, heavy=heavy, cost=2))
        return self.signed(parts[0] if n == 1 else self.vector(shaped(t, "u32"), parts), t)

    def signed(self, e, t):
        """@e, whose words hold values of the type @t, as that type."""
        if register(scalar_of(t)) == "u32":
            return Value(e.code, t, heavy=e.heavy, cost=e.cost)
        return self.convert(Value(e.code, e.type, heavy=e.heavy, cost=e.cost), t)

    def word_with(self, b, offset):
        """The word that holds a small value, and how many bits up it sits."""
        if offset.fits(4):
            return self.word(b, offset), 0
        whole, rest = offset.split(4)
        if whole.fits(4):
            return self.word(b, whole), 8 * rest
        at = self.let(Value(offset.text(1), U32)).code
        shift = f"(({at} & 3u) * 8u)"
        if b.form[0] == "uniform":
            return f"{b.name}[{at} >> 4u][({at} >> 2u) & 3u]", shift
        return f"{b.name}[{at} >> 2u]", shift

    # -- stores

    def store(self, place, e):
        if isinstance(place, Handle) or place.read_only and place.kind != "swizzle":
            raise Stop("a write to what is read only")
        if place.kind == "code":
            self.out.append(f"{place.code} = {bare(e.code)};")
        elif place.kind == "swizzle":
            self.store_elements(place, e)
        elif self.module.recording:
            place.root.uses.append((place.offset, place.type, place.within, True))
            self.module.spell(e.type)
        else:
            self.store_in_buffer(place, e)

    def store_in_buffer(self, place, e):
        b, offset, t = place.root, place.offset, place.type
        form = b.form
        if form[0] == "struct":
            start = place.within.start.text(self.tree.layout(form[1])[0])
            self.out.append(f"{b.name}[{bare(start)}]{place.within.path} = {bare(e.code)};")
        elif form[0] == "rgb24":
            v = self.let(e).code
            self.out.append(f"{b.name}[{bare(offset.text(3))}] = {v}.x | ({v}.y << 8u) | "
                            f"({v}.z << 16u) | 0xff000000u;")
        elif t[0] in ("st", "a", "m"):
            self.store_parts(b, offset, t, e)
        elif form[0] in ("word", "words"):
            self.store_words(b, offset, t, e)
        else:
            self.store_values(b, offset, t, e)

    def store_parts(self, b, offset, t, e):
        """A struct, an array or a matrix, part by part."""
        v, offset = self.let(e), self.freeze(offset)
        if t[0] == "st":
            parts = [(f".{self.module.field(name)}", f, start)
                     for name, f, start in self.tree.fields(t, b.beside)]
        else:
            n, inner = (t[2], t[1]) if t[0] == "a" else (t[1], ("v", t[2], t[3]))
            size = self.tree.layout(inner, b.beside)[0]
            parts = [(f"[{k}]", inner, k * size) for k in range(n)]
        for part, f, start in parts:
            self.store(Place("buf", f, root=b, offset=offset.add(start)), Value(v.code + part, f))

    def store_words(self, b, offset, t, e):
        s, n = scalar_of(t), width(t)
        if s == "f16" or s in SMALL and not b.beside:
            raise Stop(f"a write of {t} to a buffer of words")
        if n > 1:
            e, offset = self.let(e), self.freeze(offset)
        for k in range(n):
            part = bare(self.pick(e, [k]).code if n > 1 else e.code)
            if register(s) != "u32":
                part = f"bitcast<u32>({part})"
            self.out.append(f"{self.word(b, offset.add(4 * k))} = {part};")

    def store_values(self, b, offset, t, e):
        """Values into a buffer whose elements hold one, two or four of them."""
        n, unit, have = width(t), BYTES[b.form[1]], b.form[2]
        size = unit * have
        if b.form[0] == "wide" and register(scalar_of(t)) != "u32":
            words = shaped(t, "u32")
            e = Value(f"bitcast<{self.module.spell(words)}>({bare(e.code)})", words)
        if n == have and offset.fits(size):
            self.out.append(f"{b.name}[{bare(offset.text(size))}] = {bare(e.code)};")
            return
        code = bare(e.code)
        if n > 1:
            code, offset = self.let(e).code, self.freeze(offset)
        for k in range(n):
            part = offset.add(k * unit)
            value = f"{code}.{'xyzw'[k]}" if n > 1 else code
            whole, rest = part.split(size)
            if have == 1:
                to = f"{b.name}[{bare(part.text(unit))}]"
            elif whole.fits(size):
                to = f"{b.name}[{bare(whole.text(size))}].{'xyzw'[rest // unit]}"
            else:
                at = self.let(Value(part.text(unit), U32)).code
                to = f"{b.name}[{at} >> {have // 2}u][{at} & {have - 1}u]"
            self.out.append(f"{to} = {value};")

    def store_elements(self, place, e):
        """v.xz = e."""
        base, elements = place.base, place.elements
        if base.kind == "buf":
            e = self.let(e) if len(elements) > 1 else e
            for k, c in enumerate(elements):
                self.store(self.element_place(base, c),
                           self.pick(e, [k]) if len(elements) > 1 else e)
            return
        if len(elements) == 1:
            self.out.append(f"{base.code}.{'xyzw'[elements[0]]} = {bare(e.code)};")
            return
        # WGSL has no assignment to several elements: make the whole vector.
        first, last = elements[0], elements[-1]
        old = [f"{base.code}.{'xyzw'[c]}" for c in range(width(base.type))]
        if elements == list(range(first, first + len(elements))) and not e.splat:
            parts = [*old[:first], bare(e.code), *old[last + 1:]]
        else:
            v = self.let(e.splat if e.splat else e).code
            parts = old
            for k, c in enumerate(elements):
                parts[c] = v if e.splat else f"{v}.{'xyzw'[k]}"
        self.out.append(f"{base.code} = {self.module.spell(base.type)}({', '.join(parts)});")
