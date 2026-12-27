"""What the translator knows of a value, an offset, a buffer and a place."""

from .types import Stop


class Value:
    """The WGSL text of a value, its type, and what is known of it.

    const   the number it is, or None
    heavy   it reads memory, so a select() must not work it out in vain
    cost    how many operations it takes
    splat   the scalar that fills all of this vector
    bits    the text of the same bits as u32
    parts   the known numbers of this vector, each as a value
    scaled  (value, times, plus) when it is value * times + plus, for an offset
    """

    __slots__ = ("code", "type", "const", "heavy", "cost", "splat", "bits", "parts", "scaled")

    def __init__(self, code, t, const=None, heavy=False, cost=0, splat=None, bits=None,
                 parts=None):
        self.code, self.type, self.const = code, t, const
        self.heavy, self.cost, self.splat = heavy, cost, splat
        self.bits, self.parts = bits, parts
        self.scaled = None


class Offset:
    """An offset in bytes: a fixed part, and u32 texts that each count for some bytes."""

    __slots__ = ("fixed", "terms")

    def __init__(self, fixed=0, terms=()):
        self.fixed, self.terms = fixed, tuple(terms)

    def add(self, fixed=0, terms=()):
        return Offset(self.fixed + fixed, self.terms + tuple(terms))

    def fits(self, unit):
        return self.fixed % unit == 0 and all(size % unit == 0 for _, size in self.terms)

    def split(self, unit):
        """The offset without what its fixed part has over a multiple of @unit, and that."""
        rest = self.fixed % unit
        return Offset(self.fixed - rest, self.terms), rest

    def text(self, unit):
        """The offset in units."""
        if not self.fits(unit):
            raise Stop(f"an offset that is no multiple of {unit} bytes")
        out = [code if size == unit else f"({code} * {size // unit}u)" for code, size in self.terms]
        if self.fixed < 0 and out:
            return f"({' + '.join(out)} - {-self.fixed // unit}u)"
        if self.fixed or not out:
            out.append(f"{self.fixed // unit & 0xffffffff}u")
        return out[0] if len(out) == 1 else "(" + " + ".join(out) + ")"


class Buffer:
    """A buffer slot.

    space   uniform or storage
    metal   what the Metal text calls it
    uses    each load and store of the first round: offset, type, place in a struct, and
            whether it is a store
    casts   each cast of a pointer into it: the two types, and where
    form    how the buffer is declared, from Module.choose()
    size    the bytes of a uniform, if they are known
    end     where the reads of this kernel end, or None if it does not say
    wide    how its 8 and 16 bit values are widened because another kernel writes them:
            "rgb24" or "words", or None
    own     whether each run of a dispatch has its own. The name then ends in the index.
    """

    def __init__(self, name, index, space, element, writable):
        self.name, self.index, self.space = name, index, space
        self.element, self.writable, self.metal = element, writable, name
        self.uses, self.casts, self.form, self.size, self.wide = [], [], None, None, None
        self.end, self.own = 0, False

    @property
    def beside(self):
        """Whether its 8 and 16 bit values take a word beside values of other types."""
        return bool(self.form) and self.form[0] == "words"


class Within:
    """The struct that a place in a buffer is part of: its type, the offset of this one, and
    the text of the way from there."""

    def __init__(self, struct, start, path=""):
        self.struct, self.start, self.path = struct, start, path

    def step(self, text):
        return Within(self.struct, self.start, self.path + text)


class Pointer:
    """buf: into a buffer, at an offset in bytes. arr: into an array in a variable, at an
    offset in elements. one: to a variable. null: to nothing."""

    def __init__(self, kind, element, root=None, offset=None, within=None, code=None, count=None,
                 address=None):
        self.kind, self.element, self.root = kind, element, root
        self.offset, self.within = offset or Offset(), within
        self.code, self.count, self.address = code, count, address

    def at(self, offset, within=None):
        """The same pointer with another offset."""
        return Pointer(self.kind, self.element, root=self.root, offset=offset, within=within,
                       code=self.code, count=self.count, address=self.address)


class Place:
    """Where a value lives.

    code    a variable or a part of one. `address` is the text of a pointer to it when it is
            all of a variable.
    buf     in the buffer `root`, at `offset`
    swizzle the `elements` of the vector in the place `base`
    """

    def __init__(self, kind, t, code=None, address=None, root=None, offset=None, within=None,
                 base=None, elements=None, read_only=False):
        self.kind, self.type, self.code, self.address = kind, t, code, address
        self.root, self.offset, self.within = root, offset, within
        self.base, self.elements, self.read_only = base, elements, read_only


class Bundle:
    """A struct that holds pointers. WGSL has none, so its members stay apart."""

    kind, type = "bundle", ("st", "")

    def __init__(self, members):
        self.members = members


class Handle:
    """A texture or a sampler: known while translating, so never an argument."""

    def __init__(self, kind, name, t, state=None):
        self.kind, self.name, self.type, self.state = kind, name, t, state
