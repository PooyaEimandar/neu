"""The types of both languages, and Stop, which ends a translation.

A type is a tuple, and its first word says what it is:

    ("s", S)  ("v", n, S)  ("m", columns, rows, S)      a scalar, a vector, a matrix
    ("pk", S)                                           packed_half3 and its like
    ("a", T, n)  ("st", name)                           an array, a struct
    ("p", T)  ("r", T, const)                           a pointer, a reference
    ("tex", shape, S, access)  ("smp",)                 a texture, a sampler
    ("void",)  ("fn",)

S is one of f32 f16 i32 u32 bool u8 u16 i8 i16.
"""


class Stop(Exception):
    """Something that has no translation here. It is reported with its place."""

    def __init__(self, why, node=None):
        super().__init__(why)
        self.why, self.node, self.trail = why, node, []


SCALAR = {
    "float": "f32", "half": "f16", "_Float16": "f16", "int": "i32", "uint": "u32",
    "unsigned int": "u32", "bool": "bool", "uchar": "u8", "unsigned char": "u8", "ushort": "u16",
    "unsigned short": "u16", "char": "i8", "signed char": "i8", "short": "i16",
    # Clang types literals and sizes with these. Metal has none of them.
    "unsigned long": "u32", "size_t": "u32", "unsigned long long": "u32", "long double": "f32",
    "double": "f32",
}
BYTES = {"f32": 4, "f16": 2, "i32": 4, "u32": 4, "bool": 1, "u8": 1, "u16": 2, "i8": 1, "i16": 2}
# WGSL has no 8 and 16 bit integers. Each lives in a register of 32 bits, cut to
# size by a mask, or by a shift up and down that repeats the sign.
SMALL = {"u8": ("u32", 0xFF), "u16": ("u32", 0xFFFF), "i8": ("i32", 24), "i16": ("i32", 16)}
VOID = ("void",)
F32, F16, I32, U32, BOOL = (("s", x) for x in ("f32", "f16", "i32", "u32", "bool"))
TEXTURES = {"texture2d": "2d", "texture2d_array": "2d_array", "texture3d": "3d",
            "texturecube": "cube", "depth2d": "depth_2d"}


def span(s):
    """The smallest and the largest number of an integer type."""
    bits, signed = 8 * BYTES[s], s[0] == "i"
    return -(1 << bits - 1) if signed else 0, (1 << bits - signed) - 1


def register(s):
    """The WGSL type that holds a value of this scalar type."""
    return SMALL[s][0] if s in SMALL else s


def scalar_of(t):
    return t[1] if t[0] in ("s", "pk") else t[2] if t[0] == "v" else t[3]


def width(t):
    return {"s": 1, "pk": 3}.get(t[0]) or t[1]


def shaped(t, s):
    """The type of @t's shape with scalar @s."""
    return ("s", s) if t[0] == "s" else ("v", width(t), s)


def vector_of(s, n):
    """@n values of scalar type @s."""
    return ("s", s) if n == 1 else ("v", n, s)


def unpacked(t):
    """The type of a value that is loaded from @t: packed vectors exist in memory only."""
    return ("v", 3, t[1]) if t[0] == "pk" else t
