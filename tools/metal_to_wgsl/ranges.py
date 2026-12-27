"""The most that a whole number can be, where the text says so.

A uniform needs its size in the shader. The C code gives that of most, but not of a network's
weights, which come from a file. What a kernel reads of them follows from its loops then: an
index is made of their variables, and those run to a number that is known.
"""

from .types import U32

LARGEST = (1 << 31) - 1


class Ranges:
    """Function.most has, by the WGSL text of a whole number that is never negative, the most
    that it can be. What is not in it can be anything."""

    def limit(self, e, most):
        """Note the most that the value @e can be. None if nobody knows, which also takes
        back what an earlier variable of the same name could be."""
        if most is None or most > LARGEST:
            self.most.pop(e.code, None)
        else:
            self.most[e.code] = most
        return e

    def most_of(self, e):
        if e.const is not None:
            return int(e.const) if e.const >= 0 else None
        return self.most.get(e.code)

    def limit_result(self, e, op, a, b):
        """The same for the result @e of an operation."""
        x, y = self.most_of(a), self.most_of(b)
        most = None
        if op == "%" and b.const and (x is not None or a.type == U32):
            most = y - 1 if x is None else min(x, y - 1)
        elif None not in (x, y):
            if op == "+":
                most = x + y
            elif op == "*":
                most = x * y
            elif op == "/" and b.const:
                most = x // y
        return self.limit(e, most)

    def limit_counter(self, ident, last, body):
        """The variable of a loop goes up to @last, if the loop's body leaves it alone."""
        place, writer = self.vars.get(ident), self.another()
        writer.find_changes(body)
        if getattr(place, "kind", "") == "code":
            self.limit(place, None if ident in writer.changed else last)

    def end_of(self, offset, size):
        """Where @size bytes at an offset end at the latest, or None."""
        most = [self.most.get(code) for code, _ in offset.terms]
        if None in most:
            return None
        return offset.fixed + size + sum(n * unit for n, (_, unit) in zip(most, offset.terms))
