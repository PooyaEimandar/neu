"""The parts of tools/wgsl.py, which writes WGSL from the Metal shaders.

    types       the types of both languages, and Stop, which ends a translation
    syntax      small helpers for clang's tree and for the text of WGSL
    source      the Metal text as clang's syntax tree, with places and sizes
    values      what is known of a value, an offset, a buffer and a place
    module      one entry point: its bindings, structs, tables and functions
    function    one body, made of expressions, places, memory, calls, textures,
                statements, loops, discards and the ranges of whole numbers
    code        the C code of the engine as clang's syntax tree
    engine      what that code binds to each entry point
    sharing     whether all entry points that share a buffer agree on it
    table       the C table that a backend compiles in

A few short names are the same everywhere: t is a type and s a scalar type, e is
a value, b a buffer, p a pointer, d a declaration, and node a part of clang's tree.
"""
