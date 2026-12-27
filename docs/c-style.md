# C style

Neu is written in C23, with the GNU extensions, in the style of the [Linux kernel](https://docs.kernel.org/process/coding-style.html). `.clang-format` holds the kernel's settings:

```sh
xcrun clang-format -i src/neu/world/arena.c
```

What it would only spoil, such as a table of macros or an attribute above a function, is laid out by hand between `/* clang-format off */` and `/* clang-format on */`.

Objective-C is for the files that talk to Metal or AppKit (`.m`), and follows the same rules.

The renderer in `src/neu/renderer` is C that every GPU backend compiles for itself. It reaches the GPU through `neu/gpu/gpu.h` alone. On Metal the calls of a frame are messages once they are inline, so CMake compiles its `.c` files as Objective-C there. That compiler also takes what C does not have, so write `NULL` and not `nil`, `NEU_POOL` and not `@autoreleasepool`, and no message.

## The kernel's rules

- Tabs of 8, lines of 80 columns, braces as K&R place them, no braces around one simple statement.
- Comments are `/* ... */`. A comment says why, or what a caller must know, and not what the next line does.
- `struct neu_pose`, `enum neu_tier`: no typedefs for structs, enums or pointers. The exceptions are vector types, the GPU handles in the `types.h` of each backend and in `neu/gpu/metal/objc.h`, the viewport beside them, and the layer of the window in `apps/player/app.h`. The vector types that headers share are in `neu/base/simd.h`. `neu/core/ground.h` has one of its own, because the cores include no header of `neu/base` but the integer types.
- C23 is used where it helps: `{}` for zero, `static_assert`, `typeof`, `auto` inside macros, `[[fallthrough]]`, a fixed type for enums stored in structs, `constexpr` for typed constants, and `#embed` for files. The code that CBMC reads avoids `constexpr`, digit separators and comparisons of a vector with a plain number, which it does not know: that is `src/neu/core`, and `arena.c`, `arena/battle.c` and their headers in `src/neu/world`.
- Names are `lower_case`. Everything a header exports starts with `neu_`, and constants and macros with `NEU_`. Static names have no prefix.
- Functions are short and do one thing. Declarations come first in their block. What a function took is freed when its scope ends, or at one exit through `goto out`.
- `u8` to `u64`, `s8` to `s64`, `bool`, `size_t`, `float` and `double`.
- `ARRAY_SIZE`, `min`, `max`, `clamp` and the other small macros are in `neu/base/kernel.h`.

## This project's rules

- A function that can fail returns 0 or a negative errno and explains itself in a `struct neu_err` (`neu/base/err.h`). `BUG_ON()` is for mistakes in the program only.
- A struct with something to free has `neu_x_init()` or `neu_x_load()`, and `neu_x_destroy()`, which also takes a struct of zeros. `{}` is a valid empty value wherever it can be.
- Ownership is written down with the kernel's macros, `__free()`, `no_free_ptr()`, `return_ptr()` and `guard()`, and with Clang's `ownership_returns`, `ownership_takes` and `ownership_holds`. They cost nothing at run time. [cleanup.h](../src/neu/base/cleanup.h) explains them, and `python3 tools/analyze.py` checks every file that the build compiles for leaks, double frees and uses after free, and lists the files it does not.
- Nothing allocates per tick or per frame. A list with a bound is an array and a count. `neu/base/mem.h` is for loading.
- A callback is a function pointer and a `void *ctx`.
- Structs are compared by a function that compares their fields, never by `memcmp()`, which would read padding.
- The simulation must give the same bits everywhere. Use `neu/core/trig.h` for angles there, never let a `float` become a `double` by accident (`sinf()`, `1.0F`), and never reorder a sum of floats. The build has `-ffp-contract=off`.
- System headers come first, then `neu/...` headers.
- No ARC. See `neu/gpu/metal/objc.h` for who releases what.
- The rules a fair match depends on are small functions in `src/neu/core`, and proven. See [proofs.md](proofs.md).
