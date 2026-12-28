#!/usr/bin/env python3
"""What tools/wgsl.py writes, and where it stops.

    tests/webgpu/test_wgsl.py [--clang <clang>] [--built <build>/webgpu] [name ...]

constructs_test.m compares values on the GPU. This looks at the text instead: that the rules
that make it fast still work, that all kernels must agree on the buffers they share, that
everything unknown stops with its place, and, with --built, that the shaders of the build
stay within the first version of WGSL.

Standard library only.
"""

import argparse
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT / "tools")]

import wgsl  # noqa: E402
from constructs import settings_of  # noqa: E402
from metal_to_wgsl import table  # noqa: E402
from metal_to_wgsl.engine import read_engine  # noqa: E402
from metal_to_wgsl.module import Module  # noqa: E402
from metal_to_wgsl.sharing import Sharing, read_notes  # noqa: E402
from metal_to_wgsl.source import Source  # noqa: E402
from metal_to_wgsl.types import Stop  # noqa: E402

HEAD = "#include <metal_stdlib>\nusing namespace metal;\n"
CLANG, BUILT = "clang", None


class Case(unittest.TestCase):

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name).resolve()

    def tree(self, text):
        """A Metal text whose first line is line 3 of case.metal."""
        path = self.folder / "case.metal"
        path.write_text(HEAD + text)
        return Source(path, None, wgsl.SHIM, self.folder, CLANG)

    def stop_of(self, work, *args):
        """What is said when @work stops."""
        with self.assertRaises(Stop) as stopped:
            work(*args)
        return stopped.exception


class Stops(Case):
    """Everything that the tool does not know stops it, with file and line."""

    def stop(self, text, **settings):
        """The message for the kernel k of @text, as the build shows it."""
        tree = None
        try:
            tree = self.tree(text)
            Module(tree, "k", {"workgroup": [64, 1, 1], **settings}).translate()
        except Stop as stop:
            return wgsl.explain(stop, tree, "k")
        self.fail("this was translated")

    def test_error_in_the_text(self):
        self.assertIn("case.metal:4", self.stop("kernel void k(device float *out [[buffer(0)]]) {\n"
                                                "    out[0] = nothing;\n}\n"))

    def test_statement(self):
        said = self.stop("kernel void k(device float *out [[buffer(0)]]) {\n"
                         "    out[0] = 1;\n"
                         "    goto end;\n"
                         "end:\n    out[1] = 2;\n}\n")
        self.assertRegex(said, r"^case\.metal:[56]: k: the statement (Goto|Label)Stmt")

    def test_inside_a_function(self):
        said = self.stop("static float f(float x) {\n"
                         "    union { float a; uint b; } both;\n"
                         "    both.a = x;\n"
                         "    return both.a;\n}\n"
                         "kernel void k(device float *out [[buffer(0)]]) {\n"
                         "    out[0] = f(out[1]);\n}\n")
        self.assertRegex(said, r"^case\.metal:4: k: ")
        self.assertIn("in f from case.metal:9", said)

    def test_choice_between_two_buffers(self):
        said = self.stop("kernel void k(device float *out [[buffer(0)]],\n"
                         "              device const float *a [[buffer(1)]],\n"
                         "              device const float *b [[buffer(2)]],\n"
                         "              uint i [[thread_position_in_grid]]) {\n"
                         "    device const float *from = i & 1 ? a : b;\n"
                         "    out[i] = from[i];\n}\n")
        self.assertRegex(said, r"^case\.metal:7: k: a choice between pointers into two buffers")

    def test_case_that_falls_through(self):
        said = self.stop("kernel void k(device float *out [[buffer(0)]],\n"
                         "              uint i [[thread_position_in_grid]]) {\n"
                         "    switch (i) {\n"
                         "    case 0: out[0] = 1;\n"
                         "    case 1: out[1] = 2; break;\n"
                         "    }\n}\n")
        self.assertRegex(said, r"^case\.metal:7: k: a case that falls through")

    def test_format_of_a_written_texture(self):
        said = self.stop("kernel void k(texture2d<float, access::write> t [[texture(3)]]) {\n"
                         "    t.write(float4(1), uint2(0));\n}\n")
        self.assertRegex(said, r"^case\.metal:3: k: texture 3 is written and has no format")

    def test_uniform_without_a_size(self):
        said = self.stop("kernel void k(device float *out [[buffer(0)]],\n"
                         "              constant float *in [[buffer(1)]],\n"
                         "              uint i [[thread_position_in_grid]]) {\n"
                         "    out[i] = in[i];\n}\n")
        self.assertIn("buffer 1 (in) is to be a uniform, but the C code does not give its size",
                      said)

    def test_a_loop_that_moves_its_own_variable(self):
        said = self.stop("kernel void k(device float *out [[buffer(0)]],\n"
                         "              constant float *in [[buffer(1)]]) {\n"
                         "    for (int i = 0; i < 4; i++) {\n"
                         "        out[i] = in[i];\n"
                         "        i += int(out[0]);\n"
                         "    }\n}\n")
        self.assertIn("an index of it can be anything", said)

    def test_a_loop_says_nothing_of_another_variable(self):
        said = self.stop("kernel void k(device float *out [[buffer(0)]],\n"
                         "              constant float *in [[buffer(1)]],\n"
                         "              uint i [[thread_position_in_grid]]) {\n"
                         "    float sum = 0;\n"
                         "    for (uint i = 0; i < 4; i++) sum += in[i];\n"
                         "    out[i] = sum + in[i];\n}\n")
        self.assertIn("an index of it can be anything", said)

    def test_cast_of_a_widened_buffer(self):
        # The bytes take a word each, so four of them are no uint any more.
        said = self.stop("kernel void k(device uchar4 *out [[buffer(0)]],\n"
                         "              uint i [[thread_position_in_grid]]) {\n"
                         "    out[i] = uchar4(1);\n"
                         "    ((device uint *)out)[i + 64] = i;\n}\n")
        self.assertRegex(said, r"^case\.metal:6: k: a cast of buffer 0 \(out\)")
        kernel = ("kernel void k(device uint *out [[buffer(0)]],\n"
                  "              device const uchar *in [[buffer(1)]],\n"
                  "              uint i [[thread_position_in_grid]]) {\n"
                  "    out[i] = ((device const ushort *)in)[i];\n}\n")
        self.assertRegex(self.stop(kernel, wide={1: "words"}),
                         r"^case\.metal:6: k: a cast of buffer 1 \(in\)")

    def test_members_with_more_than_a_type(self):
        for struct, why in (
                ("struct S { float a = 1; float b; };", "a member with a value of its own"),
                ("struct S { float a; alignas(16) float b; };", "the Aligned attribute"),
                ("struct S { uint a : 4; uint b : 28; };", "a bit-field"),
                ("struct S { float a, b; S() { a = 1; } };", "a constructor"),
                ("union S { float a; uint b; };", "a union")):
            said = self.stop(struct + "\nkernel void k(device float *out [[buffer(0)]]) {\n"
                             "    S s;\n    s.b = 1;\n    out[0] = s.b;\n}\n")
            self.assertRegex(said, rf"^case\.metal:3: k: {why} in the struct S$")

    def test_clamp_to_zero_without_a_filter(self):
        head = ("kernel void k(device float4 *out [[buffer(0)]], depth2d<float> d [[texture(1)]],\n"
                "              texture2d<float> t [[texture(0)]]) {\n")
        for sampler, call in (
                ("", "t.sample(s, float2(0.1f))"),
                ("filter::linear, mip_filter::nearest, ", "t.sample(s, float2(0.1f))"),
                ("filter::linear, compare_func::less, ",
                 "d.sample_compare(s, float2(0.1f), 0.5f)")):
            said = self.stop(f"{head}    constexpr sampler s({sampler}address::clamp_to_zero);\n"
                             f"    out[0] = {call};\n}}\n")
            self.assertRegex(said, r"^case\.metal:6: k: clamp_to_zero for anything but")

    def test_case_for_a_range(self):
        said = self.stop("kernel void k(device uint *out [[buffer(0)]],\n"
                         "              uint i [[thread_position_in_grid]]) {\n"
                         "    switch (i) {\n"
                         "    case 0 ... 20: out[i] = 1; break;\n"
                         "    default: out[i] = 2;\n"
                         "    }\n}\n")
        self.assertRegex(said, r"^case\.metal:6: k: a case for a range of numbers")

    def test_a_reference_that_the_call_changes(self):
        said = self.stop("static float pick(const thread float &a, thread float &b) {\n"
                         "    b = 1;\n"
                         "    return a;\n}\n"
                         "kernel void k(device float *out [[buffer(0)]]) {\n"
                         "    float x = out[1];\n"
                         "    out[0] = pick(x, x);\n}\n")
        self.assertRegex(said, r"^case\.metal:9: k: the argument x, which another one")

    def test_shared_memory_as_an_argument(self):
        # WGSL would copy it, which hides what the other threads write.
        for body, why in (("w[0] = 1; return w[1];",
                           "threadgroup memory that a function can write"),
                          ("threadgroup_barrier(mem_flags::mem_threadgroup); return w[1];",
                           "threadgroup memory for a function with a barrier")):
            const = "" if "w[0] =" in body else "const "
            said = self.stop(f"static float f({const}threadgroup float *w) {{ {body} }}\n"
                             "kernel void k(device float *out [[buffer(0)]]) {\n"
                             "    threadgroup float w[4];\n    w[1] = 2;\n"
                             "    out[0] = f(w);\n}\n")
            self.assertRegex(said, rf"^case\.metal:7: k: {why}$")

    def test_attributes(self):
        stage = ("struct S { float4 at [[position]]; float x [[%s]]; };\n"
                 "fragment float4 k(S in [[stage_in]]) { return in.at * in.x; }\n")
        for word in ("center_no_perspective", "centroid_perspective", "user(position_ws)"):
            said = self.stop(stage % word)
            self.assertIn(f"the attribute {word} of S.x", said)
        with self.assertRaises(Stop) as stopped:
            self.tree("struct S { float4 at [[position]]; };\n"
                      "[[early_fragment_tests]] fragment float4 k(S in [[stage_in]]) {\n"
                      "    return in.at;\n}\n")
        self.assertEqual(stopped.exception.why,
                         "case.metal:4: the attribute early_fragment_tests of k")

    def test_a_fragment_that_gives_several_colors(self):
        said = self.stop("struct S { float4 a [[color(0)]]; float4 b [[color(1)]]; };\n"
                         "fragment S k(float4 at [[position]]) {\n    S s;\n"
                         "    s.a = s.b = at;\n    return s;\n}\n")
        self.assertIn("a fragment that gives a struct", said)

    def test_a_barrier_for_nothing(self):
        said = self.stop("kernel void k(device uint *out [[buffer(0)]]) {\n"
                         "    threadgroup_barrier(mem_flags::mem_none);\n"
                         "    out[0] = 1;\n}\n")
        self.assertRegex(said, r"^case\.metal:4: k: a barrier for other memory")

    def test_sampler_that_the_table_cannot_say(self):
        self.assertIn("lod_bias", str(self.stop_of(table.sampler, {"lod_bias": 1})))


class Reads(Case):
    """What the tool changes in the text before Clang reads it."""

    def test_a_macro_with_another_value(self):
        # The text may set it itself, or leave it to whoever compiles it.
        kernel = ("kernel void k(device int *out [[buffer(0)]],\n"
                  "              uint i [[thread_position_in_grid]]) { out[STEP * i] = 1; }\n")
        for text in ("#define STEP 384\n", "#ifndef STEP\n#define STEP 384\n#endif\n", ""):
            path = self.folder / "case.metal"
            path.write_text(HEAD + text + kernel)
            tree = Source(path, None, wgsl.SHIM, self.folder, CLANG, {"STEP": "512"})
            written = Module(tree, "k", {"workgroup": [64, 1, 1]}).translate()
            self.assertIn("512u", written)
            self.assertNotIn("384", written)


class Rules(Case):
    """The general rules that keep the shaders within the time of Metal's."""

    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as folder:
            path = HERE / "constructs.metal"
            settings = settings_of(path.read_text())
            tree = Source(path, None, wgsl.SHIM, Path(folder), CLANG)
            cls.text = {name: Module(tree, name, settings[name]).translate()
                        for name in tree.entries}

    def test_a_function_is_written_for_each_table(self):
        text = self.text["functions"]
        self.assertRegex(text, r"fn weigh\([^)]*\)[^}]*WEIGHTS\[")
        self.assertRegex(text, r"fn weigh_2\([^)]*\)[^}]*OTHER\[")
        self.assertNotIn("var<private>", text)

    def test_a_function_is_written_once_for_the_same_buffers(self):
        # sum() is for two buffers, and maybe() is for one and for a null pointer.
        self.assertEqual(len(re.findall(r"fn sum\w*\(", self.text["functions"])), 2)
        self.assertEqual(len(re.findall(r"fn maybe\w*\(", self.text["functions"])), 2)

    def test_a_picked_axis_is_written_out(self):
        text = self.text["picked_axis"]
        self.assertRegex(text, r"if \(axis == 0i\) \{")
        self.assertRegex(text, r"\} else if \(axis == 1i\) \{")
        self.assertNotIn("[axis]", text)

    def test_packed_halves_are_read_as_words(self):
        text = self.text["loads_packed_half3"]
        self.assertIn("var<storage, read> b_in: array<u32>;", text)
        self.assertIn("bitcast<vec2<f16>>", text)

    def test_loops_say_how_much_a_kernel_reads(self):
        # 14 half4, the last of them at 4 * 3 + 1.
        self.assertIn("var<uniform> u_in: array<vec4<u32>, 7>;", self.text["loads_weights"])

    def test_a_loop_with_the_hint_is_unrolled(self):
        self.assertNotIn("for (", self.text["unrolled_loop"])

    def test_a_loop_with_heavy_rounds_stays_one(self):
        text = self.text["heavy_loops"]
        self.assertRegex(text, r"neu_none = \w+\.x >> 31u;")
        self.assertIn("k <= (5i + i32(neu_none));", text)
        # And one that says so itself.
        self.assertIn("k < (3u + neu_none);", text)
        # Light rounds may be written out, and an array of the function wants them to be.
        self.assertIn("k < 6u;", text)
        self.assertIn("k < 4i;", text)
        # So does a table of constants.
        self.assertIn("k < 7i;", text)

    def thrown_away(self, body):
        """A fragment stage with @body, whose inputs are flat `side` and smooth `place`."""
        tree = self.tree("struct In { float4 at [[position]]; float2 place; "
                         "float side [[flat]]; };\n"
                         "fragment float4 k(In in [[stage_in]]) {\n" + body + "\n}\n")
        return Module(tree, "k").translate()

    def test_half_color_is_widened_at_the_fragment_boundary(self):
        tree = self.tree("struct In { float4 at [[position]]; };\n"
                         "fragment half4 k(In in [[stage_in]]) {\n"
                         "    if (in.at.x < 0) discard_fragment();\n"
                         "    half4 color = half4(in.at);\n"
                         "    return color;\n}\n")
        text = Module(tree, "k").translate()
        self.assertIn("-> @location(0) vec4<f32>", text)
        self.assertIn("return vec4<f32>(color);", text)
        self.assertRegex(text, r"discard;\n\s+return vec4<f32>\(\);")

    def test_a_thrown_away_fragment_ends_its_shader(self):
        # At once where nobody takes a derivative, and with its whole quad otherwise.
        gone = "if (in.place.x < 0) discard_fragment();\n"
        plain, derives = "return in.at;", "return dfdx(in.at);"
        text = self.thrown_away(gone + plain)
        self.assertRegex(text, r"discard;\n\s+return vec4<f32>\(\);")
        self.assertNotIn("dpdx", text)
        ends = r"if \(neu_quad_gone\(\w+\)\) \{\n\s+discard;\n\s+return vec4<f32>\(\);"
        self.assertRegex(self.thrown_away(gone + derives), ends)
        self.assertRegex(self.thrown_away("if (in.side > 1) { " + gone + "}\n" + derives), ends)
        # The other three may be in another branch here.
        text = self.thrown_away("if (in.place.y > 1) { " + gone + "}\n" + derives)
        self.assertIn("discard;", text)
        self.assertNotIn("neu_quad_gone", text)

    def test_the_name_of_an_index_does_not_hide_its_pixel(self):
        text = self.text["loads_a_named_pixel"]
        self.assertIn("let first = ", text)
        self.assertNotRegex(text, r"[/%] 3u")

    def test_small_values_take_a_word(self):
        self.assertIn("var<storage, read_write> b_out: array<u32>;", self.text["stores_bytes"])

    def test_a_struct_is_declared_where_wgsl_lays_it_out_so(self):
        self.assertIn("array<Plain>", self.text["loads_struct"])
        self.assertIn("array<u32>", self.text["loads_struct_of_small_values"])


# A little of neu/gpu/gpu.h, and the start of a function that draws a frame.
GPU = """
struct neu_gpu;
enum neu_kernel { NEU_KERNEL_first, NEU_KERNEL_second };
int neu_gpu_alloc(unsigned int *out, const struct neu_gpu *gpu,
		  unsigned long size, void *err);
void neu_gpu_run(const struct neu_gpu *gpu, void *enc, enum neu_kernel kernel,
		 const unsigned int *buffers, unsigned long nr, const int *args,
		 unsigned long nr_args, unsigned long t, unsigned long x,
		 unsigned long y);
#define LIST(...) (const unsigned int[]){ __VA_ARGS__ }
#define NR(...) (sizeof(LIST(__VA_ARGS__)) / sizeof(unsigned int))
#define BUFFERS(...) LIST(__VA_ARGS__), NR(__VA_ARGS__)
#define ARGS(...) (const int[]){ __VA_ARGS__ }, NR(__VA_ARGS__)
struct neu_pipeline_desc {
	const char *vertex;
	const char *fragment;
	unsigned char samples;
};
int neu_pipeline_create(void **out, const struct neu_gpu *gpu,
			const struct neu_pipeline_desc *desc, void *err);
void neu_draw_pipeline(void *draw, void *pipeline);
void neu_draw_triangles(void *draw, unsigned long first, unsigned long nr);
void neu_vertex_bytes(void *draw, unsigned int slot, const void *data,
		      unsigned long len);
"""
ENGINE = """
#include "gpu.h"
struct draws {
	void *near;
	void *far;
};
struct world {
	unsigned int out;
	unsigned int tags;
	unsigned int light;
	unsigned int lost;
};
void create(const struct neu_gpu *gpu, struct world *w)
{
	neu_gpu_alloc(&w->out, gpu, 256, 0);
	neu_gpu_alloc(&w->tags, gpu, 64, 0);
	neu_gpu_alloc(&w->light, gpu, 64, 0);
}
/* HELPERS */
void frame(const struct neu_gpu *gpu, void *enc, const struct world *w)
{
"""
FIRST = "neu_gpu_run(gpu, enc, NEU_KERNEL_first, BUFFERS(w->tags), ARGS(1, 2), 64, 1, 1);\n"
SECOND = ("neu_gpu_run(gpu, enc, NEU_KERNEL_second, BUFFERS(w->out, w->tags), 0, 0, 64, 1, 1);\n")
WRITES = """
kernel void first(device uchar *tags [[buffer(0)]], constant int *args [[buffer(1)]],
                  uint i [[thread_position_in_grid]]) {
    tags[i] = uchar(args[i & 1]);
}
"""
READS = """
kernel void second(device uint *out [[buffer(0)]], device const uchar *tags [[buffer(1)]],
                   uint i [[thread_position_in_grid]]) {
    out[i] = tags[i];
}
"""


class Engine(Case):

    def write_engine(self, code, helpers=""):
        """The C code of a frame, and the command that compiles it."""
        source, database = self.folder / "engine.c", self.folder / "commands.json"
        (self.folder / "gpu.h").write_text(GPU)
        source.write_text(ENGINE.replace("/* HELPERS */", helpers) + code + "}\n")
        database.write_text(json.dumps([{
            "directory": str(self.folder), "file": str(source),
            "command": f"{CLANG} -std=gnu23 -c {source} -o engine.o"}]))
        return database

    def engine(self, code, stages, helpers=""):
        """What the C code of a frame binds."""
        return read_engine(self.write_engine(code, helpers), [self.folder], stages,
                           self.folder / "modules", 1)


class Runs(Engine):
    """Whatever became of an earlier run, a build has the modules of its texts or none."""

    def setUp(self):
        super().setUp()
        self.out = self.folder / "out"
        (self.folder / "slots.json").write_text("{}")
        self.args = argparse.Namespace(
            text=["case"], texts=self.folder, out=self.out, define=[], clang=CLANG, jobs=1, vulkan=False, linux_webgpu=False,
            commands=self.write_engine(FIRST + SECOND))
        self.out.mkdir()
        self.assertEqual(self.files(), {})
        self.before = self.run_tool(WRITES + READS)
        self.assertEqual(len(self.before), 3)

    def run_tool(self, text):
        (self.folder / "case.metal").write_text(HEAD + text)
        with mock.patch.multiple(wgsl, SOURCES=[self.folder], SLOTS=self.folder / "slots.json"):
            wgsl.translate(self.args)
        return self.files()

    def files(self):
        """What the build compiles."""
        return {path: path.read_text() for path in
                (*self.out.glob("case/*.wgsl"), *self.out.glob("shaders_table.c"))}

    def test_a_run_that_stops_writes_nothing(self):
        other = WRITES.replace("args[i & 1]", "args[0]")
        self.stop_of(self.run_tool, other + READS.replace("out[i] =", "end: out[i] ="))
        self.assertEqual(self.files(), self.before)
        self.assertEqual(self.run_tool(WRITES + READS), self.before)
        self.assertNotEqual(self.run_tool(other + READS), self.before)

    def test_a_module_that_somebody_changed_is_written_again(self):
        path = self.out / "case" / "first.wgsl"
        path.write_text(self.before[path][:-20])
        self.assertEqual(self.run_tool(WRITES + READS), self.before)

    def test_a_run_that_is_cut_off_leaves_no_table(self):
        def cut_off(path, text):
            if path.name == "second.wgsl":
                raise KeyboardInterrupt
            path.write_text(text)

        other = WRITES.replace("args[i & 1]", "args[0]") + READS.replace("tags[i]", "tags[0]")
        with mock.patch.object(wgsl, "write", cut_off), self.assertRaises(KeyboardInterrupt):
            self.run_tool(other)
        self.assertNotIn(self.out / "shaders_table.c", self.files())
        self.assertEqual(self.run_tool(WRITES + READS), self.before)

    def test_a_text_that_changes_during_the_run(self):
        receive, path = wgsl.Text.receive, self.folder / "case.metal"

        def late(text):
            path.write_text(HEAD + READS)
            return receive(text)

        with mock.patch.object(wgsl.Text, "receive", late):
            said = self.stop_of(self.run_tool, WRITES.replace("args[i & 1]", "args[0]") + READS)
        self.assertIn("case.metal has changed while", said.why)
        self.assertEqual(self.files(), self.before)


class Pipelines(Engine):
    """The stages of a pipeline are read from its description in C."""

    stages = {"shape": "vertex", "light": "fragment", "outline": "vertex"}
    draw = ("neu_draw_pipeline(enc, d->near);\nneu_vertex_bytes(enc, 1, w, 4);\n"
            "neu_draw_triangles(enc, 0, 3);\n"
            "neu_draw_pipeline(enc, d->far);\nneu_vertex_bytes(enc, 1, w, 8);\n"
            "neu_draw_triangles(enc, 0, 3);\n")

    def check(self, create):
        found = self.engine("struct draws *d = (struct draws *)w;\n" + create + self.draw,
                            self.stages)
        self.assertEqual(found.pipelines, {("shape", "light"), ("outline", None)})
        sizes = {name: {what[1] for what in slots[1]} for name, slots in found.slots.items()}
        self.assertEqual(sizes, {"shape": {4}, "outline": {8}})

    def test_one_by_one(self):
        self.check('const struct neu_pipeline_desc near = { "shape", "light", 4 };\n'
                   'const struct neu_pipeline_desc far = { .vertex = "outline" };\n'
                   "neu_pipeline_create(&d->near, gpu, &near, 0);\n"
                   "neu_pipeline_create(&d->far, gpu, &far, 0);\n")

    def test_a_table_of_them(self):
        self.check("const struct { void **out; struct neu_pipeline_desc desc; } all[] = {\n"
                   '{ &d->near, { "shape", "light", 4 } }, { &d->far, { "outline" } } };\n'
                   "for (int i = 0; i < 2; i++)\n"
                   "neu_pipeline_create(all[i].out, gpu, &all[i].desc, 0);\n")

    def test_stages_that_the_tool_cannot_tell(self):
        for vertex in ('"other"', "(const char *)w"):
            said = self.stop_of(self.engine, "void *out;\nneu_pipeline_create(&out, gpu,\n"
                                f"&(struct neu_pipeline_desc){{ {vertex} }}, 0);\n", self.stages)
            self.assertRegex(said.why, r"^engine\.c:\d+: cannot tell the stages of a pipeline")


class Agreement(Engine):
    """All entry points that share a buffer see the same values in it. Who shares one is read
    from the C code."""

    def share(self, code, metal, notes=None, helpers=""):
        slots = self.folder / "slots.json"
        slots.write_text(json.dumps(notes or {}))
        tree = self.tree(metal)
        facts = {name: Module(tree, name).facts() for name in tree.entries}
        stages = {name: fact["stage"] for name, fact in facts.items()}
        engine = self.engine(code, stages, helpers)
        return Sharing(engine, read_notes(slots), {"case": facts}).settings["case"]

    def said(self, *args):
        return self.stop_of(self.share, *args).why

    def test_the_c_code_gives_the_settings(self):
        settings = self.share(FIRST + SECOND, WRITES + READS)
        self.assertEqual(settings["first"]["uniform"], {1: 8})
        self.assertEqual(settings["first"]["workgroup"], [64, 1, 1])
        # first writes bytes, so both have a word for each.
        self.assertEqual(settings["first"]["wide"], {0: "words"})
        self.assertEqual(settings["second"]["wide"], {1: "words"})

    def test_other_values_at_the_same_place(self):
        said = self.said(FIRST + SECOND, WRITES + READS.replace("const uchar", "const ushort"))
        self.assertRegex(said, r"^two entry points see one buffer differently at byte \d+: ")
        self.assertIn("second has it in buffer 1 as ", said)
        self.assertIn("first has it in buffer 0 as ", said)

    def test_two_ways_to_widen(self):
        pixels = READS.replace("device const uchar *tags", "device packed_uchar3 *tags") \
            .replace("out[i] = tags[i];", "tags[i] = packed_uchar3(uchar3(1));")
        self.assertIn("world.tags is widened in two ways",
                      self.said(FIRST + SECOND, WRITES + pixels))

    def test_a_buffer_that_is_handed_on(self):
        # The same buffer by way of a variable and a function.
        code = SECOND.replace("w->tags", "again") + FIRST
        settings = self.share("unsigned int again = w->tags;\n" + code, WRITES + READS)
        self.assertEqual(settings["second"]["wide"], {1: "words"})

    def test_a_slot_that_nothing_binds(self):
        self.assertIn("nothing in the C code gives second its buffer 1 (tags)",
                      self.said(SECOND.replace("w->out, w->tags", "w->out") + FIRST,
                                WRITES + READS))

    def test_a_buffer_that_cannot_be_followed(self):
        # The writer would widen it, and the reader would not know.
        function = "unsigned int tags_of(const struct world *w)"
        for before, tags, helpers in (
                ("unsigned int id = 0xffffffff;\n__builtin_memcpy(&id, &w->tags, 4);\n", "id", ""),
                ("", "w->out + 1", ""),
                ("unsigned int id = 0;\nid |= w->tags;\n", "id", ""),
                ("union { unsigned int a; int b; } u = { .a = w->tags };\n", "u.a", ""),
                ("unsigned int id;\nfind(w, &id);\n", "id",
                 "void find(const struct world *w, unsigned int *id);\n"),
                ("", "tags_of(w)", function + ";\n"),
                ("", "(unsigned int)tags_of(w)",
                 "static int tags_of(const struct world *w) { return w->tags; }\n")):
            code = FIRST + before + SECOND.replace("w->out, w->tags", "w->out, " + tags)
            with self.subTest(tags=tags, helpers=helpers):
                said = self.said(code, WRITES + READS, None, helpers)
                self.assertRegex(said, r"^engine\.c:\d+: cannot tell which buffer second gets in "
                                       r"buffer 1$")

    def test_a_binding_that_cannot_be_followed(self):
        for code, what in (
                (FIRST.replace("NEU_KERNEL_first", "kernel_of(w)"), "the kernel of a dispatch"),
                ("neu_vertex_bytes(enc, w->out, w, 4);\n", "the number of a slot"),
                ("neu_draw_triangles(enc, 0, 3);\n", "the pipeline of this")):
            said = self.said(FIRST + SECOND + code, WRITES + READS, None,
                             "enum neu_kernel kernel_of(const struct world *w);\n")
            self.assertRegex(said, rf"^engine\.c:\d+: cannot tell {what}$")

    def test_a_buffer_that_nothing_makes(self):
        said = self.said(FIRST + SECOND.replace("w->tags", "w->lost"), WRITES + READS)
        self.assertRegex(said, r"^case\.metal:\d+: second gets world\.lost in buffer 1, and "
                               r"nothing in the C code makes that$")

    def test_a_kernel_that_nothing_dispatches(self):
        self.assertIn("nothing in the C code", self.said(FIRST, WRITES + READS))

    def test_two_sizes_of_groups(self):
        twice = FIRST + FIRST.replace("64, 1, 1", "96, 1, 1")
        settings = self.share(twice, WRITES)
        self.assertEqual(settings["first"]["workgroup"], [32, 1, 1])
        grouped = WRITES.replace("uint i [[", "uint g [[threadgroup_position_in_grid]], uint i [[")
        self.assertIn("first works in groups", self.said(twice, grouped))

    def test_several_runs(self):
        settings = self.share(FIRST + SECOND, WRITES + READS, {"first": {"runs": 3, "own": [1]}})
        written = Module(self.tree(WRITES), "first", settings["first"]).translate()
        self.assertIn("var<uniform> u_args: array<array<vec4<u32>, 1>, 3>;", written)
        self.assertIn("neu_run = group_in.z;", written)
        self.assertIn("u_args[neu_run][", written)
        grid = WRITES.replace("uint i", "uint3 at").replace("args[i & 1]", "args[at.x & 1]") \
            .replace("tags[i]", "tags[at.x]")
        said = self.stop_of(Module(self.tree(grid), "first", settings["first"]).translate)
        self.assertIn("counts in three directions", said.why)

    def test_the_slot_file_says_nothing_more(self):
        for notes, said in (
                ({"third": {}}, "names third, which no text has"),
                ({"first": {"storage": [5]}}, "names buffer 5 of first"),
                ({"first": {"format": {"0": "rgba8unorm"}}}, "names texture 0 of first"),
                ({"first": {"size": 3}}, "what is size?"),
                ({"first": {"uniform": [1]}}, "a uniform, which its size decides already"),
                ({"first": {"runs": 3}}, "gives first runs without what they have"),
                ({"first": {"own": [1]}}, "gives first runs without what they have"),
                ({"first": {"runs": 3, "own": [0]}}, "which the C code does not pass by value"),
                ({"first": {"runs": 9999, "own": [1]}}, "need more of buffer 1 than a uniform"),
                ({"second": {"unread": {"1": "world.light"}}}, "nothing binds that there")):
            self.assertIn(said, self.said(FIRST + SECOND, WRITES + READS, notes))


class Built(unittest.TestCase):
    """The shaders of the build. Dawn cannot refuse what came after the first version of the
    language in all cases, so this looks for the rest."""

    @classmethod
    def setUpClass(cls):
        if not BUILT:
            raise unittest.SkipTest("--built names no folder")
        cls.text = {path: path.read_text() for path in sorted(BUILT.glob("*/*.wgsl"))}

    def each(self, pattern, test):
        """Check every match of @pattern."""
        found = 0
        for path, text in self.text.items():
            code = re.sub(r"//.*", "", text)
            for m in re.finditer(pattern, code):
                found += 1
                if not test(m, code):
                    self.fail(f"{path}: {m[0]}")
        return found

    def test_there_are_shaders(self):
        self.assertGreater(len(self.text), 200)

    def test_pointers_are_to_whole_variables(self):
        # unrestricted_pointer_parameters
        self.assertGreater(self.each(r"ptr<(\w+)", lambda m, _: m[1] == "function"), 0)
        self.each(r"[(,] *&(\w+)([.\[]?)", lambda m, _: not m[2])

    def test_members_are_not_taken_from_pointers(self):
        # pointer_composite_access
        def no_access(m, code):
            body = code[m.end():code.index("\n}", m.end())]
            return not re.search(rf"(?<![\w.]){m[1]}[.\[]", body)
        self.each(r"(\w+): ptr<function", no_access)

    def test_textures_are_only_written(self):
        # readonly_and_readwrite_storage_textures
        self.assertGreater(self.each(r"texture_storage_\w+<\w+, (\w+)>",
                                     lambda m, _: m[1] == "write"), 0)

    def test_uniforms_are_vectors_of_four(self):
        # uniform_buffer_standard_layout
        self.assertGreater(self.each(r"var<uniform> \w+: ([^;]+);",
                                     lambda m, _: re.fullmatch(
                                         r"(array<)?array<vec4<u32>, \d+>(?(1), \d+>)", m[1])), 0)

    def test_nothing_else_is_new(self):
        self.each(r"\b(var<immediate>|binding_array|dot4[IU]8Packed|(un)?pack4x[IU]8\w*|requires|"
                  r"enable (?!f16;)\w+|@builtin\((frag_depth|subgroup_\w+)\))", lambda m, _: False)


def main():
    global CLANG, BUILT
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--clang", default=CLANG)
    parser.add_argument("--built", type=Path)
    args, rest = parser.parse_known_args()
    CLANG, BUILT = args.clang, args.built
    unittest.main(argv=[sys.argv[0], *rest])


if __name__ == "__main__":
    main()
