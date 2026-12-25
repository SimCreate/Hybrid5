#!/usr/bin/env python3
"""Build the native Hybrid5 processes on their respective Linux hosts. No SSH or deployment."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shutil
import subprocess as sp
import tempfile


ROOT = Path(__file__).resolve().parent
CUDA = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
NVCC = str(CUDA / "bin/nvcc")
CXX = os.environ.get("CXX", "g++")


def run(*args):
    sp.run(args, check=True)


def insert(source, target, anchor, replacement):
    text = source.read_text()
    if text.count(anchor) != 1:
        raise ValueError(f"Unexpected source layout in {source}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text.replace(anchor, replacement))


def build(role, jobs, tmp):
    gb = role == "gb10"
    arch = "121a" if gb else "120a"
    out = ROOT / "build"
    src = ROOT / "src"
    pico = ROOT / "pico"
    base = pico / "shared"
    tree = tmp / "pico"
    shutil.copytree(base, tree)
    shutil.copytree(pico / role, tree, dirs_exist_ok=True)
    cuda = [NVCC, "-O3", "-std=c++20", "-gencode", f"arch=compute_{arch},code=sm_{arch}"]
    cpp = [CXX, "-O3", "-std=c++20", "-I" + str(CUDA / "include")]
    libs = ["-libverbs", "-lpthread", "-lcuda"]
    includes = ["-I" + str(tree)]
    common = ["--expt-relaxed-constexpr", "-lineinfo"]
    tasks = []

    def compile_one(source, name, opts):
        obj = tmp / (name + ".o")
        compiler = cuda if source.suffix == ".cu" else cpp
        tasks.append((source, obj, compiler + opts))
        return obj

    def compile_task(task):
        source, obj, cmd = task
        print("Compiling", obj.name, flush=True)
        run(*cmd, "-c", source, "-o", obj)

    if gb:
        # The worker uses the original prefill interface in daemon.cu. Its
        # model path uses the newer kernel with a per-thread variant switch.
        private = tmp / "private/model/model.h"
        insert(tree / "model/model.h", private, "  struct Impl;\n",
               "  struct Impl;\n  Impl& hybrid_state() {return *d_;}\n")
        pf = tree / "kernels/prefill.cu"
        anchor = "int moe_up_v2_mode() {\n"
        insert(pf, pf, anchor,
               "static thread_local int hybrid_up_variant = 0;\n"
               'extern "C" void hybrid_pf_up_variant(int mode) { hybrid_up_variant=mode; }\n'
               + anchor + "  if (hybrid_up_variant > 0) return hybrid_up_variant;\n")
        private_inc = ["-I" + str(tmp / "private")] + includes
        old_inc = ["-I" + str(base), "-I" + str(pico / "gb10")]
        legacy = compile_one(base / "kernels/prefill.cu", "legacy", common + old_inc)
        daemon = compile_one(src / "daemon.cu", "daemon", ["-DHYBRID5_SPARK"] + old_inc)
        direct = [daemon, legacy,
                  compile_one(src / "moe.cu", "moe", ["--expt-relaxed-constexpr"] + includes),
                  compile_one(src / "model.cpp", "model", private_inc),
                  compile_one(src / "prefill.cu", "prefill", ["--expt-relaxed-constexpr"] + private_inc),
                  compile_one(src / "ring.cpp", "ring", private_inc),
                  compile_one(pf, "worker_pf", common + includes)]
    else:
        direct = [compile_one(src / "daemon.cu", "daemon", ["-DHYBRID5_COORD"] + includes)]
        for stem in ("moe", "attn_pf", "dense"):
            opts = ["--expt-relaxed-constexpr"] + includes
            if stem == "moe":
                opts.append("-DHYBRID5_MOE_COORD")
            direct.append(compile_one(src / (stem + ".cu"), stem, opts))
        relay = compile_one(src / "relay.cpp", "relay", ["-I" + str(pico / "gb10")] + includes)

    objects = []
    for source in sorted(tree.rglob("*")):
        if source.suffix not in (".cu", ".cpp") or (gb and source == pf):
            continue
        name = "pico_" + "_".join(source.relative_to(tree).parts)
        opts = common if source.suffix == ".cu" else ["-std=gnu++20"]
        objects.append(compile_one(source, name, opts + includes))
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(compile_task, tasks))
    archive = tmp / "libpico.a"
    run("ar", "rcs", archive, *objects)
    if gb:
        syms = sp.check_output(["nm", "-g", "--defined-only", legacy], text=True)
        mapping = tmp / "symbols"
        mapping.write_text("".join(f"{s} legacy7_{s}\n" for _, flag, s in
                                   (line.split() for line in syms.splitlines()) if flag in "TDBR"))
        for obj in (legacy, daemon):
            run("objcopy", "--redefine-syms=" + str(mapping), obj)
    else:
        run(*cpp, relay, "-libverbs", "-pthread", "-o", tmp / "relay")
    target = "worker" if gb else "coord"
    run(NVCC, *direct, "-Xlinker", "--start-group", archive, "-Xlinker", "--end-group",
        *libs, "-o", tmp / target)
    for binary in ([target] if gb else [target, "relay"]):
        os.replace(tmp / binary, out / binary)
        print("Built", out / binary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("rtx", "gb10"))
    parser.add_argument("-j", "--jobs", type=int, default=2)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("jobs must be positive")
    if not Path(NVCC).is_file():
        parser.error("Set CUDA_HOME to the CUDA toolkit directory")
    (ROOT / "build").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=ROOT / "build") as scratch:
        build(args.role, args.jobs, Path(scratch))
