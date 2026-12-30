"""Experimental CUDA execution of Verilator 5.054 generated signal updates.
No PyTorch inference. torch manages device allocations and the CUDA context only.
"""

import re
import os
import sys
import subprocess
import time
import json
from ctypes import (
    CDLL,
    c_char_p,
    c_int,
    c_size_t,
    c_void_p as ptr,
    byref,
    addressof,
    create_string_buffer,
)
from pathlib import Path
import numpy as np
from rtl import ROOT, DIR, BASE, REPORT

sys.path.insert(0, str(ROOT / "hmi"))
from rtl_runtime import parse_trace
from smart_sorting_hmi import preprocess_rgb565, run_fpga_int8_inference
import torch


def codegen():
    tool = ROOT / "tools/verilator/verilator"
    build = ROOT / "runtime/gpu_gen"
    build.mkdir(exist_ok=True)
    env = dict(os.environ, VERILATOR_ROOT=str(tool))
    subprocess.run(
        [
            tool / "bin/verilator_bin.exe",
            "--cc",
            "-O3",
            "--compiler",
            "msvc",
            "-Wno-WIDTHTRUNC",
            "-Wno-WIDTHEXPAND",
            "--top-module",
            "stream_sort",
            "-GHOLD=16",
            "-GGAP=10",
            "--Mdir",
            build,
            BASE.parent / "fpga_plc_bridge.v",
            BASE / "cnn_stage.sv",
            BASE / "stream_sort.sv",
        ],
        env=env,
        cwd=ROOT,
        check=True,
    )
    root = "Vstream_sort___024root"
    h = (build / (root + ".h")).read_text()
    s = (build / (root + "__0.cpp")).read_text()
    c = (build / "Vstream_sort__ConstPool__0__Slow.cpp").read_text()
    h = (
        "struct DUT {\n"
        + h[h.index("// TOP LEVEL PORTS") : h.index("// INTERNAL VARIABLES")]
        + "\n};\n"
    )
    s = re.sub(r"#ifdef VL_DEBUG.*?#endif[^\n]*", "", s, flags=re.S)
    s = re.sub(
        r"^ *(?:#include|VL_DEBUG_IF|Vstream_sort__Syms|extern const).*",
        "",
        s,
        flags=re.M,
    )
    s = s.replace("std::ref(*vlSelf).get()", "*vlSelf").replace(root, "DUT")
    s = re.sub("^(bool |void )", "__device__ " + r"\1", s, flags=re.M)
    assert (
        "DUT___eval_nba" in s
        and "DUT___eval_ico" in s
        and "DUT___nba_sequent__TOP__1" in s
    )
    c = c[c.index("extern VL_CONSTINIT") :].replace(
        "extern VL_CONSTINIT_CXX20", "__device__"
    )
    words = []
    loader = ["__device__ void load_rom(DUT& d,const unsigned* rom){"]
    for i in range(5):
        for suffix, field in [("w", "weights"), ("b", "biases")]:
            name = f"stream_sort__DOT__s{i}__DOT__{field}"
            lines = (BASE / f"mem/s{i}{suffix}.mem").read_text().splitlines()
            n = (len(lines[0]) + 7) // 8
            loader.append(
                f'static_assert(sizeof(d.{name})=={len(lines) * n * 4},"ROM");'
            )
            loader.append(
                f"for(int j=0;j<{len(lines) * n * 4};++j)((unsigned char*)&d.{name})[j]=((const unsigned char*)(rom+{len(words)}))[j];"
            )
            for row in lines:
                words.extend((int(row, 16) >> (32 * j)) & 0xFFFFFFFF for j in range(n))
    loader.append("}")
    src = "\n".join(
        [
            (DIR / "device.cuh").read_text(),
            h,
            c,
            s,
            *loader,
            (DIR / "device.cu").read_text(),
        ]
    )
    (build / "circuit.cu").write_text(src)
    return src.encode(), np.asarray(words, dtype=np.uint32)


def check(status):
    if status:
        raise RuntimeError(f"CUDA status {status}")


def compile_cuda(src):
    lib = CDLL(str(Path(torch.__file__).parent / "lib/nvrtc64_120_0.dll"))
    prog = ptr()
    check(lib.nvrtcCreateProgram(byref(prog), src, b"circuit.cu", 0, None, None))
    opts = [
        b"--std=c++17",
        b"--gpu-architecture=sm_89",
        b"--device-as-default-execution-space",
    ]
    status = lib.nvrtcCompileProgram(prog, len(opts), (c_char_p * len(opts))(*opts))
    n = c_size_t()
    lib.nvrtcGetProgramLogSize(prog, byref(n))
    log = create_string_buffer(n.value)
    lib.nvrtcGetProgramLog(prog, log)
    (ROOT / "runtime/gpu_gen/nvrtc.log").write_bytes(log.value)
    if status:
        raise RuntimeError(log.value.decode()[:1100])
    check(lib.nvrtcGetCUBINSize(prog, byref(n)))
    cubin = create_string_buffer(n.value)
    check(lib.nvrtcGetCUBIN(prog, cubin))
    lib.nvrtcDestroyProgram(byref(prog))
    return cubin


class Simulator:
    def __init__(self):
        if torch.cuda.get_device_capability() != (8, 9):
            raise RuntimeError("requires sm_89")
        src, words = codegen()
        self.rom = torch.from_numpy(words).cuda()
        self.drv = CDLL("nvcuda.dll")
        self.mod = ptr()
        self.fn = ptr()
        cubin = compile_cuda(src)
        check(self.drv.cuModuleLoadData(byref(self.mod), cubin))
        check(self.drv.cuModuleGetFunction(byref(self.fn), self.mod, b"sim"))

    def run(self, frames):
        n = len(frames)
        assert (
            frames.shape == (n, 56, 56) and frames.dtype == np.uint16 and 1 <= n <= 1024
        )
        state = torch.zeros(n * 131072, dtype=torch.uint8, device="cuda")
        x = torch.from_numpy(frames).contiguous().cuda()
        y = torch.zeros((n, 128), dtype=torch.int32, device="cuda")
        stream = ptr(torch.cuda.current_stream().cuda_stream)
        for t in range(0, 131072, 2048):
            args = [ptr(z.data_ptr()) for z in (state, x, self.rom, y)] + [
                c_int(v) for v in (n, t, 2048)
            ]
            values = (ptr * len(args))(*(addressof(a) for a in args))
            check(
                self.drv.cuLaunchKernel(
                    self.fn, (n + 31) // 32, 1, 1, 32, 1, 1, 0, stream, values, None
                )
            )
        data = y.cpu().numpy()
        if not np.all((data[:, 125] == 1) & (data[:, 124] == 0)):
            raise RuntimeError(str(data[0]))
        traces = []
        for row in data:
            lines = (
                [f"S {i} {v}" for i, v in enumerate(row[:5])]
                + ["R " + " ".join(map(str, row[5:10]))]
                + [f"B {i} {row[10 + 2 * i]} {row[11 + 2 * i]}" for i in range(57)]
                + ["DONE"]
            )
            traces.append(parse_trace("\n".join(lines)))
        return traces


if __name__ == "__main__":
    sim = Simulator()
    print("compiled", torch.cuda.get_device_name(), flush=True)
    folder = ROOT / "model/cnn5_int8"
    samples = [
        x
        for x in json.loads((folder / "splits_5cls.json").read_text("utf8"))
        if x["split"] == "test"
    ]
    with np.load(folder / "integer_model.npz") as src:
        model = dict(src)
    records = []
    for n in [1, 32, 937]:
        inputs = np.stack(
            [
                preprocess_rgb565(ROOT / "dataset" / x["rel_path"])[2]
                for x in samples[:n]
            ]
        )
        t = time.perf_counter()
        results = sim.run(inputs)
        dt = time.perf_counter() - t
        print(n, dt, results[0]["scores"], flush=True)
        for r, px in zip(results, inputs):
            ref = run_fpga_int8_inference(px, model)
            assert r["time_ns"] == 2537100
            assert all(r[k] == ref[k] for k in ref), (r["scores"], ref["scores"])
        records.append(
            dict(
                device=torch.cuda.get_device_name(),
                frames=n,
                score_matches=n * 5,
                seconds=dt,
                ms_per_frame=dt * 1000 / n,
            )
        )
        (REPORT / "cuda.json").write_text(json.dumps(records, indent=2))
