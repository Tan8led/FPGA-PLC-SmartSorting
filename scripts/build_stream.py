"""Build the compiled RTL worker from source with local Verilator and MSVC."""

from pathlib import Path
import subprocess
import shutil
import sys
import json
import os
from pack_stream import packed, DST

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hmi"))
from stream_runner import ACCEL, EXE, MANIFEST, hashes  # noqa: E402


def main():
    for name, data in packed():
        (DST / name).write_bytes(data.encode("ascii"))
    tool = ROOT / "tools/verilator/verilator/bin/verilator_bin.exe"
    if not tool.is_file():
        raise SystemExit(
            "python -m pip install --target tools/verilator --only-binary=:all: --no-deps verilator==5.54.0"
        )
    subprocess.run([ACCEL / "compile.cmd"], cwd=ROOT, check=True)
    EXE.parent.mkdir(parents=True, exist_ok=True)
    temp = EXE.with_suffix(".tmp")
    shutil.copyfile(ROOT / "runtime/build_stream/sorter.exe", temp)
    os.replace(temp, EXE)
    version = subprocess.check_output([tool, "--version"], text=True).strip()
    MANIFEST.write_text(
        json.dumps(dict(version=version, files=hashes()), indent=2) + "\n", "utf8"
    )
    print(version, EXE)


if __name__ == "__main__":
    main()
