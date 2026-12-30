"""Repack the existing INT8 weights; no training or inference."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "fpga/rtl/npu_full/mem"
DST = ROOT / "fpga/rtl/stream/mem"


def packed():
    for idx, (ci, co, lanes, parallel) in enumerate(
        [
            (3, 16, 16, 1),
            (16, 32, 16, 2),
            (32, 48, 16, 1),
            (48, 64, 8, 1),
            (64, 5, 5, 1),
        ]
    ):
        tag = f"conv{idx}" if idx < 4 else "fc"
        weights = [
            bytes.fromhex(s)[::-1]
            for s in (SRC / f"{tag}_weights.mem").read_text().splitlines()
        ]
        bias = bytes.fromhex((SRC / f"{tag}_bias.mem").read_text().strip())[::-1]
        assert (
            len(weights) == ci * 9
            and all(len(w) == co for w in weights)
            and len(bias) == co * 4
        )
        lines = []
        for tile in range(0, co, lanes):
            for ch in range(0, ci, parallel):
                for k in range(9):
                    row = b"".join(
                        weights[(ch + j) * 9 + k][tile : tile + lanes]
                        for j in range(parallel)
                    )
                    lines.append(row[::-1].hex())
        yield f"s{idx}w.mem", "\n".join(lines) + "\n"
        yield (
            f"s{idx}b.mem",
            "\n".join(
                bias[k : k + 4 * lanes][::-1].hex()
                for k in range(0, len(bias), 4 * lanes)
            )
            + "\n",
        )


if __name__ == "__main__":
    DST.mkdir(parents=True, exist_ok=True)
    for name, data in packed():
        (DST / name).write_bytes(data.encode("ascii"))
