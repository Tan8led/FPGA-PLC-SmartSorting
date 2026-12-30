"""Drive sampled I/O directly, including after a trip. No automatic purge response."""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "hmi"))
from plc_st20_engine import SiemensST20Engine


def waveform(code, t, fault, bit, level):
    data = code if t < 270 or t >= 530 else code ^ 7
    valid = 60 <= t < 220 or 320 <= t < 480
    if fault == "stuck_bit":
        data = (data & ~(1 << bit)) | (level << bit)
    elif fault == "spike_then_frame":
        if 40 <= t < 60:
            return 0, True
        return (code if t < 410 else code ^ 7), (200 <= t < 360 or 460 <= t < 620)
    elif fault == "first_scan_changes" and t == 60:
        data = 0
    elif fault == "inverse_changes" and t == 420:
        data ^= 1
    elif fault == "late_stuck_first":
        return 0, t >= 760
    elif fault == "late_stuck_inverse":
        return (0 if t < 710 else 7), (500 <= t < 660 or t >= 760)
    return data, valid


def run(code, fault="control", bit=None, level=None):
    plc = SiemensST20Engine()
    for t in range(20, 2001, 20):
        plc.I["I1.1"] = bool((t // 500) % 2)
        plc.scan(20)
    for state in (True, False):
        plc.I["I0.0"] = state
        plc.scan(0)
    assert plc.Q["Q0.0"]
    alarm, lock, motions = None, None, []
    for t in range(0, 6021, 20):
        data, valid = waveform(code, t, fault, bit, level)
        plc.I["I0.4"] = t < 260
        plc.I["I1.0"] = valid
        plc.I["I1.1"] = bool((t // 500) % 2)
        for i in range(3):
            plc.I[f"I0.{i+5}"] = bool(data & (1 << i))
        plc.scan(20 if t else 0)
        if alarm is None and plc.Q["Q0.7"]:
            alarm = t
        if lock is None and plc.M["M0.7"]:
            lock = t
        motions.extend((t, k) for k in range(1, 6) if plc.Q[f"Q0.{k}"])
    total = sum(c.cv for c in plc.C)
    if fault == "control":
        start = (code + 1) * 1000
        assert motions == [(ms, code + 1) for ms in range(start, start+500, 20)]
        assert alarm is None and lock == 480 and total == plc.C[code].cv == 1
    else:
        assert alarm is not None and lock is None and not motions and not total, (fault, code, bit, level)
    return [fault, code, bit, level, lock, alarm, len(motions), total]


if __name__ == "__main__":
    rows = [run(c) for c in range(5)]
    rows.extend(run(c, "stuck_bit", b, v) for c in range(5) for b in range(3) for v in range(2))
    rows.extend(run(4, f) for f in ("spike_then_frame", "first_scan_changes", "inverse_changes"))
    rows.extend(run(0, f) for f in ("late_stuck_first", "late_stuck_inverse"))
    with (ROOT / "docs/validation/fault_injection.csv").open("w", newline="", encoding="utf8") as out:
        writer = csv.writer(out)
        writer.writerow(["case", "code", "bit", "level", "lock_ms", "alarm_ms", "active_scans", "counts"])
        writer.writerows(rows)
    print("PASS 5 normal frames, 35 faults with no lock, no actuator scan and no count")
