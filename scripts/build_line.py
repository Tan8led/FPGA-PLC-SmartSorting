"""Expand the verified ST20 receiver and jog networks into a six-slot LAD-compatible MAIN."""

import re
from pathlib import Path

PLC = Path(__file__).resolve().parents[1] / "plc"
src = (PLC / "smart_sorting_st20.awl").read_text("ascii")
base = re.split(r"Network \d+\n", src.split("END_ORGANIZATION_BLOCK")[0])
nets = []


def add(title, *ops):
    nets.append("// " + title + "\n" + "\n".join(ops) + "\n")


def take(i, *edits):
    body = base[i]
    for a, b in edits:
        assert a in body, a
        body = body.replace(a, b)
    nets.append(body)


def group(op, kw, addresses):
    return "\n".join((op if i == 0 else kw) + " " + a for i, a in enumerate(addresses))


lanes = range(5)
slots = range(6)


def bits(b, ids=lanes):
    return [f"M{b}.{i}" for i in ids]


for i in range(1, 63):
    if i in (25, 29):
        # Require a transition within the last nominal half period. During purge
        # this excludes a stale C5 qualification left over from before the trip.
        take(
            i,
            (
                "A C5\n",
                "A C5\nAW< T43, +5\nAN I0.1\n"
                + "".join(f"A V23.{j}\nAN V22.{j}\n" for j in lanes),
            ),
        )
    elif i == 31:
        take(i, ("LD M0.1", "LD M14.0\nO M0.1"))
    elif i == 32:
        take(i, ("LD M0.1", "LDN M14.1\nO M0.1"))
    elif i == 33:
        take(i, ("O M0.1", "O M0.1\nO M14.0"))
    elif i == 35:
        take(i, ("Travel clock", "Receiver clock"))
    else:
        take(i)

add("Cold start - clear slot and actuator flags", "LD SM0.1", "R M10.0, 80")
for x, v in [(90, 50), (92, 10), (32, 950)]:
    add(f"Initialize VW{x}", "LD SM0.1", f"MOVW +{v}, VW{x}")
add(
    "All home and none extended",
    *(f"A V23.{i}" if i else "LD V23.0" for i in lanes),
    *(f"AN V22.{i}" for i in lanes),
    "= M14.5",
)
# A rejected sample must not change pitch, receiver or any occupied slot.
encoder_ok = ("AW>= VW20, +0", "AW< VW20, +31")
add("Encoder below range", "LD M4.0", "AW< VW20, +0", "S M3.6, 1")
add("Encoder above 3 mm per 20 ms", "LD M4.0", "AW>= VW20, +31", "S M3.6, 1")
add(
    "Motor command without displacement 600 ms",
    "LD Q0.0",
    "AN V13.1",
    "AW= VW20, +0",
    "TON T45, +6",
)
add("Conveyor blocked", "LD T45", "S M3.6, 1")
add(
    "Accumulate minimum entry pitch 95 mm",
    "LD M4.0",
    "AW< VW32, +950",
    *encoder_ok,
    "+I VW20, VW32",
)
add("Reset pitch on admission", "LD M3.2", "A M4.0", "MOVW +0, VW32")
add("Clear pitch after physical clearance", "LD M3.5", "MOVW +950, VW32")
add("Initialize receiver position", "LD M3.2", "MOVW +0, VW30")
add(
    "Follow work during reception",
    "LD M0.1",
    "AN M3.2",
    "AN M0.7",
    "O M7.2",
    "AN M3.2",
    *encoder_ok,
    "+I VW20, VW30",
)
add(
    "Missed recognition deadline - stop before first station",
    "LD M0.1",
    "AN M0.7",
    "AW>= VW30, +950",
    "S M3.6, 1",
)
for i in lanes:
    add(
        f"Lane {i + 1} target in 0.1 mm",
        "LD M7.2",
        f"AB= VB10, {i}",
        f"MOVW +{1000 * (i + 1)}, VW34",
    )
    add(
        f"Lane {i + 1} reserve one place",
        "LD M7.2",
        f"AB= VB10, {i}",
        f"+I +1, VW{100 + i * 2}",
    )
add("Unallocated frame", "LD M7.2", "= M14.2")
for i in slots:
    occ, choice = f"M12.{i}", f"M10.{i}"
    add(
        f"Slot {i + 1} encoder delta",
        f"LD {occ}",
        "A M4.0",
        *encoder_ok,
        f"+I VW20, VW{50 + 2 * i}",
    )
    add(f"Slot {i + 1} first free", "LD M14.2", f"AN {occ}", f"= {choice}")
    for title, op in [
        ("lane", f"MOVB VB10, VB{40 + i}"),
        ("travel", f"MOVW VW30, VW{50 + 2 * i}"),
        ("target", f"MOVW VW34, VW{70 + 2 * i}"),
        ("occupy", f"S {occ}, 1"),
        ("accept", "R M14.2, 1"),
    ]:
        add(f"Slot {i + 1} {title}", f"LD {choice}", op)
add("Fail closed on queue overflow", "LD M14.2", "S M3.6, 1")
for i in slots:
    hit = f"M13.{i}"
    add(
        f"Slot {i + 1} at target",
        f"LD M12.{i}",
        "A M4.0",
        "AN V13.1",
        "AN M3.6",
        "A M14.5",
        f"AW>= VW{50 + 2 * i}, VW{70 + 2 * i}",
        f"= {hit}",
    )
    for j in lanes:
        add(
            f"Slot {i + 1} dispatch station {j + 1}",
            f"LD {hit}",
            f"AB= VB{40 + i}, {j}",
            f"S M1.{j}, 1",
        )
    add(f"Slot {i + 1} released to actuator", f"LD {hit}", f"R M12.{i}, 1")
for i in lanes:
    ext, home, cmd = f"V22.{i}", f"V23.{i}", f"Q0.{i + 1}"
    add(f"Station {i + 1} impossible switches", f"LD {home}", f"A {ext}", "S M3.6, 1")
    add(
        f"Station {i + 1} advance limit", f"LD {cmd}", f"AN {ext}", f"TON T{46 + i}, +6"
    )
    add(f"Station {i + 1} home limit", f"LDN {cmd}", f"AN {home}", f"TON T{51 + i}, +6")
    add(
        f"Station {i + 1} cylinder timeout",
        f"LD T{46 + i}",
        f"O T{51 + i}",
        "S M3.6, 1",
    )
    add(
        f"Station {i + 1} begin return",
        f"LD M1.{i}",
        f"A {cmd}",
        f"A {ext}",
        f"S M11.{i}, 1",
    )
    add(f"Station {i + 1} remove coil", f"LD M11.{i}", f"R M1.{i}, 1")
take(63)
for i in lanes:
    take(64 + i * 2)
    add(
        f"Station {i + 1} confirmed home after advance",
        f"LD M11.{i}",
        f"A V23.{i}",
        f"AN V22.{i}",
        "A M4.2",
        f"= M15.{i}",
    )
    add(
        f"Station {i + 1} count completion",
        f"LD M15.{i}",
        f"LD M5.{i + 1}",
        f"CTU C{i}, VW{90 if i < 4 else 92}",
    )
    add(f"Station {i + 1} clear return", f"LD M15.{i}", f"R M11.{i}, 1")
    add(
        f"Station {i + 1} reconcile reservations",
        "LD SM0.1",
        "O M3.5",
        f"MOVW C{i}, VW{100 + 2 * i}",
    )
    add(
        f"Station {i + 1} no more capacity",
        "LD SM0.0",
        f"AW>= VW{100 + 2 * i}, VW{90 if i < 4 else 92}",
        f"= M16.{i}",
    )
add("Cylinder cycles pending", group("LD", "O", bits(1) + bits(11)), "= M14.3")
add(
    "Tracking or returning",
    group("LD", "O", ["M0.1", "M14.3"] + bits(12, slots)),
    "= M14.0",
)
add(
    "Full - drain every reserved item before alarm",
    group("LD", "O", [f"C{i}" for i in lanes]),
    "AN M14.0",
    "= M0.4",
)
# On a quality hold drain occupied slots before tripping. Never mask other trips.
take(75, ("LD I0.2", "LD M17.0\nAN M14.0\nAN M3.5\nO I0.2"))
for i in range(76, 78):
    take(i)
take(78, ("LD I1.2\n", "LD I1.2\nAN I0.4\n"))
add(
    "End receive guard after second falling edge",
    "LD M0.7",
    "AW>= T37, +6",
    "ON M0.5",
    "R M0.1, 1",
)
for i in range(80, 85):
    take(i)
add("Discard in-flight slots on shutdown", "LDN M0.5", "R M12.0, 6")
add("Abort extension on shutdown", "LDN M0.5", "R M1.0, 5")
add("Abort retraction on shutdown", "LDN M0.5", "R M11.0, 5")
add("Free slot remains", group("LDN", "ON", bits(12, slots)), "= M14.4")
add("Capacity held back for reservations", group("LD", "O", bits(16)), "= M14.6")
for i in range(90, 93):
    take(i)
# Check all-home only on the start branch: holding the button may keep
# the commanded cylinder extended, never start a second during return.
for i in range(93, 98):
    take(i, ("LD M3.4\n", "LD M3.4\nA M14.5\n"))
add(
    "Belt dwell until all actuators home",
    "LD M0.5",
    "A M14.5",
    "AN M14.3",
    "AN V13.1",
    "= Q0.0",
)
add(
    "Permit new part when pitch and capacity allow",
    "LD Q0.0",
    "A M14.4",
    "AN M14.6",
    "AN M17.0",
    "AN M0.1",
    "AN I0.4",
    "AN I1.0",
    "A C5",
    "AW>= VW32, +950",
    "AW< T37, +1",
    "= M14.1",
)
for i in range(99, 106):
    take(i)
# Count at the validated receive edge, not on out-of-order cylinder returns.
# Keep a two-item streak through ordinary bin changes. An acknowledgement
# clears a latched quality incident only after the normal purge handshake.
add(
    "QC clear streak on initialization, disable or quality acknowledgement",
    "LD M17.0",
    "A M3.5",
    "O SM0.1",
    "ON V13.2",
    "MOVW +0, VW110",
)
add("QC release only by interlocked acknowledgement", "LD M3.5", "R M17.0, 1")
add("QC accepted product breaks the streak", "LD M7.2", "AB< VB10, 4", "MOVW +0, VW110")
add(
    "QC count one validated review per frame",
    "LD V13.2",
    "A M7.2",
    "AB= VB10, 4",
    "AW< VW110, +3",
    "+I +1, VW110",
)
add(
    "QC three consecutive reviews inhibit feed and request controlled drain",
    "LD V13.2",
    "AW>= VW110, +3",
    "S M17.0, 1",
)
out = "ORGANIZATION_BLOCK MAIN:OB1\nTITLE=ST20 encoder sorter\nBEGIN\n"
out += (
    "".join(f"Network {i}\n{b}" for i, b in enumerate(nets, 1))
    + "END_ORGANIZATION_BLOCK\n"
)
(PLC / "line_st20.awl").write_text(out, "ascii")
print("Networks", len(nets))
rows = (PLC / "ST20_symbols.tsv").read_text("utf8").strip().splitlines()
extra = []


def sym(n, a, c):
    extra.append(f"{n}\t{a}\t{c}")


for name, addr, note in [
    ("BELT_PAUSE", "V13.1", "Pause"),
    ("ENC_DELTA", "VW20", "Distance per scan 0.1 mm"),
    ("RX_DIST", "VW30", "Distance during reception"),
    ("ENTRY_PITCH", "VW32", "Infeed spacing"),
    ("RX_DEST", "VW34", "Target position"),
    ("BIN_PV", "VW90", "Product capacity"),
    ("REVIEW_PV", "VW92", "Inspection capacity"),
    ("STALL", "T45", "Jam 600 ms"),
]:
    sym(name, addr, note)
for i, name in enumerate(
    ["LINE_BUSY", "FEED_OK", "NO_SLOT", "CYCLING", "SPACE_OK", "ALL_HOME", "CAP_HOLD"]
):
    sym(
        name,
        f"M14.{i}",
        [
            "Parts in transit",
            "Feed permit",
            "unassigned",
            "Cylinder busy",
            "Free slot",
            "All retracted",
            "Capacity reserved",
        ][i],
    )
for i in lanes:
    for name, addr, note in [
        ("OUT", f"V22.{i}", "Extended"),
        ("HOME", f"V23.{i}", "Home"),
        ("RETURN", f"M11.{i}", "Retracting"),
        ("DONE", f"M15.{i}", "Completion edge"),
        ("LIMIT", f"M16.{i}", "Fully reserved"),
        ("BOOK", f"VW{100 + 2 * i}", "Committed count"),
        ("EXT_TO", f"T{46 + i}", "Extension timeout"),
        ("RET_TO", f"T{51 + i}", "Retraction timeout"),
    ]:
        sym(f"{name}_{i + 1}", addr, f"S{i + 1} {note}")
for i in slots:
    for name, addr, note in [
        ("ALLOC", f"M10.{i}", "assignment"),
        ("USED", f"M12.{i}", "occupied"),
        ("HIT", f"M13.{i}", "at station"),
        ("LANE", f"VB{40 + i}", "station code"),
        ("POS", f"VW{50 + 2 * i}", "Position"),
        ("DEST", f"VW{70 + 2 * i}", "Target"),
    ]:
        sym(f"{name}_{i + 1}", addr, f"Slot {i + 1} {note}")
sym("QC_ENABLE", "V13.2", "Inspection interlock enable")
sym("QC_HOLD", "M17.0", "Inhibit feed and drain")
sym("QC_RUN", "VW110", "Consecutive inspections")
rows = [
    r.replace("Tracking 6 s, Validation deadline 0.8 s", "Receive timer, limit 0.8 s")
    .replace("One part in transit", "Receiving frame")
    .replace(" PV 50", " count, preset VW90")
    .replace(" PV 10", " count, preset VW92")
    for r in rows
]
(PLC / "line_symbols.tsv").write_text("\n".join(rows + extra) + "\n", "utf8")
