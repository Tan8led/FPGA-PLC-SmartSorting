"""Build the four ST20 programs. Import each AWL as a separate program block."""

from pathlib import Path
import re
import sys

TWIN = "--twin" in sys.argv
FLEET = 5 if TWIN else 3

BASE = Path(__file__).resolve().parents[1] / "plc"
D = BASE / ("twin" if TWIN else "factory")
D.mkdir(exist_ok=True)
nets = []
symbols = []


def sym(name, addr, desc):
    symbols.append(f"{name}\t{addr}\t{desc}")
    return addr


def add(title, *ops):
    nets.append("// " + title + "\n" + "\n".join(ops) + "\n")


def save(name, title):
    text = "ORGANIZATION_BLOCK MAIN:OB1\nTITLE=" + title + "\nBEGIN\n"
    text += (
        "".join(f"Network {i}\n{n}" for i, n in enumerate(nets, 1))
        + "END_ORGANIZATION_BLOCK\n"
    )
    # No overlapping M/V bit, byte and word operands within a single CPU.
    occupied = {}
    for row in symbols:
        addr = row.split("\t")[1]
        m = re.fullmatch(r"[MV]([BWD]?)(\d+)(?:\.(\d))?", addr)
        if m:
            first = 8 * int(m[2]) + int(m[3] or 0)
            for bit in range(first, first + {"": 1, "B": 8, "W": 16, "D": 32}[m[1]]):
                key = (addr[0], bit)
                assert key not in occupied, (name, addr, occupied.get(key))
                occupied[key] = addr
    coils = re.findall(r"^= ([MQ]\d+\.\d)$", text, re.MULTILINE)
    assert len(coils) == len(set(coils)), (name, "duplicate output coil")
    (D / (name + ".awl")).write_text(text, "ascii")
    (D / (name + ".tsv")).write_text("\n".join(symbols) + "\n", "utf8")
    print(name, len(nets), len(symbols))
    nets.clear()
    symbols.clear()


src = (BASE / "line_st20.awl").read_text("ascii")
nets.extend(re.split(r"Network \d+\n", src.split("END_ORGANIZATION_BLOCK")[0])[1:])
assert len(nets) == 274
symbols.extend((BASE / "line_symbols.tsv").read_text("utf8").splitlines())
for i in range(5):
    sym(f"SPARE_{i + 1}", f"V24.{i}", f"S{i + 1} Spare bin present")
    n = 204 + i * 6
    assert f"LD C{i}\nA M3.5" in nets[n]
    nets[n] = (
        f"// Transfer to confirmed empty box {i + 1}\nLD V25.1\nA M0.5\nAN V13.1\nO M3.5\nA C{i}\nA V24.{i}\nAN I0.2\n= M5.{i + 1}\n"
    )
    nets[n + 4] = nets[n + 4].replace("O M3.5", f"O M3.5\nO M5.{i + 1}")
nets[236] = nets[236].replace("AN M14.0", "AN M14.0\nAN V25.1")
nets[261] = nets[261].replace("LD Q0.0", "LD Q0.0\nAN V25.0")
for i, k in enumerate(["BLOCKED", "AUTO_AB", "ADAPT", "STARVED", "BUSY", "SURGE"]):
    sym(
        "FLOW_" + k,
        f"V25.{i}",
        ["Logistics interlock", "Auto bin change", "Adaptive speed", "Severe congestion", "Moderate backlog", "Upstream backlog"][i],
    )
sym("SPEED_REF", "VW112", "Manual speed")
sym("SPEED_CMD", "VW114", "Closed-loop setpoint")
add("Manual speed setpoint", "LD SM0.0", "MOVW VW112, VW114")
for desc, val, op in [
    ("Normal", 100, None),
    ("Surge", 150, 5),
    ("Backlog", 80, 4),
    ("Severe", 50, 3),
    ("Drain", 50, 0),
]:
    ops = ["LD V25.2"]
    if op is not None:
        ops.append(f"A V25.{op}")
    add(desc + " conveyor setpoint", *ops, f"MOVW +{val}, VW114")


def ports(master, base=34, grant=8):
    # One addressed request per vehicle. Link bits are supplied by the bus model.
    for i in range(FLEET):
        sym(f"REQ_{i + 1}", f"V{base}.{i}", "Transfer request")
        sym(f"OK_{i + 1}", f"V{base + 1}.{i}", "Source verified or destination free")
        sym(f"GRANT_{i + 1}", f"M{grant}.{i}", "Transfer acknowledgment")
        add(
            f"Permit transfer for vehicle {i + 1}",
            master,
            f"A V{base}.{i}",
            f"A V{base + 1}.{i}",
            f"= M{grant}.{i}",
        )


ports("LDN I0.2\nAN V25.0", 26, 18)
save("cell1", "Vision and buffer control")


def common():
    sym("AUTO_OK", "I0.0", "Run permit")
    sym("ESTOP", "I0.1", "E-Stop")
    sym("LINK_OK", "I0.2", "Link healthy")
    sym("ENABLE", "M0.0", "Cell enabled")
    add("Local master enable", "LD I0.0", "AN I0.1", "A I0.2", "= M0.0")
    sym("LINK_ALM", "Q0.7", "Link down")
    add("Link supervision", "LDN I0.2", "= Q0.7")


common()
for i in range(FLEET):
    for j, k in enumerate(
        ["MOVE", "PATH", "FAULT", "DOCK", "LOAD", "POWER", "PLUG", "READY"]
    ):
        sym(
            f"A{i + 1}_{k}",
            f"V{30 + i}.{j}",
            [
                "Drive request",
                "Route reserved",
                "AGV fault",
                "at station",
                "Load request",
                "Battery sufficient",
                "Charge request",
                "Target ready",
            ][j],
        )
    drive = f"Q0.{i}" if i < 3 else f"M3.{i}"
    lift = f"Q0.{3 + i}" if i < 3 else f"M4.{i}"
    sym(f"RUN_{i + 1}", drive, "Drive permit")
    sym(f"LIFT_{i + 1}", lift, "Transfer permit")
    sym(f"CHARGE_{i + 1}", f"M1.{i}", "Charge permit")
    sym(f"WAIT_{i + 1}", f"M2.{i}", "Blocked")
    b = f"V{30 + i}."
    add(
        f"Vehicle {i + 1} traction requires exclusive path",
        "LD M0.0",
        f"A {b}0",
        f"A {b}1",
        f"AN {b}2",
        f"AN {b}3",
        f"A {b}5",
        f"= {drive}",
    )
    add(
        f"Vehicle {i + 1} docked transfer only",
        "LD M0.0",
        f"A {b}3",
        f"A {b}4",
        f"AN {b}2",
        f"A {b}7",
        f"AN {drive}",
        f"= {lift}",
    )
    add(
        f"Vehicle {i + 1} recharge",
        "LD M0.0",
        f"A {b}3",
        f"A {b}6",
        f"AN {b}2",
        f"AN {b}4",
        f"= M1.{i}",
    )
    add(
        f"Vehicle {i + 1} waits for path",
        "LD M0.0",
        f"A {b}0",
        f"AN {b}1",
        f"AN {b}2",
        f"= M2.{i}",
    )
sym("TRAFFIC", "Q0.6", "Waiting for route")
add(
    "Any route blocked",
    "LD M2.0",
    "O M2.1",
    "O M2.2",
    *(["O M2.3", "O M2.4"] if TWIN else []),
    "= Q0.6",
)
save("cell2", "AGV interlocks")
common()
steps = ["SEEK_PICK", "FORK_IN", "RETRACT", "SEEK_PUT", "FORK_OUT", "HOME"]
for j, k in enumerate(
    ["JOB", "XY_OK", "Z_OUT", "Z_HOME", "LOADED", "FREE", "FAULT", "SOURCE"]
):
    sym(
        k,
        f"V30.{j}",
        [
            "Job request",
            "Travel and lift in position",
            "Fork extended",
            "Fork home",
            "Load present",
            "Destination free",
            "Drive fault",
            "Source ready",
        ][j],
    )
for i, k in enumerate(steps):
    sym(
        k,
        f"M1.{i}",
        ["Travel to pickup", "Extend to pick", "Retract loaded", "Travel to drop-off", "Extend to place", "Retract empty"][i],
    )
for i, k in enumerate(["XY_GO", "Z_PLUS", "Z_MINUS", "PICK", "PUT", "DONE", "TRIP"]):
    sym(k, f"Q0.{i}", ["Position", "Extend fork", "Retract fork", "Pick", "Place", "Completion pulse", "Fault"][i])
sym("MOTION", "M0.1", "Motion enabled")
sym("CYCLE", "M0.2", "Job in progress")
add(
    "Position switch contradiction or fault", "LD V30.2", "A V30.3", "O V30.6", "= Q0.6"
)
add("Motion permissive", "LD M0.0", "AN Q0.6", "= M0.1")
add("Initialize sequence", "LD SM0.1", "R M1.0, 6")
add(
    "Finish after empty fork is home",
    "LD M0.1",
    "A M1.5",
    "A V30.3",
    "AN V30.4",
    "= Q0.5",
)
add("Release job", "LD Q0.5", "R M1.5, 1")
for i, conds in reversed(
    list(
        enumerate(
            [
                ["A V30.1", "A V30.3", "A V30.7"],
                ["A V30.2", "A V30.4"],
                ["A V30.3", "A V30.4"],
                ["A V30.1", "A V30.3", "A V30.5"],
                ["A V30.2", "AN V30.4"],
            ]
        )
    )
):
    add("Advance from " + steps[i], "LD M0.1", f"A M1.{i}", *conds, f"S M1.{i + 1}, 1")
    add("End " + steps[i], f"LD M1.{i + 1}", f"R M1.{i}, 1")
add("Any step in progress", "LD M1.0", *(f"O M1.{i}" for i in range(1, 6)), "= M0.2")
add(
    "Accept new task only at idle",
    "LD M0.1",
    "AN M0.2",
    "AN Q0.5",
    "A V30.0",
    "A V30.3",
    "AN V30.4",
    "A V30.7",
    "S M1.0, 1",
)
add(
    "No XY motion while fork extended",
    "LD M1.0",
    "O M1.3",
    "A V30.3",
    "A M0.1",
    "AN V30.1",
    "= Q0.0",
)
add(
    "Extend fork only in position",
    "LD M1.1",
    "O M1.4",
    "A M0.1",
    "A V30.1",
    "AN V30.2",
    "= Q0.1",
)
add("Withdraw", "LD M1.2", "O M1.5", "A M0.1", "AN V30.3", "= Q0.2")
add("Collect cargo", "LD M1.1", "A V30.2", "A V30.7", "A M0.1", "AN V30.4", "= Q0.3")
add("Deposit cargo", "LD M1.4", "A V30.2", "A V30.5", "A M0.1", "A V30.4", "= Q0.4")
ports("LD M0.1")
crane_nets, crane_syms = nets.copy(), symbols.copy()
save("cell3", "Stacker crane sequence")
common()
for i in range(2):
    b = f"V{30 + i}."
    for j, k in enumerate(["DOCK", "BOX", "MATCH", "AT_END", "FULL", "RESERVED"]):
        sym(
            f"D{i + 1}_{k}",
            b + str(j),
            ["Truck docked", "Box on conveyor", "Load verified", "End photoeye", "Load complete", "Reserved"][j],
        )
    for j, k in enumerate(["BELT", "LOAD", "DEPART"]):
        sym(f"D{i + 1}_{k}", f"Q0.{3 * i + j}", ["Conveying", "Loading", "Depart"][j])
    add(
        f"Dock {i + 1} belt",
        "LD M0.0",
        f"A {b}0",
        f"A {b}1",
        f"A {b}2",
        f"AN {b}3",
        f"AN {b}4",
        f"A {b}5",
        f"= Q0.{3 * i}",
    )
    add(
        f"Dock {i + 1} transfer",
        "LD M0.0",
        f"A {b}0",
        f"A {b}1",
        f"A {b}2",
        f"A {b}3",
        f"AN {b}4",
        f"A {b}5",
        f"= Q0.{3 * i + 1}",
    )
    add(
        f"Dock {i + 1} leave",
        "LD M0.0",
        f"A {b}0",
        f"A {b}4",
        f"AN {b}1",
        f"AN {b}5",
        f"= Q0.{3 * i + 2}",
    )
    sym(f"BAD_{i + 1}", f"M1.{i}", "Wrong load inhibited")
    add(f"Dock {i + 1} mismatch", f"LD {b}1", f"AN {b}2", f"= M1.{i}")
sym("MISMATCH", "Q0.6", "Load mismatch")
add("Mismatch", "LD M1.0", "O M1.1", "= Q0.6")
ports("LD M0.0")
save("cell4", "Shipping and dispatch")

if TWIN:
    nets.extend(crane_nets)
    symbols.extend(crane_syms)
    for j, (name, desc) in enumerate(
        [
            ("LOW", "Raw stock below 30 boxes"),
            ("CRITICAL", "Raw stock below 10 boxes"),
            ("SUPPLY", "Supply truck docked"),
            ("SPACE", "Unloading bay clear"),
            ("ORDERED", "Supply in transit"),
            ("MATERIAL", "Raw stock available"),
            ("DEMAND", "Hopper demand"),
        ]
    ):
        sym(name, f"V36.{j}", desc)
    for j, (name, desc, *conds) in enumerate(
        [
            ("CALL_TRUCK", "Request supply", "A V36.0", "AN V36.4"),
            ("UNLOAD", "Unload permit", "A V36.2", "A V36.3"),
            ("LOW_ALARM", "Low stock warning", "A V36.1"),
            ("EXTRACT", "Retrieval permit", "A V36.5", "A V36.6"),
        ]
    ):
        sym(name, f"M3.{j}", desc)
        add(name, "LD M0.1", *conds, f"= M3.{j}")
    save("cell5", "Raw storage and replenishment")
    common()
    for j, (k, desc) in enumerate(
        [
            ("PRESENT", "Tote in position"),
            ("GRIP_OK", "Clamped"),
            ("UP_OK", "Lift raised"),
            ("TILT_OK", "Tilt limit"),
            ("EMPTIED", "Discharged"),
            ("HOME_OK", "Lift lowered"),
            ("HOPPER", "Hopper occupied"),
            ("READY", "Camera ready"),
        ]
    ):
        sym(k, f"V30.{j}", desc)
    for j, (k, desc) in enumerate(
        [
            ("TIP_HOME", "Upright"),
            ("FAULT", "Feeder fault"),
            ("CAN_DUMP", "Hopper capacity available"),
            ("GRIP_OPEN", "Clamp released"),
        ]
    ):
        sym(k, f"V31.{j}", desc)
    sym("MOTION", "M0.1", "Interlocks satisfied")
    add("Machine guard", "LD M0.0", "AN V31.1", "= M0.1")
    for i, (name, desc, ops) in enumerate(
        [
            ("CLAMP", "Clamp", ["LDN V30.4", "ON V30.5", "A V30.0"]),
            ("LIFT", "Raise", ["LD V30.1", "AN V30.2", "AN V30.4", "A V30.0"]),
            ("TIP", "Tilt", ["LD V30.2", "A V30.1", "AN V30.3", "AN V30.4", "A V31.2"]),
            ("UPRIGHT", "Return upright", ["LD V30.4", "AN V31.0", "A V30.1"]),
            ("LOWER", "Lower", ["LD V30.4", "A V31.0", "AN V30.5", "A V30.1"]),
            (
                "RECYCLE",
                "Recover empty tote",
                ["LD V30.0", "A V30.4", "A V30.5", "A V31.0", "A V31.3"],
            ),
            ("SINGLE", "Singulate", ["LD V30.6", "A V30.7"]),
        ]
    ):
        sym(name, f"Q0.{i}", desc)
        add(name, *ops, "A M0.1", f"= Q0.{i}")
    sym("DUMP", "M3.0", "Discharge to hopper")
    add(
        "Release batch",
        "LD M0.1",
        "A V30.0",
        "A V30.1",
        "A V30.2",
        "A V30.3",
        "A V31.2",
        "AN V30.4",
        "= M3.0",
    )
    ports("LD M0.1")
    save("cell6", "Container tipper and metering gate")
