"""The single four-way intersection, built with netconvert.

Each approach has two lanes: lane 0 for through and right turns, lane 1 for left turns.
The four green phases are, in order: NS through/right, NS left, EW through/right, EW left.
"""
import subprocess
from pathlib import Path

import sumo

from traffic.config import PROJECT_ROOT

APPROACHES = ("N", "E", "S", "W")
TURNS = ("right", "through", "left")
ARM_LENGTH_M = 300.0
SPEED_MS = 13.89
YELLOW_S, ALL_RED_S = 3, 2

# Destination of each movement, keyed by the arm the vehicle comes from.
DESTINATION = {
    "N": {"right": "W", "through": "S", "left": "E"},
    "E": {"right": "N", "through": "W", "left": "S"},
    "S": {"right": "E", "through": "N", "left": "W"},
    "W": {"right": "S", "through": "E", "left": "N"},
}
# Signal link index order: approaches N, E, S, W and within each right, through, left.
LINKS = [(a, t) for a in APPROACHES for t in TURNS]
_PHASE_MOVES = [(("N", "S"), ("right", "through")), (("N", "S"), ("left",)),
                (("E", "W"), ("right", "through")), (("E", "W"), ("left",))]
PHASE_LANES = (("N2C_0", "S2C_0"), ("N2C_1", "S2C_1"), ("E2C_0", "W2C_0"), ("E2C_1", "W2C_1"))


def _state(phase: int, colour: str) -> str:
    arms, turns = _PHASE_MOVES[phase]
    return "".join(colour if a in arms and t in turns else "r" for a, t in LINKS)


SIGNAL_STATES = {
    (p, kind): _state(p, colour)
    for p in range(4)
    for kind, colour in (("green", "G"), ("yellow", "y"), ("allred", "r"))
}


def _phase_xml(min_max: str) -> str:
    rows = []
    for p in range(4):
        green = 30 if p % 2 == 0 else 15
        rows.append(f'        <phase duration="{green}" {min_max}state="{SIGNAL_STATES[(p, "green")]}"/>')
        rows.append(f'        <phase duration="{YELLOW_S}" state="{SIGNAL_STATES[(p, "yellow")]}"/>')
        rows.append(f'        <phase duration="{ALL_RED_S}" state="{SIGNAL_STATES[(p, "allred")]}"/>')
    return "\n".join(rows)


def actuated_program(min_green: int, max_green: int) -> str:
    """Additional-file content that defines SUMO's actuated program on the same phases."""
    phases = _phase_xml(f'minDur="{min_green}" maxDur="{max_green}" ')
    return (f'<additional>\n    <tlLogic id="C" type="actuated" programID="actuated" offset="0">\n'
            f"{phases}\n    </tlLogic>\n</additional>\n")


def build_network(out_dir="sim/net") -> Path:
    out = Path(out_dir)
    if not out.is_absolute():
        out = PROJECT_ROOT / out
    out.mkdir(parents=True, exist_ok=True)

    arms = {"N": (0, ARM_LENGTH_M), "E": (ARM_LENGTH_M, 0), "S": (0, -ARM_LENGTH_M), "W": (-ARM_LENGTH_M, 0)}
    nodes = ['    <node id="C" x="0" y="0" type="traffic_light" tl="C"/>']
    nodes += [f'    <node id="{a}" x="{x}" y="{y}" type="priority"/>' for a, (x, y) in arms.items()]
    edges = [
        f'    <edge id="{s}2{t}" from="{s}" to="{t}" numLanes="2" speed="{SPEED_MS}"/>'
        for a in APPROACHES for s, t in ((a, "C"), ("C", a))
    ]
    connections, controlled = [], []
    for index, (arm, turn) in enumerate(LINKS):
        lane = 1 if turn == "left" else 0
        attrs = (f'from="{arm}2C" to="C2{DESTINATION[arm][turn]}" '
                 f'fromLane="{lane}" toLane="{1 if turn == "left" else 0}"')
        connections.append(f"    <connection {attrs}/>")
        controlled.append(f'    <connection {attrs} tl="C" linkIndex="{index}"/>')

    files = {
        "nod": ("nodes", nodes),
        "edg": ("edges", edges),
        "con": ("connections", connections),
        "tll": ("tlLogics", ['    <tlLogic id="C" type="static" programID="0" offset="0">', _phase_xml(""),
                             "    </tlLogic>", *controlled]),
    }
    for suffix, (root, lines) in files.items():
        body = "\n".join(lines)
        (out / f"intersection.{suffix}.xml").write_text(f"<{root}>\n{body}\n</{root}>\n", encoding="utf-8")

    net = out / "intersection.net.xml"
    netconvert = Path(sumo.SUMO_HOME) / "bin" / "netconvert"
    subprocess.run(
        [str(netconvert), "--node-files", str(out / "intersection.nod.xml"),
         "--edge-files", str(out / "intersection.edg.xml"),
         "--connection-files", str(out / "intersection.con.xml"),
         "--tllogic-files", str(out / "intersection.tll.xml"),
         "--tls.guess", "false", "--no-turnarounds", "true", "--output-file", str(net)],
        check=True, capture_output=True, text=True,
    )
    return net
