import pytest
import sumolib

from traffic.network import APPROACHES, PHASE_LANES, SIGNAL_STATES, build_network


@pytest.mark.sumo
def test_network_has_left_lanes_and_four_greens(tmp_path):
    net = sumolib.net.readNet(str(build_network(tmp_path)), withPrograms=True)
    assert len(net.getNode("C").getIncoming()) == 4
    assert all(len(e.getLanes()) == 2 for e in net.getNode("C").getIncoming())
    greens = [p for p in net.getTLS("C").getPrograms()["0"].getPhases() if "G" in p.state and "y" not in p.state]
    assert [p.state for p in greens] == [SIGNAL_STATES[(i, "green")] for i in range(4)]


@pytest.mark.sumo
def test_each_green_serves_exactly_its_two_lanes(tmp_path):
    net = sumolib.net.readNet(str(build_network(tmp_path)))
    links = net.getTLS("C").getLinks()      # index -> [(from lane, to lane, index)]
    for phase in range(4):
        state = SIGNAL_STATES[(phase, "green")]
        lanes = {links[i][0][0].getID() for i, c in enumerate(state) if c == "G"}
        assert lanes == set(PHASE_LANES[phase])
    directions = {}
    for conns in links.values():
        from_lane, to_lane, _ = conns[0]
        conn = from_lane.getEdge().getOutgoing()[to_lane.getEdge()]
        directions.setdefault(from_lane.getIndex(), set()).update(c.getDirection() for c in conn)
    assert directions == {0: {"r", "s"}, 1: {"l"}}
    assert len(APPROACHES) == 4


def test_yellow_and_allred_states():
    for phase in range(4):
        green, yellow = SIGNAL_STATES[(phase, "green")], SIGNAL_STATES[(phase, "yellow")]
        assert yellow == green.replace("G", "y")
        assert set(SIGNAL_STATES[(phase, "allred")]) == {"r"}
