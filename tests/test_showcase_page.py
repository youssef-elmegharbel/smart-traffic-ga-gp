import json
import re

import traffic  # noqa: F401  (must come before pandas)

from traffic.showcase.page import build_page, pack, unpack

DATA = {"live": False, "note": "</script><script>alert(1)</script>", "recordings": []}


def test_a_recording_survives_packing():
    value = {"scenario": "A", "frames": [{"t": 0, "c": [1, -20, 30, 90, 0], "d": None}]}
    assert unpack(pack(value)) == value
    assert len(pack({"x": [0] * 10_000})) < 500


def test_the_page_is_one_file_with_nothing_external():
    page = build_page(DATA)
    assert page.startswith("<!doctype html>")
    assert not re.search(r"""(src|href)\s*=\s*["'](?!#)""", page)
    assert not re.search(r"https?://(?!www\.w3\.org)", page)
    assert "{{" not in page.split('id="data"')[0]


def test_data_is_embedded_without_being_able_to_end_its_script_tag():
    page = build_page(DATA)
    block = re.search(r'<script type="application/json" id="data">(.*?)</script>', page, re.S).group(1)
    assert json.loads(block) == DATA
    assert "<script>alert(1)" not in page


def test_a_page_without_recordings_still_builds():
    assert 'id="data"' in build_page(DATA | {"live": True})
