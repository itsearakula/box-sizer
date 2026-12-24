"""The browser calculator must match the Python engine."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

from box_sizer.data import load
from box_sizer.engine import Scenario, Sizer

ROOT = Path(__file__).resolve().parents[1]

SCENARIOS = [
    dict(users=25, workload="dataroom"),
    dict(users=50, workload="finance-analyst"),
    dict(users=10, workload="chat"),
    dict(users=100, workload="long-context", max_ttft_s=60),
    dict(users=30, workload="doc-qa", context=16000),
    dict(users=25, workload="dataroom", model="gpt-oss-120b"),
    dict(users=25, workload="chat", model="qwen-27b-dense", bits=8),
    dict(users=25, workload="dataroom", model="deepseek-v4.1-flash", bits=2),
    dict(users=40, workload="finance-analyst", peak_fraction=0.25, min_decode_tps=15),
    dict(users=25, workload="chat", api_inr_per_m_in=50, api_inr_per_m_out=150),
]


def test_web_data_matches_yaml():
    web = json.loads((ROOT / "docs" / "data.json").read_text())
    assert web == json.loads(json.dumps(load()))


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_web_engine_matches_python():
    p = subprocess.run(["node", str(ROOT / "tests" / "web_runner.js")], input=json.dumps(SCENARIOS),
                       capture_output=True, text=True, check=True)
    js = json.loads(p.stdout)
    s = Sizer()
    for sc, js_rows in zip(SCENARIOS, js):
        py_rows = s.rank(Scenario(**sc))
        assert [r["id"] for r in py_rows] == [r["id"] for r in js_rows], sc
        for a, b in zip(py_rows, js_rows):
            assert a["seats"] == b["seats"], (sc, a["id"])
            assert a["fits"] == b["fits"]
            assert a["boxes_needed"] == b["boxes_needed"]
            assert a["concurrency"] == pytest.approx(b["concurrency"], abs=0.011)
            if a["cost_per_seat_inr"] is None:
                assert b["cost_per_seat_inr"] is None
            else:
                assert a["cost_per_seat_inr"] == pytest.approx(b["cost_per_seat_inr"])
            assert a["api_per_seat_inr"] == pytest.approx(b["api_per_seat_inr"])
