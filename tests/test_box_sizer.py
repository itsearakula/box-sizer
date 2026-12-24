import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from box_sizer.data import labelled_values, load, validate
from box_sizer.engine import Scenario, Sizer

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def s():
    return Sizer()


# ---------- data validation ----------
def test_every_number_has_status_source_date():
    assert validate(load()) == []


def test_labelled_values_exist():
    assert len(labelled_values(load())) > 80


def test_sourced_values_have_urls_mostly():
    vals = labelled_values(load())
    sourced = [n for _, n in vals if n["status"] == "sourced"]
    with_url = [n for n in sourced if n.get("url")]
    assert len(with_url) / len(sourced) > 0.8


def test_packaged_data_matches_repo_data():
    for f in (ROOT / "data").glob("*.yaml"):
        assert (ROOT / "src" / "box_sizer" / "data" / f.name).read_text() == f.read_text()


def test_hardware_ids_unique_and_prices_present():
    hw = load()["hardware"]["hardware"]
    ids = [h["id"] for h in hw]
    assert len(ids) == len(set(ids))
    for h in hw:
        assert h["memory_gb"]["value"] > 0
        assert h["bandwidth_gbs"]["value"] > 0


# ---------- memory math ----------
def test_usable_fraction_from_sourced_192gb_box(s):
    assert s.usable_fraction() == pytest.approx(144 / 192)


def test_kv_anchor_formula(s):
    assert s.kv_bytes_per_token() == pytest.approx((128 * 0.75 - 22) * 1e9 / (6 * 64000))


def test_weights_scaling(s):
    assert s.weights_gb("qwen-35b-a3b", 4) == 22
    assert s.weights_gb("qwen-35b-a3b", 8) == pytest.approx(38.5)
    assert s.weights_gb("deepseek-v4.1-flash", 2) == pytest.approx(190.75)


def test_model_too_big_does_not_fit(s):
    r = s.size_box("dgx-spark", Scenario(model="deepseek-v4.1-flash", bits=4, workload="chat"))
    assert not r["fits"] and r["seats"] == 0


def test_linked_units_fit_big_model(s):
    # 2x H200 = 282 GB holds DeepSeek 4-bit (~381 GB)? No. 2-bit (~191 GB) yes.
    r = s.size_box("h200x2-server", Scenario(model="deepseek-v4.1-flash", bits=2, workload="chat"))
    assert r["fits"]


def test_smaller_memory_caps_long_context_more(s):
    a = s.size_box("l40s-server", Scenario(workload="dataroom"))["tasks"][0]["memory_cap"]
    b = s.size_box("mac-studio-m5-ultra", Scenario(workload="dataroom"))["tasks"][0]["memory_cap"]
    assert a < b


def test_longer_context_lowers_memory_cap(s):
    a = s.size_box("dgx-spark", Scenario(workload="chat", context=2000))["tasks"][0]["memory_cap"]
    b = s.size_box("dgx-spark", Scenario(workload="chat", context=64000))["tasks"][0]["memory_cap"]
    assert b < a


# ---------- speed curves ----------
def test_reference_curve_hits_measured_points(s):
    assert s.ref_curve(1) == pytest.approx(76.4)
    assert s.ref_curve(16) == pytest.approx(22.8)
    assert s.ref_curve(32) == pytest.approx(15.0)


def test_curve_interpolates_between_points(s):
    mid = s.ref_curve(8.5)
    assert 22.8 < mid < 76.4


def test_model_factor_gpt_oss_from_gb10(s):
    f, basis = s.model_factor("gpt-oss-120b", 4)
    assert f == pytest.approx(5.1 / 22.8)
    assert basis == "derived"


def test_quant_halves_speed_at_8bit(s):
    assert s.model_factor("qwen-35b-a3b", 8)[0] == pytest.approx(0.5)


# ---------- concurrency math ----------
def test_spark_dataroom_in_research_range(s):
    r = s.size_box("dgx-spark", Scenario(workload="dataroom"))
    assert 3 <= r["concurrency"] <= 6


def test_seats_equal_concurrency_over_peak(s):
    r = s.size_box("dgx-spark", Scenario(workload="chat"))
    assert r["seats"] == math.floor(r["concurrency"] / 0.15)


def test_relaxed_latency_never_reduces_capacity(s):
    strict = s.size_box("dgx-spark", Scenario(workload="dataroom", max_ttft_s=10))["seats"]
    loose = s.size_box("dgx-spark", Scenario(workload="dataroom", max_ttft_s=60))["seats"]
    assert loose >= strict


def test_higher_peak_fraction_lowers_seats(s):
    a = s.size_box("dgx-spark", Scenario(workload="chat", peak_fraction=0.15))["seats"]
    b = s.size_box("dgx-spark", Scenario(workload="chat", peak_fraction=0.30))["seats"]
    assert b < a


def test_latency_target_respected(s):
    sc = Scenario(workload="dataroom", max_ttft_s=30, min_decode_tps=10)
    for hid in s.hw:
        for t in s.size_box(hid, sc)["tasks"]:
            if t.get("concurrency"):
                assert t["ttft_s"] <= 30 + 1e-9
                assert t["decode_tps"] >= 10 - 1e-9


def test_mix_between_components(s):
    chat = s.size_box("dgx-spark", Scenario(workload="chat"))["concurrency"]
    dr = s.size_box("dgx-spark", Scenario(workload="dataroom"))["concurrency"]
    mix = s.size_box("dgx-spark", Scenario(workload="finance-analyst"))["concurrency"]
    assert dr <= mix <= chat


# ---------- cost ----------
def test_owned_monthly_cost_formula(s):
    h = s.hw["dgx-spark"]
    expect = 775000 / 36 + 240 * 0.45 / 1000 * 730 * 10
    assert s.monthly_cost_inr(h) == pytest.approx(expect)


def test_rented_monthly_cost(s):
    assert s.monthly_cost_inr(s.hw["rent-h100-yotta"]) == pytest.approx(264 * 730)


def test_boxes_needed_rounds_up(s):
    r = s.size_box("dgx-spark", Scenario(workload="dataroom", users=25))
    assert r["boxes_needed"] == math.ceil(25 / r["seats"])
    assert r["cost_per_seat_inr"] == pytest.approx(s.monthly_cost_inr(s.hw["dgx-spark"]) * r["boxes_needed"] / 25)


def test_api_cost_positive_and_scales(s):
    a = s.size_box("dgx-spark", Scenario(workload="chat"))["api_per_seat_inr"]
    b = s.size_box("dgx-spark", Scenario(workload="dataroom"))["api_per_seat_inr"]
    assert 0 < a < b
    c = s.size_box("dgx-spark", Scenario(workload="chat", api_inr_per_m_in=20, api_inr_per_m_out=50))["api_per_seat_inr"]
    assert c == pytest.approx(2 * a)


def test_missing_price_gives_no_cost(s):
    r = s.size_box("dell-pro-max-gb10", Scenario(users=10))
    assert r["monthly_inr"] is None and r["cost_per_seat_inr"] is None


# ---------- CLI ----------
def run(*args):
    return subprocess.run([sys.executable, "-m", "box_sizer.cli", *args], capture_output=True, text=True)


def test_cli_table():
    p = run("--users", "25", "--workload", "dataroom")
    assert p.returncode == 0
    assert "DGX Spark" in p.stdout and "Cloud API" in p.stdout


def test_cli_json():
    p = run("--json", "--users", "10")
    assert p.returncode == 0
    d = json.loads(p.stdout)
    assert len(d["results"]) >= 15


def test_cli_bad_model():
    assert run("--model", "nope").returncode == 2


def test_cli_check_data():
    p = run("--check-data")
    assert p.returncode == 0 and "data OK" in p.stdout
