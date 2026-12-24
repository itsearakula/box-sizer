"""Sizing model.

Pipeline for one (box, model, quant, workload) combination:
 1. Memory: weights must fit in usable memory; the rest holds KV cache, which caps concurrency.
 2. Speed: a per-request decode curve and a prefill rate, taken from measurements where they
    exist and otherwise scaled from the DGX Spark reference (by bandwidth, model and quant).
 3. Latency: the largest concurrency c where TTFT(c) <= max_ttft and decode/user(c) >= min_decode.
 4. Seats = concurrency / peak_concurrency_fraction.
Every result carries the basis (measured / derived / estimate) of the speeds it used.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .data import load

REF_CHIP = "gb10"
REF_MODEL = "qwen-35b-a3b"
MAX_C = 512


def v(x):
    return None if x is None else (x["value"] if isinstance(x, dict) else x)


@dataclass
class Scenario:
    model: str = "qwen-35b-a3b"
    bits: int = 4
    workload: str = "finance-analyst"  # a workload id or a mix id
    context: int | None = None  # overrides input tokens of every task in the workload
    max_ttft_s: float = 30.0
    min_decode_tps: float = 10.0
    peak_fraction: float = 0.15
    users: int | None = None
    api_inr_per_m_in: float | None = None
    api_inr_per_m_out: float | None = None


class Sizer:
    def __init__(self, data: dict | None = None):
        d = data or load()
        self.hw = {h["id"]: h for h in d["hardware"]["hardware"]}
        self.fx = d["hardware"]["meta"]["fx_inr_per_usd"]["value"]
        self.models = {m["id"]: m for m in d["models"]["models"]}
        w = d["workloads"]
        self.workloads = w["workloads"]
        self.mixes = w["mixes"]
        self.usage = w["usage"]
        self.apis = w["cloud_apis"]
        self.bench = d["benchmarks"]["benchmarks"]

    # ---------- memory ----------
    def usable_fraction(self) -> float:
        h = self.hw["ryzen-ai-max-pro-495"]
        return v(h["usable_memory_gb"]) / v(h["memory_gb"])

    def usable_memory_gb(self, h: dict) -> float:
        if "usable_memory_gb" in h:
            return v(h["usable_memory_gb"])
        return v(h["memory_gb"]) * self.usable_fraction()

    def weights_gb(self, model_id: str, bits: int) -> float:
        m = self.models[model_id]
        wg = m["weights_gb"]
        key = str(bits)
        if key in wg:
            return v(wg[key])
        base_bits = min(int(k) for k in wg)
        return v(wg[str(base_bits)]) * bits / base_bits

    def kv_bytes_per_token(self) -> float:
        a = self.models[REF_MODEL]["kv_anchor"]
        budget = a["reference_memory_gb"] * a["usable_fraction"] - self.weights_gb(REF_MODEL, 4)
        return budget * 1e9 / (a["concurrency"] * a["context_tokens"])

    # ---------- speed ----------
    def _bench(self, chip: str, model: str) -> dict | None:
        for b in self.bench:
            if b["chip"] == chip and b["model"] == model:
                return b
        return None

    @staticmethod
    def _curve_interp(points: list[tuple[float, float]], c: float) -> float:
        pts = sorted(points)
        if len(pts) == 1:
            raise ValueError("need 2+ points")
        if c <= pts[0][0]:
            return pts[0][1]
        for (c0, y0), (c1, y1) in zip(pts, pts[1:]):
            if c <= c1:
                return y0 + (y1 - y0) * (c - c0) / (c1 - c0)
        (c0, y0), (c1, y1) = pts[-2], pts[-1]
        slope = (y1 - y0) / (c1 - c0)
        return max(0.5, y1 + slope * (c - c1))

    def ref_curve(self, c: float) -> float:
        b = self._bench(REF_CHIP, REF_MODEL)
        return self._curve_interp([(p["concurrency"], p["tok_s"]) for p in b["decode_curve"]], c)

    def model_factor(self, model: str, bits: int) -> tuple[float, str]:
        """Speed of (model, bits) relative to (35B-A3B, 4-bit), from GB10 measurements."""
        q = 4 / bits  # decode is memory-bound: bytes read per token scale with bits
        if model == REF_MODEL:
            return q, "measured" if bits == 4 else "estimate"
        b = self._bench(REF_CHIP, model)
        if b:
            p = b["decode_curve"][0]
            return q * p["tok_s"] / self.ref_curve(p["concurrency"]), "derived"
        m = self.models[model]
        act = v(m.get("active_params_b"))
        ref_act = v(self.models[REF_MODEL]["active_params_b"])
        if act:
            return q * ref_act / act, "estimate"
        # active params unknown: scale by weights size (estimate)
        return q * self.weights_gb(REF_MODEL, 4) / self.weights_gb(model, 4), "estimate"

    def speeds(self, h: dict, model: str, bits: int) -> dict:
        chip = h["chip"]
        units = h.get("units", 1)
        basis = []
        mf, mb = self.model_factor(model, bits)
        # decode single-stream equivalent
        own = self._bench(chip, model)
        ref_bw = v(self.hw["dgx-spark"]["bandwidth_gbs"])
        bw_ratio = v(h["bandwidth_gbs"]) / ref_bw
        curve = None
        if own and len(own["decode_curve"]) >= 2 and bits == 4:
            curve = [(p["concurrency"], p["tok_s"]) for p in own["decode_curve"]]
            basis.append("measured decode curve")
            decode_kind = "measured"
            mult = units if own.get("per_gpu") else 1
            fn = lambda c: self._curve_interp(curve, c) * mult
        else:
            if own:
                p = own["decode_curve"][0]
                anchor = p["tok_s"] / self.ref_curve(p["concurrency"])
                decode_kind = "measured anchor" + (" (proxy)" if p.get("proxy") else "")
                if own.get("per_gpu"):
                    anchor *= units
                if model != REF_MODEL:
                    mf_local = (4 / bits)
                    fn_factor = anchor * mf_local
                else:
                    fn_factor = anchor * (4 / bits)
            else:
                same_chip = self._bench(chip, REF_MODEL)
                if same_chip:
                    p = same_chip["decode_curve"][0]
                    anchor = p["tok_s"] / self.ref_curve(p["concurrency"])
                    if same_chip.get("per_gpu"):
                        anchor *= units
                    decode_kind = "measured anchor for 35B-A3B, scaled to model"
                else:
                    anchor = bw_ratio
                    decode_kind = "estimate: bandwidth-scaled from DGX Spark"
                fn_factor = anchor * mf
            decode_kind_final = decode_kind
            fn = lambda c, f=fn_factor: self.ref_curve(c) * f
            decode_kind = decode_kind_final
        basis.append(decode_kind)

        # prefill
        pb = self._bench(chip, REF_MODEL)
        if pb and "prefill_tps" in pb:
            prefill = v(pb["prefill_tps"])
            pk = "derived" if pb["prefill_tps"]["status"] == "derived" else "measured"
        else:
            sb = self._bench(chip, model)
            if sb and "prefill_tps" in sb:
                prefill = v(sb["prefill_tps"])
                pk = "measured"
            elif chip == "strix-halo" or self._bench("strix-halo", REF_MODEL):
                pass
            ref_p = v(self._bench(REF_CHIP, REF_MODEL)["prefill_tps"])
            if chip.startswith("strix") or h["chip"] == "strix-halo":
                s = v(self._bench("strix-halo", REF_MODEL)["prefill_tps"])
                prefill = s * v(h["bandwidth_gbs"]) / v(self.hw["gmktec-strix-halo"]["bandwidth_gbs"])
                pk = "measured (Strix Halo), bandwidth-scaled" if prefill != s else "measured"
            else:
                prefill = ref_p * bw_ratio
                pk = "estimate: bandwidth-scaled from DGX Spark"
        if model != REF_MODEL or bits != 4:
            prefill = prefill * mf
            pk += ", scaled to model/quant"
        basis.append("prefill " + pk)
        return {"decode": fn, "prefill": prefill, "decode_basis": decode_kind, "prefill_basis": pk}

    # ---------- workloads ----------
    def tasks(self, workload: str, context: int | None) -> list[dict]:
        if workload in self.mixes:
            mix = {k: w for k, w in self.mixes[workload].items() if k in self.workloads}
        elif workload in self.workloads:
            mix = {workload: 1}
        else:
            raise KeyError(f"unknown workload {workload!r}")
        total = sum(mix.values())
        out = []
        for wid, w in mix.items():
            p = self.workloads[wid]
            inp = context if context else v(p["input_tokens"])
            out.append({
                "id": wid,
                "share": w / total,
                "input": inp,
                "output": v(p["output_tokens"]),
                "per_day": v(p["tasks_per_user_per_day"]) * (w / v(p["tasks_per_user_per_day"]) if workload in self.mixes else 1),
            })
        return out

    def concurrency_for_task(self, h, sp, model, bits, task, sc: Scenario) -> dict:
        units = h.get("units", 1)
        weights = self.weights_gb(model, bits)
        usable = self.usable_memory_gb(h)
        fits_single = weights <= usable
        linked = False
        if fits_single:
            kv_budget = (usable - weights) * units
        elif weights <= usable * units:
            kv_budget = usable * units - weights
            linked = True
        else:
            return {"fits": False, "concurrency": 0, "limit": "model does not fit in memory",
                    "weights_gb": weights, "usable_gb": usable * units}
        ctx = task["input"] + task["output"]
        mem_cap = math.floor(kv_budget * 1e9 / (self.kv_bytes_per_token() * ctx))
        best = 0
        best_stats = None
        for c in range(1, min(mem_cap, MAX_C) + 1):
            ttft = c * task["input"] / sp["prefill"]
            dec = sp["decode"](c)
            if ttft <= sc.max_ttft_s and dec >= sc.min_decode_tps:
                best = c
                best_stats = (ttft, dec)
            else:
                break
        limit = "memory (KV cache)" if best == mem_cap and mem_cap > 0 else "latency"
        if mem_cap == 0:
            limit = "memory (KV cache)"
        if best_stats is None:
            ttft = task["input"] / sp["prefill"]
            dec = sp["decode"](1)
        else:
            ttft, dec = best_stats
        return {"fits": True, "linked": linked, "concurrency": best, "memory_cap": mem_cap,
                "limit": limit, "ttft_s": ttft, "decode_tps": dec,
                "weights_gb": weights, "usable_gb": usable * units}

    # ---------- cost ----------
    def monthly_cost_inr(self, h: dict) -> float | None:
        u = self.usage
        if h["kind"] == "rented":
            return v(h["rent_inr_per_hr"]) * v(u["hours_per_month"])
        if h.get("price_inr") is None:
            return None
        power = 0.0
        if h.get("power_w"):
            power = (v(h["power_w"]) * v(u["avg_power_fraction"]) / 1000
                     * v(u["hours_per_month"]) * v(u["power_inr_per_kwh"]))
        return v(h["price_inr"]) / v(u["amortisation_months"]) + power

    def api_cost_per_seat(self, tasks: list[dict], pin: float, pout: float) -> float:
        days = v(self.usage["workdays_per_month"])
        tin = sum(t["per_day"] * t["input"] for t in tasks) * days
        tout = sum(t["per_day"] * t["output"] for t in tasks) * days
        return tin / 1e6 * pin + tout / 1e6 * pout

    # ---------- main ----------
    def size_box(self, hid: str, sc: Scenario) -> dict:
        h = self.hw[hid]
        sp = self.speeds(h, sc.model, sc.bits)
        tasks = self.tasks(sc.workload, sc.context)
        per_task = []
        fits = True
        for t in tasks:
            r = self.concurrency_for_task(h, sp, sc.model, sc.bits, t, sc)
            r["task"] = t["id"]
            r["share"] = t["share"]
            per_task.append(r)
            fits = fits and r["fits"]
        peak = sc.peak_fraction
        if not fits:
            conc = 0.0
        else:
            # mixed load: harmonic combination of per-task capacities by request share
            if any(r["concurrency"] == 0 for r in per_task):
                conc = 0.0
            else:
                conc = 1 / sum(r["share"] / r["concurrency"] for r in per_task)
        seats = math.floor(conc / peak)
        monthly = self.monthly_cost_inr(h)
        boxes_needed = None
        cost_per_seat = None
        if sc.users and seats > 0:
            boxes_needed = math.ceil(sc.users / seats)
        if monthly is not None and seats > 0:
            if sc.users:
                cost_per_seat = monthly * boxes_needed / sc.users
            else:
                cost_per_seat = monthly / seats
        api = self.apis[0]
        pin = sc.api_inr_per_m_in if sc.api_inr_per_m_in is not None else v(api["inr_per_m_input"])
        pout = sc.api_inr_per_m_out if sc.api_inr_per_m_out is not None else v(api["inr_per_m_output"])
        api_seat = self.api_cost_per_seat(tasks, pin, pout)
        # representative latency: share-weighted over tasks at the chosen concurrency
        limits = sorted({r.get("limit") for r in per_task})
        return {
            "id": hid,
            "name": h["name"],
            "kind": h["kind"],
            "fits": fits,
            "concurrency": round(conc, 2),
            "seats": seats,
            "meets_users": (sc.users is None) or (fits and seats >= sc.users),
            "boxes_needed": boxes_needed,
            "limit": ", ".join(l for l in limits if l),
            "monthly_inr": monthly,
            "cost_per_seat_inr": cost_per_seat,
            "cost_per_seat_usd": None if cost_per_seat is None else cost_per_seat / self.fx,
            "api_per_seat_inr": api_seat,
            "decode_basis": sp["decode_basis"],
            "prefill_basis": sp["prefill_basis"],
            "tasks": per_task,
            "price_inr": v(h.get("price_inr")),
            "price_usd": v(h.get("price_usd")) if h.get("price_usd") else (
                v(h.get("rent_usd_per_hr")) if h["kind"] == "rented" else None),
        }

    def rank(self, sc: Scenario) -> list[dict]:
        rows = [self.size_box(hid, sc) for hid in self.hw]
        def key(r):
            ok = r["fits"] and r["seats"] > 0
            meets = r["meets_users"] if sc.users else ok
            cps = r["cost_per_seat_inr"] if r["cost_per_seat_inr"] is not None else float("inf")
            return (not ok, not meets, cps, -r["seats"])
        return sorted(rows, key=key)
