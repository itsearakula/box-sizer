"""box-sizer command line."""
from __future__ import annotations

import argparse
import json
import sys

from .data import load, validate
from .engine import Scenario, Sizer


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="box-sizer",
        description="Estimate how many finance/knowledge-work users one box can serve, and cost per seat vs cloud API.",
    )
    p.add_argument("--users", type=int, default=25, help="team size to plan for (default 25)")
    p.add_argument("--workload", default="finance-analyst",
                   help="chat, doc-qa, dataroom, long-context, or finance-analyst (mix; default)")
    p.add_argument("--model", default="qwen-35b-a3b",
                   help="qwen-35b-a3b (default), qwen-27b-dense, gpt-oss-120b, deepseek-v4.1-flash")
    p.add_argument("--bits", type=int, default=4, choices=[2, 4, 8, 16], help="weight quantisation bits (default 4)")
    p.add_argument("--context", type=int, default=None, help="override input tokens per request")
    p.add_argument("--max-ttft", type=float, default=30.0, help="max time to first token, seconds (default 30)")
    p.add_argument("--min-decode", type=float, default=10.0, help="min decode tok/s per user (default 10)")
    p.add_argument("--peak", type=float, default=0.15, help="peak share of seats active at once (default 0.15)")
    p.add_argument("--box", default=None, help="show details for one box id")
    p.add_argument("--api-price", nargs=2, type=float, metavar=("INR_IN", "INR_OUT"), default=None,
                   help="cloud API price per 1M tokens, INR in/out (default: Sarvam 105B, Rs 10 / Rs 25)")
    p.add_argument("--json", action="store_true", help="print JSON")
    p.add_argument("--list", action="store_true", help="list boxes, models and workloads")
    p.add_argument("--check-data", action="store_true", help="validate that every data number has source and date")
    return p


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    data = load()
    if a.check_data:
        probs = validate(data)
        for p in probs:
            print(p)
        print("data OK" if not probs else f"{len(probs)} problems")
        return 1 if probs else 0
    s = Sizer(data)
    if a.list:
        print("Boxes:")
        for h in s.hw.values():
            print(f"  {h['id']:22} {h['name']}")
        print("Models:")
        for m in s.models.values():
            print(f"  {m['id']:22} {m['name']}")
        print("Workloads:")
        for k, w in s.workloads.items():
            print(f"  {k:22} {w['name']}")
        for k, w in s.mixes.items():
            print(f"  {k:22} {w['name']}")
        return 0
    if a.model not in s.models:
        print(f"unknown model {a.model}", file=sys.stderr)
        return 2
    sc = Scenario(model=a.model, bits=a.bits, workload=a.workload, context=a.context,
                  max_ttft_s=a.max_ttft, min_decode_tps=a.min_decode, peak_fraction=a.peak, users=a.users)
    if a.api_price:
        sc.api_inr_per_m_in, sc.api_inr_per_m_out = a.api_price
    try:
        rows = [s.size_box(a.box, sc)] if a.box else s.rank(sc)
    except KeyError as e:
        print(f"unknown id: {e}", file=sys.stderr)
        return 2
    if a.json:
        print(json.dumps({"scenario": sc.__dict__, "results": rows}, indent=2, default=str))
        return 0
    fx = s.fx
    ctx = f", context {a.context}" if a.context else ""
    print(f"box-sizer: {a.users} users | workload {a.workload}{ctx} | model {a.model} {a.bits}-bit | "
          f"TTFT <= {a.max_ttft:g}s, decode >= {a.min_decode:g} tok/s | peak concurrency {a.peak:g}")
    print()
    hdr = (f"{'box':44} {'fits':4} {'conc':>6} {'seats':>6} {'boxes':>5} {'Rs/seat/mo':>11} {'$/seat/mo':>9}  "
           f"{'limit':22} speed basis")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        mark = "" if r["meets_users"] else " (short)"
        cps = r["cost_per_seat_inr"]
        cps_inr = f"{cps:,.0f}" if cps is not None else "n/a"
        cps_usd = f"{cps / fx:,.1f}" if cps is not None else "n/a"
        print(f"{r['name'][:44]:44} {'yes' if r['fits'] else 'no':4} {r['concurrency']:6.1f} {r['seats']:6d} "
              f"{str(r['boxes_needed'] or '-'):>5} {cps_inr:>11} {cps_usd:>9}  {r['limit'][:22]:22} "
              f"{r['decode_basis']}{mark}")
    api = rows[0]["api_per_seat_inr"]
    print()
    print(f"Cloud API for the same usage: Rs {api:,.0f} (${api / fx:,.2f}) per seat per month "
          f"(tokens x API price only; no software or infra).")
    print("Boxes marked (short) cannot serve --users on their own; 'boxes' = how many are needed.")
    print("Cost/seat = box monthly cost x boxes needed / users. 'conc' = concurrent requests within the latency target.")
    print("See README 'Measured vs estimated' for which speeds are benchmarked.")
    if a.box:
        r = rows[0]
        print()
        for t in r["tasks"]:
            print(f"  task {t['task']:12} share {t['share']:.2f} concurrency {t.get('concurrency')} "
                  f"memory cap {t.get('memory_cap')} limit {t.get('limit')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
