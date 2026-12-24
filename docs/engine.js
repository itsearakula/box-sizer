// Port of src/box_sizer/engine.py. Keep both in sync; tests/test_web_parity.py checks it.
(function (root) {
  const REF_CHIP = "gb10", REF_MODEL = "qwen-35b-a3b", MAX_C = 512;
  const v = (x) => (x === null || x === undefined) ? null : (typeof x === "object" && "value" in x ? x.value : x);

  class Sizer {
    constructor(data) {
      this.hw = {}; data.hardware.hardware.forEach(h => this.hw[h.id] = h);
      this.fx = data.hardware.meta.fx_inr_per_usd.value;
      this.models = {}; data.models.models.forEach(m => this.models[m.id] = m);
      this.workloads = data.workloads.workloads;
      this.mixes = data.workloads.mixes;
      this.usage = data.workloads.usage;
      this.apis = data.workloads.cloud_apis;
      this.bench = data.benchmarks.benchmarks;
    }
    usableFraction() { const h = this.hw["ryzen-ai-max-pro-495"]; return v(h.usable_memory_gb) / v(h.memory_gb); }
    usableMemory(h) { return ("usable_memory_gb" in h) ? v(h.usable_memory_gb) : v(h.memory_gb) * this.usableFraction(); }
    weightsGb(model, bits) {
      const wg = this.models[model].weights_gb, k = String(bits);
      if (k in wg) return v(wg[k]);
      const base = Math.min(...Object.keys(wg).map(Number));
      return v(wg[String(base)]) * bits / base;
    }
    kvBytes() {
      const a = this.models[REF_MODEL].kv_anchor;
      const budget = a.reference_memory_gb * a.usable_fraction - this.weightsGb(REF_MODEL, 4);
      return budget * 1e9 / (a.concurrency * a.context_tokens);
    }
    benchFor(chip, model) { return this.bench.find(b => b.chip === chip && b.model === model) || null; }
    curveInterp(points, c) {
      const pts = points.slice().sort((a, b) => a[0] - b[0]);
      if (c <= pts[0][0]) return pts[0][1];
      for (let i = 0; i < pts.length - 1; i++) {
        const [c0, y0] = pts[i], [c1, y1] = pts[i + 1];
        if (c <= c1) return y0 + (y1 - y0) * (c - c0) / (c1 - c0);
      }
      const [c0, y0] = pts[pts.length - 2], [c1, y1] = pts[pts.length - 1];
      return Math.max(0.5, y1 + (y1 - y0) / (c1 - c0) * (c - c1));
    }
    refCurve(c) { return this.curveInterp(this.benchFor(REF_CHIP, REF_MODEL).decode_curve.map(p => [p.concurrency, p.tok_s]), c); }
    modelFactor(model, bits) {
      const q = 4 / bits;
      if (model === REF_MODEL) return q;
      const b = this.benchFor(REF_CHIP, model);
      if (b) { const p = b.decode_curve[0]; return q * p.tok_s / this.refCurve(p.concurrency); }
      const m = this.models[model], act = v(m.active_params_b), refAct = v(this.models[REF_MODEL].active_params_b);
      if (act) return q * refAct / act;
      return q * this.weightsGb(REF_MODEL, 4) / this.weightsGb(model, 4);
    }
    speeds(h, model, bits) {
      const chip = h.chip, units = h.units || 1, mf = this.modelFactor(model, bits);
      const refBw = v(this.hw["dgx-spark"].bandwidth_gbs), bwRatio = v(h.bandwidth_gbs) / refBw;
      const own = this.benchFor(chip, model);
      let decode, decodeBasis;
      if (own && own.decode_curve.length >= 2 && bits === 4) {
        const curve = own.decode_curve.map(p => [p.concurrency, p.tok_s]);
        const mult = own.per_gpu ? units : 1;
        decode = (c) => this.curveInterp(curve, c) * mult;
        decodeBasis = "measured decode curve";
      } else {
        let anchor, f;
        if (own) {
          const p = own.decode_curve[0];
          anchor = p.tok_s / this.refCurve(p.concurrency);
          decodeBasis = "measured anchor" + (p.proxy ? " (proxy)" : "");
          if (own.per_gpu) anchor *= units;
          f = anchor * (4 / bits);
        } else {
          const same = this.benchFor(chip, REF_MODEL);
          if (same) {
            const p = same.decode_curve[0];
            anchor = p.tok_s / this.refCurve(p.concurrency);
            if (same.per_gpu) anchor *= units;
            decodeBasis = "measured anchor for 35B-A3B, scaled to model";
          } else {
            anchor = bwRatio;
            decodeBasis = "estimate: bandwidth-scaled from DGX Spark";
          }
          f = anchor * mf;
        }
        decode = (c) => this.refCurve(c) * f;
      }
      let prefill, pk;
      const pb = this.benchFor(chip, REF_MODEL);
      const refP = v(this.benchFor(REF_CHIP, REF_MODEL).prefill_tps);
      if (pb && pb.prefill_tps) {
        prefill = v(pb.prefill_tps);
        pk = pb.prefill_tps.status === "derived" ? "derived" : "measured";
      } else {
        const sb = this.benchFor(chip, model);
        if (sb && sb.prefill_tps) { prefill = v(sb.prefill_tps); pk = "measured"; }
        else if (chip === "strix-halo") {
          const st = v(this.benchFor("strix-halo", REF_MODEL).prefill_tps);
          prefill = st * v(h.bandwidth_gbs) / v(this.hw["gmktec-strix-halo"].bandwidth_gbs);
          pk = prefill !== st ? "measured (Strix Halo), bandwidth-scaled" : "measured";
        } else { prefill = refP * bwRatio; pk = "estimate: bandwidth-scaled from DGX Spark"; }
      }
      if (model !== REF_MODEL || bits !== 4) { prefill *= mf; pk += ", scaled to model/quant"; }
      return { decode, prefill, decodeBasis, prefillBasis: pk };
    }
    tasks(workload, context) {
      let mix;
      const isMix = workload in this.mixes;
      if (isMix) { mix = {}; for (const [k, w] of Object.entries(this.mixes[workload])) if (k in this.workloads) mix[k] = w; }
      else if (workload in this.workloads) mix = { [workload]: 1 };
      else throw new Error("unknown workload " + workload);
      const total = Object.values(mix).reduce((a, b) => a + b, 0);
      return Object.entries(mix).map(([wid, w]) => {
        const p = this.workloads[wid];
        return { id: wid, share: w / total, input: context ? context : v(p.input_tokens), output: v(p.output_tokens),
          per_day: v(p.tasks_per_user_per_day) * (isMix ? w / v(p.tasks_per_user_per_day) : 1) };
      });
    }
    concForTask(h, sp, model, bits, task, sc) {
      const units = h.units || 1, weights = this.weightsGb(model, bits), usable = this.usableMemory(h);
      let kvBudget;
      if (weights <= usable) kvBudget = (usable - weights) * units;
      else if (weights <= usable * units) kvBudget = usable * units - weights;
      else return { fits: false, concurrency: 0, limit: "model does not fit in memory" };
      const ctx = task.input + task.output;
      const memCap = Math.floor(kvBudget * 1e9 / (this.kvBytes() * ctx));
      let best = 0, stats = null;
      for (let c = 1; c <= Math.min(memCap, MAX_C); c++) {
        const ttft = c * task.input / sp.prefill, dec = sp.decode(c);
        if (ttft <= sc.max_ttft_s && dec >= sc.min_decode_tps) { best = c; stats = [ttft, dec]; } else break;
      }
      let limit = (best === memCap && memCap > 0) ? "memory (KV cache)" : "latency";
      if (memCap === 0) limit = "memory (KV cache)";
      const ttft = stats ? stats[0] : task.input / sp.prefill, dec = stats ? stats[1] : sp.decode(1);
      return { fits: true, concurrency: best, memory_cap: memCap, limit, ttft_s: ttft, decode_tps: dec };
    }
    monthlyCost(h) {
      const u = this.usage;
      if (h.kind === "rented") return v(h.rent_inr_per_hr) * v(u.hours_per_month);
      if (h.price_inr === null || h.price_inr === undefined) return null;
      let power = 0;
      if (h.power_w) power = v(h.power_w) * v(u.avg_power_fraction) / 1000 * v(u.hours_per_month) * v(u.power_inr_per_kwh);
      return v(h.price_inr) / v(u.amortisation_months) + power;
    }
    apiCost(tasks, pin, pout) {
      const days = v(this.usage.workdays_per_month);
      const tin = tasks.reduce((a, t) => a + t.per_day * t.input, 0) * days;
      const tout = tasks.reduce((a, t) => a + t.per_day * t.output, 0) * days;
      return tin / 1e6 * pin + tout / 1e6 * pout;
    }
    sizeBox(hid, sc) {
      sc = Object.assign({ model: "qwen-35b-a3b", bits: 4, workload: "finance-analyst", context: null,
        max_ttft_s: 30, min_decode_tps: 10, peak_fraction: 0.15, users: null }, sc);
      const h = this.hw[hid], sp = this.speeds(h, sc.model, sc.bits), tasks = this.tasks(sc.workload, sc.context);
      const per = []; let fits = true;
      for (const t of tasks) { const r = this.concForTask(h, sp, sc.model, sc.bits, t, sc); r.task = t.id; r.share = t.share; per.push(r); fits = fits && r.fits; }
      let conc = 0;
      if (fits && !per.some(r => r.concurrency === 0)) conc = 1 / per.reduce((a, r) => a + r.share / r.concurrency, 0);
      const seats = Math.floor(conc / sc.peak_fraction);
      const monthly = this.monthlyCost(h);
      let boxes = null, cps = null;
      if (sc.users && seats > 0) boxes = Math.ceil(sc.users / seats);
      if (monthly !== null && seats > 0) cps = sc.users ? monthly * boxes / sc.users : monthly / seats;
      const api = this.apis[0];
      const pin = (sc.api_inr_per_m_in ?? v(api.inr_per_m_input)), pout = (sc.api_inr_per_m_out ?? v(api.inr_per_m_output));
      const limits = [...new Set(per.map(r => r.limit))].filter(Boolean).sort();
      return { id: hid, name: h.name, kind: h.kind, fits, concurrency: Math.round(conc * 100) / 100, seats,
        meets_users: !sc.users || (fits && seats >= sc.users), boxes_needed: boxes, limit: limits.join(", "),
        monthly_inr: monthly, cost_per_seat_inr: cps, api_per_seat_inr: this.apiCost(tasks, pin, pout),
        decode_basis: sp.decodeBasis, prefill_basis: sp.prefillBasis, tasks: per };
    }
    rank(sc) {
      const rows = Object.keys(this.hw).map(id => this.sizeBox(id, sc));
      const key = (r) => { const ok = r.fits && r.seats > 0; const meets = sc.users ? r.meets_users : ok;
        return [ok ? 0 : 1, meets ? 0 : 1, r.cost_per_seat_inr ?? Infinity, -r.seats]; };
      return rows.map((r, i) => [r, i]).sort((a, b) => {
        const ka = key(a[0]), kb = key(b[0]);
        for (let j = 0; j < 4; j++) if (ka[j] !== kb[j]) return ka[j] - kb[j];
        return a[1] - b[1];
      }).map(x => x[0]);
    }
  }
  root.BoxSizer = { Sizer };
  if (typeof module !== "undefined") module.exports = { Sizer };
})(typeof window !== "undefined" ? window : globalThis);
