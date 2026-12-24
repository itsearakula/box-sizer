const $ = (id) => document.getElementById(id);
const fmtInr = (x) => "Rs " + Math.round(x).toLocaleString("en-IN");

fetch("data.json").then(r => r.json()).then(data => {
  const sizer = new BoxSizer.Sizer(data);
  const fx = sizer.fx;
  function scenario() {
    const ctx = parseInt($("context").value, 10);
    return {
      model: $("model").value, bits: parseInt($("bits").value, 10), workload: $("workload").value,
      context: ctx > 0 ? ctx : null, max_ttft_s: +$("ttft").value, min_decode_tps: +$("dec").value,
      peak_fraction: +$("peak").value / 100, users: +$("users").value,
      api_inr_per_m_in: +$("apiIn").value, api_inr_per_m_out: +$("apiOut").value,
    };
  }
  function render() {
    $("usersOut").textContent = $("users").value;
    $("ttftOut").textContent = $("ttft").value;
    $("decOut").textContent = $("dec").value;
    $("peakOut").textContent = $("peak").value;
    const sc = scenario();
    const rows = sizer.rank(sc);
    const tb = document.querySelector("#results tbody");
    tb.innerHTML = "";
    let best = null;
    rows.forEach(r => {
      const tr = document.createElement("tr");
      if (!r.meets_users) tr.className = "short";
      else if (!best && r.cost_per_seat_inr !== null && !/^estimate/.test(r.decode_basis)) { best = r; tr.className = "best"; }
      const cps = r.cost_per_seat_inr;
      const api = r.api_per_seat_inr;
      const basisText = r.decode_basis + " | prefill " + r.prefill_basis;
      const est = /estimate/.test(basisText);
      const cells = [
        r.name + (r.meets_users ? "" : " (short)"),
        r.fits ? "yes" : "no",
        r.concurrency.toFixed(1),
        String(r.seats),
        r.boxes_needed ? String(r.boxes_needed) : "-",
        cps === null ? "n/a" : fmtInr(cps) + " / $" + (cps / fx).toFixed(1),
        cps === null ? "n/a" : (cps / api).toFixed(1) + "x",
        r.limit,
        basisText,
      ];
      cells.forEach((c, i) => {
        const td = document.createElement("td");
        if (i === 8) { const s = document.createElement("span"); s.className = "tag" + (est ? " est" : ""); s.textContent = c; td.appendChild(s); td.className = "l"; }
        else td.textContent = c;
        if (i === 0 || i === 7) td.className = "l";
        tr.appendChild(td);
      });
      tb.appendChild(tr);
    });
    const api = rows[0].api_per_seat_inr;
    const spark = rows.find(r => r.id === "dgx-spark");
    $("summary").textContent = `DGX Spark: about ${spark.seats} users on this workload` +
      (spark.cost_per_seat_inr !== null ? ` at ${fmtInr(spark.cost_per_seat_inr)} ($${(spark.cost_per_seat_inr / fx).toFixed(1)}) per seat per month for ${sc.users} users` : "") +
      `. Cloud API for the same usage: ${fmtInr(api)} ($${(api / fx).toFixed(2)}) per seat per month.` +
      (best ? ` Cheapest box with a measured decode speed that serves ${sc.users} users on one unit: ${best.name}.` : "");
  }
  // Optional URL presets, e.g. ?users=40&workload=chat (also used to render the demo GIF).
  const q = new URLSearchParams(location.search);
  ["users", "workload", "model", "bits", "context", "ttft", "dec", "peak"].forEach(k => {
    if (q.has(k)) $(k).value = q.get(k);
  });
  document.querySelectorAll("input, select").forEach(el => el.addEventListener("input", render));
  render();
  window.__boxSizerRender = render;
});
