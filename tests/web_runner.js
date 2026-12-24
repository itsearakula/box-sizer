// Runs docs/engine.js on scenarios from stdin (JSON list) and prints results as JSON.
const fs = require("fs");
const path = require("path");
const root = path.resolve(__dirname, "..");
const { Sizer } = require(path.join(root, "docs", "engine.js"));
const data = JSON.parse(fs.readFileSync(path.join(root, "docs", "data.json"), "utf8"));
const scenarios = JSON.parse(fs.readFileSync(0, "utf8"));
const s = new Sizer(data);
const out = scenarios.map(sc => s.rank(sc).map(r => ({ id: r.id, seats: r.seats, concurrency: r.concurrency,
  boxes_needed: r.boxes_needed, cost_per_seat_inr: r.cost_per_seat_inr, api_per_seat_inr: r.api_per_seat_inr, fits: r.fits })));
process.stdout.write(JSON.stringify(out));
