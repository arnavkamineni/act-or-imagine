// Replays Python reference runs with docs/engine.js. Called by scripts/check_browser.py.
import { readFileSync } from "node:fs";
import { readModel, rollout } from "../docs/engine.js";

const data = new URL("../docs/data/", import.meta.url);
const study = JSON.parse(readFileSync(new URL("study.json", data)));
const records = JSON.parse(readFileSync(process.argv[2]));
const models = new Map();
const model = (seed) => {
  if (!models.has(seed)) {
    const file = readFileSync(new URL(`models/${String(seed).padStart(2, "0")}.bin`, data));
    const bytes = file.buffer.slice(file.byteOffset, file.byteOffset + file.byteLength);
    models.set(seed, readModel(bytes, study.layout));
  }
  return models.get(seed);
};

const byKind = {};
const all = [];
for (const r of records) {
  const change = { kind: r.kind, strength: r.strength };
  const run = rollout(model(r.seed), r.mode, study.factors[r.seed], r.task, change);
  const gap = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);
  const item = { kind: r.kind, seed: r.seed, index: r.index, mode: r.mode, strength: r.strength };
  item.puck = Math.max(...run.states.map((s, t) => gap(s.slice(2, 4), r.states[t].slice(2, 4))));
  item.pusher = Math.max(...run.states.map((s, t) => gap(s, r.states[t])));
  item.command = Math.max(...run.commands.map((c, t) => gap(c, r.commands[t])));
  item.imagined = Math.max(
    0,
    ...run.plans.flatMap((p, k) => p.path.map((point, j) => gap(point, r.imagined[k][j]))),
  );
  item.outcome = run.success === r.success;
  item.onset = r.onset === null || run.onset === r.onset;
  all.push(item);
  const k = (byKind[r.kind] ??= { tasks: new Set(), runs: 0, largest_puck_gap_cm: 0 });
  k.tasks.add(`${r.seed}/${r.index}/${r.strength}`);
  k.runs += 1;
  k.largest_puck_gap_cm = Math.max(k.largest_puck_gap_cm, 100 * item.puck);
}
const largest = (field) => Math.max(...all.map((i) => i[field]));
const sorted = all.map((i) => i.puck).sort((a, b) => a - b);
const worst = all.reduce((a, b) => (b.puck > a.puck ? b : a));
for (const k of Object.values(byKind)) k.tasks = k.tasks.size;
console.log(
  JSON.stringify({
    tasks: Object.values(byKind).reduce((n, k) => n + k.tasks, 0),
    runs: all.length,
    different_outcomes: all.filter((i) => !i.outcome).length,
    different_change_times: all.filter((i) => !i.onset).length,
    largest_puck_gap_cm: 100 * largest("puck"),
    median_puck_gap_cm: 100 * sorted[Math.floor(sorted.length / 2)],
    largest_pusher_gap_cm: 100 * largest("pusher"),
    largest_command_gap_cm_s: 100 * largest("command"),
    largest_imagined_path_gap_cm: 100 * largest("imagined"),
    worst_run: worst,
    by_change: byKind,
  }),
);
