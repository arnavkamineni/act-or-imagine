// The page: state, drawing and controls. The physics and the network are in engine.js.
import {
  DT, HORIZON, OBJECT_RADIUS, PATCH_RADIUS, PUSHER_RADIUS, REPLAN, REST_SPEED, STEPS,
  SUCCESS_RADIUS, newTask, readModel, rollout,
} from "./engine.js"; // prettier-ignore

const $ = (id) => document.getElementById(id);
const MODES = ["direct", "imagine", "matched"];
const NAMES = { direct: "Direct", imagine: "Imagine", matched: "Direct, slowed" };
const SAY = { direct: "direct", imagine: "imagining", matched: "the slowed version" };
const LAST = Math.floor((STEPS - 1) / REPLAN) * REPLAN; // the last step a change can begin
const HOLD = 1.2; // seconds of stillness before the run starts by itself

const same = (v) => v;
const fixed = (digits, unit = "") => (v) => `${v.toFixed(digits)}${unit}`;
const FORCE = (v) => `${+v.toFixed(2)} N`;

// How each change is shown. `show` turns the study's strength into the number on the slider.
const CHANGES = {
  ice: {
    name: "Ice patch", story: "imagining helped", label: "Friction on the ice",
    min: 0.02, max: 0.28, step: 0.01, show: (v) => 0.3 - v, take: (v) => +(0.3 - v).toFixed(2),
    format: fixed(2), text: (v) => `The puck slides onto ice just before the goal. Friction falls from 0.30 to ${v}.`,
    tag: (v) => `On ice, friction ${v}`,
  },
  motor: {
    name: "Weaker motor", story: "imagining failed", label: "Share of each command lost",
    min: 10, max: 90, step: 1, show: (v) => 100 * v, take: (v) => v / 100,
    format: fixed(0, "%"), text: (v) => `The motor suddenly loses ${v} of every command. The network is not told.`,
    tag: (v) => `Motor ${v} weaker`,
  },
  friction: {
    name: "Friction", label: "Friction after the change",
    min: 0.04, max: 0.9, step: 0.01, show: same, take: same,
    format: fixed(2), text: (v) => `Friction everywhere suddenly changes from 0.30 to ${v}.`,
    tag: (v) => `Friction ${v}`,
  },
  mass: {
    name: "Mass", label: "Mass after the change",
    min: 0.3, max: 5, step: 0.05, show: same, take: same,
    format: fixed(2, " kg"), text: (v) => `The puck’s mass suddenly changes from 1.00 kg to ${v}.`,
    tag: (v) => `Puck now ${v}`,
  },
  gust: {
    name: "Gust", label: "Force of the gust",
    min: 4, max: 10, step: 0.25, show: same, take: same,
    format: FORCE, text: (v) => `A gust pushes the puck with ${v} for 0.2 seconds, in a random direction.`,
    tag: () => "Gust",
  },
  wind: {
    name: "Steady wind", label: "Force of the wind",
    min: 1, max: 4, step: 0.05, show: same, take: same,
    format: FORCE, text: (v) => `A wind of ${v} starts and keeps blowing, in a random direction.`,
    tag: () => "Wind",
  },
  delay: {
    name: "Delay", label: "Delay of each command",
    min: 1, max: 5, step: 1, show: same, take: same,
    format: (v) => `${(v * DT).toFixed(2)} s`, text: (v) => `Commands suddenly reach the motor ${v} late.`,
    tag: (v) => `Commands ${v} late`,
  },
  goal: {
    name: "Moved goal", label: "Distance the goal jumps",
    min: 5, max: 100, step: 5, show: same, take: same,
    format: fixed(0, " cm"), text: (v) => `The goal suddenly jumps ${v} in a random direction, and the network is told.`,
    tag: () => "Goal moved",
  },
  shove: {
    name: "Shove", label: "Speed of the shove", more: true,
    min: 0.4, max: 2.4, step: 0.05, show: same, take: same,
    format: fixed(2, " m/s"), text: (v, task) => `The puck is suddenly knocked ${task.against ? "back from the goal" : "sideways"} at ${v}.`,
    tag: () => "Shoved",
  },
  noise: {
    name: "Sensor noise", label: "Size of the noise", more: true,
    min: 0.1, max: 2.5, step: 0.1, show: same, take: same,
    format: fixed(1, " cm"), text: (v) => `What the network sees suddenly becomes noisy, by about ${v}. The cross marks what it sees.`,
    tag: () => "Noisy sensors",
  },
}; // prettier-ignore

const still = matchMedia("(prefers-reduced-motion: reduce)");
const S = {
  change: "ice", strength: 0.22, setting: null, model: 13, task: null, taskId: "", manual: null,
  third: false, time: 0, playing: false, runs: null, box: null, wait: 0,
}; // prettier-ignore
let study;
let ends = null; // end points of study runs
let colors = {};
let views = {};
let ready = 0; // counts loads, so that a slow one cannot overwrite a newer one
const models = new Map();

// -------------------------------------------------------------------- loading

async function get(path, type) {
  const answer = await fetch(path);
  if (!answer.ok) throw new Error(`${path}: ${answer.status}`);
  return answer[type]();
}

function loadModel(seed) {
  if (!models.has(seed)) {
    const file = `data/models/${String(seed).padStart(2, "0")}.bin`;
    const loading = get(file, "arrayBuffer").then((b) => readModel(b, study.layout));
    loading.catch(() => models.delete(seed));
    models.set(seed, loading);
  }
  return models.get(seed);
}

const entry = (id = S.change) => study.changes.find((c) => c.id === id);
const near = (a, b) => Math.abs(a - b) < 1e-9;
/** The tested setting at the current strength, or null. */
const tested = () =>
  S.manual === null ? (entry().settings.find((s) => near(s.strength, S.strength)) ?? null) : null;

/** Go to a tested setting and its example from the study. */
function open(change, name) {
  const settings = study.changes.find((c) => c.id === change);
  const s = settings.settings.find((x) => x.name === (name ?? settings.opening));
  Object.assign(S, { change, strength: s.strength, model: s.seed, manual: null });
  useTask(`${s.seed}-${s.task_index}`);
}

/** Task ids: "13-438" is study task 438 of model 13, "13-r5" is new task 5 for model 13. */
function useTask(id) {
  const found = /^(\d+)-(r?)(\d{1,9})$/.exec(id ?? "");
  if (!found) return false;
  const [seed, fresh, number] = [+found[1], found[2] === "r", +found[3]];
  if (!Object.hasOwn(study.factors, String(seed))) return false;
  if (fresh) {
    S.task = newTask(number);
  } else {
    const shipped = entry().settings.find((s) => s.seed === seed && s.task_index === number);
    if (!shipped) return false;
    S.task = shipped.task;
  }
  S.model = seed;
  S.taskId = `${seed}-${fresh ? "r" : ""}${number}`;
  return true;
}

// ------------------------------------------------------------------- sharing

function setupHash() {
  const q = new URLSearchParams({ change: S.change, strength: S.strength, task: S.taskId });
  if (S.manual !== null) q.set("at", S.manual === Infinity ? "me" : S.manual);
  if (S.third) q.set("slowed", "1");
  return `#${q}`;
}

/** Read a shared setup. Anything missing or out of range falls back to the study's example. */
function readHash() {
  const q = new URLSearchParams(location.hash.slice(1));
  const id = Object.hasOwn(CHANGES, q.get("change")) ? q.get("change") : "ice";
  const c = CHANGES[id];
  open(id);
  S.third = q.get("slowed") === "1";
  if (q.get("change") !== id) return;
  const asked = Number(q.get("strength") ?? NaN);
  const shown = c.show(asked);
  if (shown >= c.min - 1e-9 && shown <= c.max + 1e-9) {
    const setting = entry().settings.find((s) => near(s.strength, asked));
    if (setting) open(id, setting.name);
    else S.strength = id === "delay" ? Math.round(asked) : asked;
  }
  useTask(q.get("task"));
  const at = q.get("at");
  if (at === "me") S.manual = Infinity;
  else if (/^\d+$/.test(at ?? "") && at % REPLAN === 0 && at >= REPLAN && at <= LAST) S.manual = +at;
}

// ------------------------------------------------------------------- running

function simulate(weights) {
  const change = { kind: S.change, strength: S.strength };
  const factor = study.factors[S.model];
  S.runs = Object.fromEntries(
    MODES.map((mode) => [mode, rollout(weights, mode, factor, S.task, change, S.manual)]),
  );
  S.box = frame();
}

/** Load what is needed, run all modes, and show the result. `play`: start from the top. */
async function update({ play = true, keepTime = false } = {}) {
  const turn = ++ready;
  controls();
  try {
    const weights = await loadModel(S.model);
    if (turn !== ready) return;
    simulate(weights);
  } catch (error) {
    if (turn !== ready) return;
    S.playing = false;
    $("status").textContent = "The network did not load. Check the connection and press Restart.";
    console.error(error);
    return;
  }
  history.replaceState(null, "", setupHash());
  if (!keepTime) S.time = still.matches && S.manual !== Infinity ? STEPS : 0;
  S.playing = play && !still.matches;
  S.wait = S.playing && !keepTime ? HOLD : 0;
  document.body.dataset.ready = "yes";
  render();
  tick.start();
}

const tick = {
  id: 0,
  before: 0,
  start() {
    if (!this.id && S.playing) {
      this.before = performance.now();
      this.id = requestAnimationFrame((now) => this.frame(now));
    }
  },
  frame(now) {
    this.id = 0;
    const passed = Math.min(0.1, Math.max(0, (now - this.before) / 1000));
    this.before = now;
    if (!S.playing) return;
    if (S.wait > 0) S.wait -= passed;
    else S.time = Math.min(STEPS, S.time + (passed / DT) * ($("slow").checked ? 0.5 : 1));
    if (S.time >= STEPS) S.playing = false;
    render();
    if (S.playing) this.id = requestAnimationFrame((next) => this.frame(next));
  },
};

// ------------------------------------------------------------------- drawing

/** Turn world coordinates so that the first goal is straight to the right of the puck. */
function turner() {
  const [ox, oy] = S.task.state.slice(2, 4);
  const dx = S.task.goal[0] - ox;
  const dy = S.task.goal[1] - oy;
  const d = Math.hypot(dx, dy);
  const [c, s] = [dx / d, dy / d];
  return {
    point: (x, y) => [c * (x - ox) + s * (y - oy), -s * (x - ox) + c * (y - oy)],
    vector: (x, y) => [c * x + s * y, -s * x + c * y],
    distance: d,
  };
}

/** The part of the table that every view shows, so that all views share one scale. */
function frame() {
  const turn = turner();
  const box = [Infinity, Infinity, -Infinity, -Infinity];
  const add = ([x, y], r) => {
    box[0] = Math.min(box[0], x - r);
    box[1] = Math.min(box[1], y - r);
    box[2] = Math.max(box[2], x + r);
    box[3] = Math.max(box[3], y + r);
  };
  for (const mode of MODES) {
    if (mode === "matched" && !S.third) continue;
    const run = S.runs[mode];
    for (const s of run.states) {
      add(turn.point(s[2], s[3]), OBJECT_RADIUS);
      add(turn.point(s[0], s[1]), PUSHER_RADIUS);
    }
    for (const g of run.goals) add(turn.point(...g), OBJECT_RADIUS);
  }
  if (S.change === "ice") add(turn.point(S.runs.direct.patch.x, S.runs.direct.patch.y), PATCH_RADIUS);
  return box;
}

const mix = (a, b, f) => a + (b - a) * f;

function drawView(mode) {
  const { canvas, foot, miss } = views[mode];
  const run = S.runs[mode];
  const ratio = Math.min(3, window.devicePixelRatio || 1);
  const [w, h] = [canvas.clientWidth, canvas.clientHeight];
  if (!w) return;
  if (canvas.width !== Math.round(w * ratio) || canvas.height !== Math.round(h * ratio)) {
    canvas.width = Math.round(w * ratio);
    canvas.height = Math.round(h * ratio);
  }
  const g = canvas.getContext("2d");
  g.setTransform(ratio, 0, 0, ratio, 0, 0);
  g.clearRect(0, 0, w, h);

  const turn = turner();
  const [x0, y0, x1, y1] = S.box;
  const pad = 14;
  const top = 34; // room for the tag
  const k = Math.min((w - 2 * pad) / (x1 - x0), (h - pad - top) / (y1 - y0), 1400);
  const at = ([x, y]) => [
    w / 2 + (x - (x0 + x1) / 2) * k,
    (h + top - pad) / 2 - (y - (y0 + y1) / 2) * k,
  ];
  const place = (x, y) => at(turn.point(x, y));
  const circle = (p, r, fill, stroke, width = 1.5) => {
    g.beginPath();
    g.arc(p[0], p[1], r, 0, 2 * Math.PI);
    if (fill) (g.fillStyle = fill), g.fill();
    if (stroke) (g.strokeStyle = stroke), (g.lineWidth = width), g.stroke();
  };
  const line = (points, color, width, dash = []) => {
    if (points.length < 2) return;
    g.beginPath();
    points.forEach((p, i) => (i ? g.lineTo(...p) : g.moveTo(...p)));
    g.strokeStyle = color;
    g.lineWidth = width;
    g.lineJoin = g.lineCap = "round";
    g.setLineDash(dash);
    if (dash.length) g.lineCap = "butt";
    g.stroke();
    g.setLineDash([]);
  };

  // 10 cm grid
  const [ox, oy] = at([0, 0]);
  const cell = 0.1 * k;
  g.beginPath();
  for (let x = ox % cell; x < w; x += cell) g.moveTo(x, 0), g.lineTo(x, h);
  for (let y = oy % cell; y < h; y += cell) g.moveTo(0, y), g.lineTo(w, y);
  g.strokeStyle = colors.grid;
  g.lineWidth = 1;
  g.stroke();

  const t = Math.floor(S.time);
  const f = S.time - t;
  const now = run.states[t];
  const next = run.states[Math.min(t + 1, STEPS)];
  const state = now.map((v, i) => mix(v, next[i], f));
  const changed = S.time >= run.onset && run.onset < STEPS;

  if (S.change === "ice" && (S.manual === null || S.time >= S.manual)) {
    const p = place(run.patch.x, run.patch.y);
    circle(p, PATCH_RADIUS * k, colors.ice, colors.iceLine, 1.5);
    g.fillStyle = colors.ink;
    g.font = `600 14px ${colors.font}`;
    g.textAlign = "center";
    g.fillText("ice", p[0], p[1] - PATCH_RADIUS * k + 18);
  }

  // where the goal was
  const goal = run.goals[t];
  if (goal !== run.goals[0]) {
    g.globalAlpha = 0.45;
    circle(place(...run.goals[0]), SUCCESS_RADIUS * k, null, colors.ink, 1.5);
    g.globalAlpha = 1;
  }
  // everything imagined so far, then what really happened
  const ink = colors.ink;
  let current = null;
  for (const plan of run.plans) {
    if (plan.t > S.time) break;
    current = plan;
    const from = run.states[plan.t];
    const path = [place(from[2], from[3]), ...plan.path.map((p) => place(...p))];
    plan.screen = path;
    if (plan.t + REPLAN <= S.time) {
      g.globalAlpha = 0.4;
      line(path, ink, 1.4, [4, 3]);
      g.globalAlpha = 1;
    }
  }
  const trail = run.states.slice(0, t + 1).map((s) => place(s[2], s[3]));
  trail.push(place(state[2], state[3]));
  line(trail, colors[mode], 3.5);

  const puck = place(state[2], state[3]);
  g.globalAlpha = 0.92;
  circle(puck, OBJECT_RADIUS * k, colors.puck, ink, changed && S.change === "mass" ? 4 : 1.5);
  g.globalAlpha = 1;
  // the trail stays visible through the puck
  g.save();
  g.beginPath();
  g.arc(puck[0], puck[1], OBJECT_RADIUS * k, 0, 2 * Math.PI);
  g.clip();
  g.globalAlpha = 0.55;
  line(trail, colors[mode], 3);
  g.restore();
  circle(place(...goal), Math.max(SUCCESS_RADIUS * k, 4), null, ink, 2);
  circle(puck, 3.2, ink);
  if (current && S.time < STEPS) {
    const end = current.screen[HORIZON];
    line(current.screen, ink, 2.4, [6, 4]);
    g.setLineDash([4, 4]);
    circle(end, OBJECT_RADIUS * k, null, ink, 1.4);
    g.setLineDash([]);
  }
  circle(place(state[0], state[1]), PUSHER_RADIUS * k, colors[mode], colors.table, 1.5);

  if (changed && S.change === "noise") {
    const [x, y] = place(run.seen[t][2], run.seen[t][3]);
    line([[x - 6, y - 6], [x + 6, y + 6]], ink, 2);
    line([[x - 6, y + 6], [x + 6, y - 6]], ink, 2);
  }
  const blowing = S.change === "wind" ? changed : changed && S.time < run.onset + 4;
  if (S.change === "wind" || S.change === "gust" ? blowing : false) {
    arrow(g, puck, turn.vector(...S.task.direction), OBJECT_RADIUS * k + 4, 34, ink);
  }

  // one tag in the corner says what has changed
  if (changed) {
    const c = CHANGES[S.change];
    const text = c.tag(c.format(c.show(S.strength)));
    g.font = `600 15px ${colors.font}`;
    g.textAlign = "left";
    const width = g.measureText(text).width + 16;
    g.fillStyle = ink;
    g.fillRect(10, 9, width, 25);
    g.fillStyle = colors.page;
    g.fillText(text, 18, 27);
  }

  const result = S.time >= STEPS ? outcome(run) : "";
  if (foot.textContent !== result) foot.textContent = result;
  if (miss) {
    const done = run.plans.filter((p) => p.t + HORIZON <= S.time).pop();
    const words = done ? `Last guess was off by ${missed(run, done)}` : "Dashed: the next 0.4 s, imagined";
    if (miss.textContent !== words) miss.textContent = words;
  }
}

/** How far the puck was from where the network had imagined it 0.4 s earlier. */
function missed(run, plan) {
  const [x, y] = plan.path[HORIZON - 1];
  const real = run.states[plan.t + HORIZON];
  return `${(100 * Math.hypot(real[2] - x, real[3] - y)).toFixed(1)} cm`;
}

function arrow(g, from, [dx, dy], gap, length, color) {
  const [ux, uy] = [dx, -dy];
  const a = [from[0] + ux * gap, from[1] + uy * gap];
  const b = [a[0] + ux * length, a[1] + uy * length];
  g.strokeStyle = g.fillStyle = color;
  g.lineWidth = 4;
  g.lineCap = "butt";
  g.beginPath();
  g.moveTo(...a);
  g.lineTo(...b);
  g.stroke();
  g.beginPath();
  g.moveTo(b[0] + ux * 11, b[1] + uy * 11);
  g.lineTo(b[0] - uy * 8, b[1] + ux * 8);
  g.lineTo(b[0] + uy * 8, b[1] - ux * 8);
  g.fill();
}

function outcome(run) {
  if (run.success) return "✓ Reached the goal";
  const cm = 100 * run.distance;
  if (run.distance < SUCCESS_RADIUS) return "✕ In the ring but still moving";
  const digits = Math.abs(cm - 2) < 0.05 ? 2 : 1;
  const moving = run.speed >= REST_SPEED ? ", still moving" : "";
  return `✕ Ended ${cm.toFixed(digits)} cm away${moving}`;
}

const shown = () => MODES.filter((m) => m !== "matched" || S.third);

function render() {
  if (!S.runs) return;
  shown().forEach(drawView);
  const step = Math.floor(S.time);
  $("time").value = step;
  $("time").setAttribute("aria-valuetext", `${(S.time * DT).toFixed(1)} seconds`);
  $("clock").textContent = `${(S.time * DT).toFixed(1)} s`;
  const label = S.playing ? "Pause" : S.time >= STEPS ? "Play again" : "Play";
  if ($("play").textContent !== label) $("play").textContent = label;
  $("trigger").disabled = S.manual !== Infinity || S.time >= LAST;
  $("trigger").textContent =
    S.manual === null || S.manual === Infinity ? "Change it now" : `Changed at ${(S.manual * DT).toFixed(1)} s`;
  const words = status();
  if ($("status").textContent !== words) $("status").textContent = words;
}

const list = (items) =>
  items.length < 3 ? items.join(" and ") : `${items.slice(0, -1).join(", ")} and ${items.at(-1)}`;

function status() {
  if (S.time < STEPS) {
    if (S.manual === Infinity) return "Nothing has changed yet. Press “Change it now” during the run.";
    if (still.matches && !S.playing) return "Drag the timeline or press Play to see the run.";
    return "";
  }
  if (S.manual === Infinity) {
    const n = study.no_change;
    return `Nothing changed in this run. In the study, all three modes then succeed at least 99% of the time (${n.direct}, ${n.imagine} and ${n.matched}%).`;
  }
  const modes = shown();
  const good = modes.filter((m) => S.runs[m].success);
  const bad = modes.filter((m) => !S.runs[m].success);
  const setting = tested();
  if (good.length && bad.length) {
    return `In this run, ${list(good.map((m) => SAY[m]))} reached the goal and ${list(bad.map((m) => SAY[m]))} missed.`;
  }
  const all = modes.length === 2 ? "both" : "all three";
  const first = good.length ? `In this run ${all} reached the goal.` : `In this run ${all} missed.`;
  if (!setting) return first;
  const r = setting.rates;
  if (Math.abs(r.direct.mean - r.imagine.mean) < 10) return first;
  return `${first} Over the whole study, direct succeeded ${r.direct.mean.toFixed(1)}% of the time and imagining ${r.imagine.mean.toFixed(1)}%.`;
}

// ------------------------------------------------------------------ controls

/** Everything around the views that depends on the setup, not on the time. */
function controls() {
  const c = CHANGES[S.change];
  const text = c.format(c.show(S.strength));
  document.querySelectorAll("input[name=change]").forEach((i) => (i.checked = i.value === S.change));
  if (c.more) showMore(true);
  $("change-name").textContent = c.name;
  $("change-text").textContent = c.text(text, S.task);

  const slider = $("strength");
  Object.assign(slider, { min: c.min, max: c.max, step: c.step });
  slider.value = c.show(S.strength);
  slider.setAttribute("aria-valuetext", text);
  $("strength-label").textContent = c.label;
  $("strength-value").textContent = text;

  const setting = tested();
  const example = S.manual === null && entry().settings.find((s) => `${s.seed}-${s.task_index}` === S.taskId && near(s.strength, S.strength));
  $("presets").replaceChildren(
    ...entry().settings.map((s) => {
      const b = document.createElement("button");
      b.type = "button";
      b.dataset.setting = s.name;
      b.textContent = `${s.label}: ${c.format(c.show(s.strength))}`;
      b.setAttribute("aria-pressed", String(s === example));
      return b;
    }),
  );
  $("run-kind").textContent = example
    ? "One typical run, picked by a fixed rule, not the average."
    : S.taskId.includes("r")
      ? "A new random task, not one from the study."
      : "The study’s example task, with your changes.";

  document.querySelector(`input[name=timing][value=${S.manual === null ? "study" : "manual"}]`).checked = true;
  $("timing-study").textContent =
    S.change === "ice" ? "When the puck reaches the ice, as in the study" : "Half way to the goal, as in the study";
  $("trigger").hidden = S.manual === null;
  $("third").checked = S.third;

  const count = S.third ? 3 : 2;
  $("views").style.setProperty("--count", count);
  $("views").classList.toggle("three", S.third);
  views.matched.box.hidden = !S.third;
  for (const mode of MODES) {
    const { rate, canvas } = views[mode];
    if (setting) {
      const b = document.createElement("b");
      b.textContent = `${setting.rates[mode].mean.toFixed(1)}%`;
      rate.replaceChildren(b, " success in the study");
    } else rate.textContent = "Not tested";
    canvas.setAttribute("aria-label", `${NAMES[mode]}: the robot pushes the puck to the goal. ${c.text(text, S.task)}`);
  }
  $("headline").textContent = setting ? `Study: ${setting.verdict}` : "Study: Not tested";
  results(setting);
}

function results(setting) {
  $("tested").hidden = !setting;
  $("untested").hidden = Boolean(setting);
  const c = CHANGES[S.change];
  if (!setting) {
    const values = entry().settings.map((s) => c.format(c.show(s.strength)));
    const when = S.change === "ice" ? "with the ice in place from the start" : "with the change half way";
    $("untested-text").textContent =
      `The study compared the three modes only at ${values.join(" and ")}, ${when}. Your setup is not one of those, so there are no success rates to show.`;
    return;
  }
  $("verdict").textContent = `${setting.verdict}.`;
  $("verdict-text").textContent = setting.text;
  $("bars").replaceChildren(
    ...MODES.flatMap((mode) => {
      const r = setting.rates[mode];
      const [name, bar, value] = ["span", "span", "span"].map((x) => document.createElement(x));
      name.textContent = NAMES[mode];
      bar.className = "bar";
      bar.style.setProperty("--mode", `var(--${mode})`);
      const [fill, range] = [document.createElement("i"), document.createElement("b")];
      fill.style.width = `${r.mean}%`;
      const [low, high] = [Math.max(0, r.low), Math.min(100, r.high)];
      range.style.left = `${low}%`;
      range.style.width = `${high - low}%`;
      bar.append(fill, range);
      value.className = "value";
      value.textContent = `${r.mean.toFixed(1)}%`;
      return [name, bar, value];
    }),
  );
  $("bars-note").textContent =
    `Share of runs that reached the goal: average over ${setting.models} trained models with 512 tasks each. Thin lines are 95% intervals.`;
  drawTargets();
}

const RANGE = 8; // cm shown on each side of the goal
function drawTargets() {
  const setting = tested();
  if (!ends || !setting) return;
  let index = 0;
  for (const c of study.changes) {
    for (const s of c.settings) {
      if (s === setting) {
        MODES.forEach((mode, m) => drawTarget(mode, (index * 3 + m) * study.sample * 3));
        return;
      }
      index += 1;
    }
  }
}

function drawTarget(mode, start) {
  const canvas = views[mode].target;
  const size = canvas.clientWidth;
  if (!size) return;
  const ratio = Math.min(3, window.devicePixelRatio || 1);
  canvas.width = canvas.height = Math.round(size * ratio);
  const g = canvas.getContext("2d");
  g.setTransform(ratio, 0, 0, ratio, 0, 0);
  const edge = 5;
  const k = (size / 2 - edge) / RANGE;
  const clamp = (v) => Math.max(-RANGE, Math.min(RANGE, v));
  g.fillStyle = g.strokeStyle = colors[mode];
  g.lineWidth = 1;
  for (let i = 0; i < study.sample; i++) {
    const at = start + 3 * i;
    const x = size / 2 + clamp(ends[at] / 100) * k;
    const y = size / 2 - clamp(ends[at + 1] / 100) * k;
    g.beginPath();
    g.arc(x, y, 2, 0, 2 * Math.PI);
    g.globalAlpha = ends[at + 2] ? 0.7 : 0.9;
    if (ends[at + 2]) g.fill();
    else g.stroke();
  }
  g.globalAlpha = 1;
  g.strokeStyle = colors.ink;
  g.lineWidth = 1.5;
  g.beginPath();
  g.arc(size / 2, size / 2, 2 * k, 0, 2 * Math.PI);
  g.stroke();
}

function buildViews() {
  for (const mode of MODES) {
    const box = document.createElement("figure");
    box.className = "view";
    box.style.setProperty("--mode", `var(--${mode})`);
    box.innerHTML = `<figcaption class="view-head"><strong>${NAMES[mode]}</strong><span class="view-rate"></span></figcaption>
      <canvas role="img"></canvas><div class="view-foot"><span></span>${mode === "imagine" ? '<span class="miss"></span>' : ""}</div>`;
    $("views").append(box);
    const target = document.createElement("figure");
    target.innerHTML = `<canvas role="img" aria-label="${NAMES[mode]}: where 256 study runs ended around the goal"></canvas><figcaption>${NAMES[mode]}</figcaption>`;
    $("targets").append(target);
    views[mode] = {
      box,
      canvas: box.querySelector("canvas"),
      rate: box.querySelector(".view-rate"),
      foot: box.querySelector(".view-foot span"),
      miss: box.querySelector(".miss"),
      target: target.querySelector("canvas"),
    };
  }
}

function buildPicker() {
  for (const [id, c] of Object.entries(CHANGES)) {
    const label = document.createElement("label");
    label.innerHTML = `<input type="radio" name="change" value="${id}">${c.name}${c.story ? ` <span>${c.story}</span>` : ""}`;
    label.hidden = Boolean(c.more);
    $(c.story ? "stories" : "chips").append(label);
  }
  const more = document.createElement("button");
  more.type = "button";
  more.id = "more";
  more.textContent = "More";
  more.setAttribute("aria-expanded", "false");
  $("chips").insertBefore(more, document.querySelector("input[value=shove]").parentElement);
}

function showMore(open) {
  $("more").hidden = open; // both options stay visible once asked for
  document.querySelectorAll("input[name=change]").forEach((i) => {
    if (CHANGES[i.value].more) i.parentElement.hidden = !open;
  });
}

function readColors() {
  const css = getComputedStyle(document.documentElement);
  const v = (name) => css.getPropertyValue(`--${name}`).trim();
  colors = Object.fromEntries(["direct", "imagine", "matched", "page", "table", "grid", "ink", "puck", "ice"].map((n) => [n, v(n)]));
  colors.iceLine = v("ice-line");
  colors.font = getComputedStyle(document.body).fontFamily;
  $("theme").textContent = document.documentElement.dataset.theme === "dark" ? "Light mode" : "Dark mode";
  $("theme").setAttribute("aria-label", `Switch to ${$("theme").textContent.toLowerCase()}`);
}

function setTheme(theme, save) {
  document.documentElement.dataset.theme = theme;
  if (save) {
    try {
      localStorage.setItem("theme", theme);
    } catch {
      // The choice is not kept when storage is blocked.
    }
  }
  readColors();
  render();
  drawTargets();
}

function listen() {
  document.querySelector(".picker").addEventListener("change", (e) => {
    open(e.target.value);
    update();
  });
  $("more").addEventListener("click", () => {
    showMore(true);
    document.querySelector("input[value=shove]").focus();
  });
  $("play").addEventListener("click", () => {
    if (S.playing) S.playing = false;
    else {
      if (S.time >= STEPS) S.time = 0;
      S.wait = 0;
      S.playing = Boolean(S.runs);
    }
    render();
    tick.start();
  });
  $("restart").addEventListener("click", () => {
    if (S.manual !== null) S.manual = Infinity; // wait for the visitor again
    update().then(playNow);
  });
  $("time").addEventListener("input", (e) => {
    S.playing = false;
    S.time = +e.target.value;
    render();
  });
  $("trigger").addEventListener("click", () => {
    const step = Math.max(REPLAN, (Math.floor(S.time / REPLAN) + 1) * REPLAN);
    if (S.manual !== Infinity || step > LAST) return;
    S.manual = step;
    update({ play: S.playing, keepTime: true });
  });
  $("strength").addEventListener("input", (e) => {
    const c = CHANGES[S.change];
    S.strength = c.take(+e.target.value);
    // Land exactly on a tested strength when the slider shows the same number.
    const hit = entry().settings.find((s) => c.format(c.show(s.strength)) === c.format(c.show(S.strength)));
    if (hit) S.strength = hit.strength;
    if (S.manual !== null) S.manual = Infinity;
    update();
  });
  $("presets").addEventListener("click", (e) => {
    const name = e.target.dataset.setting;
    if (!name) return;
    open(S.change, name);
    update();
    document.querySelector(`[data-setting="${name}"]`)?.focus();
  });
  document.querySelectorAll("input[name=timing]").forEach((i) =>
    i.addEventListener("change", () => {
      S.manual = i.value === "manual" ? Infinity : null;
      update().then(i.value === "manual" ? toStage : undefined);
    }),
  );
  $("third").addEventListener("change", (e) => {
    S.third = e.target.checked;
    controls();
    if (S.runs) S.box = frame();
    history.replaceState(null, "", setupHash());
    render();
  });
  $("new-task").addEventListener("click", () => {
    useTask(`${S.model}-r${Math.floor(Math.random() * 1e9)}`);
    if (S.manual !== null) S.manual = Infinity;
    update().then(toStage);
  });
  $("share").addEventListener("click", async () => {
    const link = location.href.split("#")[0] + setupHash();
    try {
      await navigator.clipboard.writeText(link);
      $("share-note").textContent = "Link copied.";
    } catch {
      $("share-note").textContent = `Copy this link: ${link}`;
    }
    setTimeout(() => ($("share-note").textContent.startsWith("Link") ? ($("share-note").textContent = "") : null), 4000);
  });
  $("theme").addEventListener("click", () =>
    setTheme(document.documentElement.dataset.theme === "dark" ? "light" : "dark", true),
  );
  matchMedia("(prefers-color-scheme: dark)").addEventListener("change", (e) => {
    let saved = null;
    try {
      saved = localStorage.getItem("theme");
    } catch {
      // Follow the system.
    }
    if (!saved) setTheme(e.matches ? "dark" : "light", false);
  });
  window.addEventListener("hashchange", () => {
    readHash();
    update();
  });
  new ResizeObserver(() => {
    render();
    drawTargets();
  }).observe(document.querySelector("main"));
}

/** After an explicit Restart the run plays, also with reduced motion, because it was asked for. */
function playNow() {
  if (!S.runs) return;
  S.time = 0;
  S.wait = 0;
  S.playing = true;
  render();
  tick.start();
}

/** Bring the views back on screen when a control below them starts a new run. */
function toStage() {
  const box = $("stage").getBoundingClientRect();
  if (box.top < -60 || $("views").getBoundingClientRect().bottom > innerHeight + 200) {
    $("stage").scrollIntoView({ behavior: still.matches ? "auto" : "smooth", block: "start" });
  }
}

async function main() {
  buildViews();
  buildPicker();
  readColors();
  study = await get("data/study.json", "json");
  readHash();
  listen();
  await update();
  document.fonts?.ready.then(() => render());
  ends = new Int16Array(await get("data/endpoints.bin", "arrayBuffer"));
  drawTargets();
}

main().catch((error) => {
  $("status").textContent = "The demo did not load. Check the connection and reload the page.";
  console.error(error);
});

