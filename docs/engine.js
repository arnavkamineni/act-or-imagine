// The study's simulator and network, ported from toywam/sim.py, data.py, model.py and changes.py.
// Plain ES module: the page and the Node parity check load this same file.

export const STEPS = 70;
export const DT = 0.05;
export const REPLAN = 4;
export const HORIZON = 8;
export const OBJECT_RADIUS = 0.05;
export const PUSHER_RADIUS = 0.02;
export const SUCCESS_RADIUS = 0.02;
export const REST_SPEED = 0.05;
export const PATCH_RADIUS = 0.1;
export const NOMINAL = { friction: 0.3, mass: 1 };

const HISTORY = 12;
const TOKEN = 11; // 8 state values, 2 of the previous action, 1 flag
const POS = 0.1;
const VEL = 0.4;
const ACT = 0.8;
const PATCH_AT = 0.85;
const GUST_STEPS = 4;
const VELOCITY_NOISE = 4;
const GRAVITY = 9.81;
const SUBSTEPS = 25;
const CONTACT = OBJECT_RADIUS + PUSHER_RADIUS;
const f32 = Math.fround;

// ---------------------------------------------------------------- simulator

/** One control step. `s` is [pusher xy, object xy, pusher velocity, object velocity]. */
export function step(s, command, friction, mass, force = null, patch = null) {
  const dt = DT / SUBSTEPS;
  const scale = Math.min(1, 3 / Math.max(Math.sqrt(command[0] ** 2 + command[1] ** 2), 1e-12));
  const cx = command[0] * scale;
  const cy = command[1] * scale;
  let [px, py, ox, oy, pvx, pvy, ovx, ovy] = s;
  const inv = 1 / mass;
  const fx = force ? force[0] : 0;
  const fy = force ? force[1] : 0;
  for (let i = 0; i < SUBSTEPS; i++) {
    let sx = 15 * (cx - pvx);
    let sy = 15 * (cy - pvy);
    const limit = Math.min(1, 40 / Math.max(Math.sqrt(sx * sx + sy * sy), 1e-12));
    sx *= limit;
    sy *= limit;
    const dx = ox - px;
    const dy = oy - py;
    const dist = Math.sqrt(dx * dx + dy * dy);
    const nx = dx / Math.max(dist, 1e-9);
    const ny = dy / Math.max(dist, 1e-9);
    const depth = CONTACT - dist;
    let push = 0;
    if (depth > 0) {
      const closing = (pvx - ovx) * nx + (pvy - ovy) * ny;
      push = Math.max(4000 * depth + 60 * closing, 0);
    }
    pvx += dt * (sx - push * nx);
    pvy += dt * (sy - push * ny);
    ovx += dt * (push * nx + fx) * inv;
    ovy += dt * (push * ny + fy) * inv;
    let mu = friction;
    if (patch && (ox - patch.x) ** 2 + (oy - patch.y) ** 2 < PATCH_RADIUS ** 2) mu = patch.friction;
    const speed = Math.sqrt(ovx * ovx + ovy * ovy);
    const keep = Math.max(speed - mu * GRAVITY * dt, 0) / Math.max(speed, 1e-12);
    ovx *= keep;
    ovy *= keep;
    px += dt * pvx;
    py += dt * pvy;
    ox += dt * ovx;
    oy += dt * ovy;
  }
  return [px, py, ox, oy, pvx, pvy, ovx, ovy];
}

// ------------------------------------------------------------------ network

const WIDTH = 64;
const HEADS = 4;
const HEAD = WIDTH / HEADS;

/** Unpack a weight file: every tensor as little-endian float32, in the order of `layout`. */
export function readModel(buffer, layout) {
  const all = new Float32Array(buffer);
  const weights = {};
  let at = 0;
  for (const [name, size] of layout) {
    weights[name] = all.subarray(at, at + size);
    at += size;
  }
  if (at !== all.length) throw new Error("The weight file does not fit the network.");
  return weights;
}

/** y = x W' + b for `rows` rows. */
function linear(x, rows, inputs, w, b, outputs) {
  const y = new Float64Array(rows * outputs);
  for (let r = 0; r < rows; r++) {
    for (let o = 0; o < outputs; o++) {
      let sum = b[o];
      const wo = o * inputs;
      const xr = r * inputs;
      for (let i = 0; i < inputs; i++) sum += w[wo + i] * x[xr + i];
      y[r * outputs + o] = sum;
    }
  }
  return y;
}

function layerNorm(x, rows, w, b) {
  const y = new Float64Array(x.length);
  for (let r = 0; r < rows; r++) {
    const at = r * WIDTH;
    let mean = 0;
    for (let i = 0; i < WIDTH; i++) mean += x[at + i];
    mean /= WIDTH;
    let variance = 0;
    for (let i = 0; i < WIDTH; i++) variance += (x[at + i] - mean) ** 2;
    const scale = 1 / Math.sqrt(variance / WIDTH + 1e-5);
    for (let i = 0; i < WIDTH; i++) y[at + i] = (x[at + i] - mean) * scale * w[i] + b[i];
  }
  return y;
}

function block(x, n, m, name) {
  const normed = layerNorm(x, n, m[`${name}.norm1.weight`], m[`${name}.norm1.bias`]);
  const qkv = linear(normed, n, WIDTH, m[`${name}.qkv.weight`], m[`${name}.qkv.bias`], 3 * WIDTH);
  const mixed = new Float64Array(n * WIDTH);
  const scores = new Float64Array(n);
  for (let h = 0; h < HEADS; h++) {
    for (let a = 0; a < n; a++) {
      const q = a * 3 * WIDTH + h * HEAD;
      let top = -Infinity;
      for (let b = 0; b < n; b++) {
        const k = b * 3 * WIDTH + WIDTH + h * HEAD;
        let dot = 0;
        for (let i = 0; i < HEAD; i++) dot += qkv[q + i] * qkv[k + i];
        scores[b] = dot / Math.sqrt(HEAD);
        top = Math.max(top, scores[b]);
      }
      let total = 0;
      for (let b = 0; b < n; b++) total += scores[b] = Math.exp(scores[b] - top);
      for (let b = 0; b < n; b++) {
        const share = scores[b] / total;
        const v = b * 3 * WIDTH + 2 * WIDTH + h * HEAD;
        for (let i = 0; i < HEAD; i++) mixed[a * WIDTH + h * HEAD + i] += share * qkv[v + i];
      }
    }
  }
  const attended = linear(mixed, n, WIDTH, m[`${name}.out.weight`], m[`${name}.out.bias`], WIDTH);
  const y = new Float64Array(x.length);
  for (let i = 0; i < x.length; i++) y[i] = x[i] + attended[i];
  const second = layerNorm(y, n, m[`${name}.norm2.weight`], m[`${name}.norm2.bias`]);
  const wide = linear(second, n, WIDTH, m[`${name}.mlp.0.weight`], m[`${name}.mlp.0.bias`], 256);
  for (let i = 0; i < wide.length; i++) wide[i] = Math.max(wide[i], 0);
  const out = linear(wide, n, 256, m[`${name}.mlp.2.weight`], m[`${name}.mlp.2.bias`], WIDTH);
  for (let i = 0; i < y.length; i++) y[i] += out[i];
  return y;
}

/** Run the transformer and return its output at the two query slots. */
function run(m, ctx, given, query) {
  const patches = linear(ctx.history, 4, 36, m["embed_history.weight"], m["embed_history.bias"], WIDTH);
  for (let i = 0; i < patches.length; i++) patches[i] += m.history_pos[i];
  const goal = linear([ctx.goal], 1, 1, m["embed_goal.weight"], m["embed_goal.bias"], WIDTH);
  const n = given ? 9 : 7;
  let x = new Float64Array(n * WIDTH);
  x.set(patches, 0);
  x.set(goal, 4 * WIDTH);
  if (given) x.set(given, 5 * WIDTH);
  x.set(query, (n - 2) * WIDTH);
  x = block(x, n, m, "blocks.0");
  x = block(x, n, m, "blocks.1");
  return layerNorm(x.subarray((n - 2) * WIDTH), 2, m["norm.weight"], m["norm.bias"]);
}

const readActions = (m, x) => linear(x, 2, WIDTH, m["action_head.weight"], m["action_head.bias"], 8);

function act(m, ctx) {
  return readActions(m, run(m, ctx, null, m.action_query));
}

function imagine(m, ctx) {
  const x = run(m, ctx, null, m.future_query);
  return linear(x, 2, WIDTH, m["future_head.weight"], m["future_head.bias"], 32);
}

function inverse(m, ctx, future) {
  const given = linear(future, 2, 32, m["embed_future.weight"], m["embed_future.bias"], WIDTH);
  for (let i = 0; i < given.length; i++) given[i] += m.future_given[i];
  return readActions(m, run(m, ctx, given, m.action_query));
}

/** What the model sees at step t: recent states and actions, in a frame that faces the goal. */
function makeContext(states, actions, goal, t) {
  const now = states[t];
  const origin = [now[2], now[3]];
  const gx = goal[0] - origin[0];
  const gy = goal[1] - origin[1];
  const distance = Math.sqrt(gx * gx + gy * gy);
  const c = gx / Math.max(distance, 1e-6);
  const s = gy / Math.max(distance, 1e-6);
  const turn = (x, y) => [c * x + s * y, -s * x + c * y];
  const history = new Float64Array(HISTORY * (TOKEN + 1));
  const length = Math.min(t + 1, HISTORY);
  for (let row = 0; row < HISTORY; row++) {
    const age = HISTORY - 1 - row;
    if (age >= length) continue;
    const st = states[t - age];
    const at = row * (TOKEN + 1);
    const values = [
      ...turn(st[0] - origin[0], st[1] - origin[1]).map((v) => v / POS),
      ...turn(st[2] - origin[0], st[3] - origin[1]).map((v) => v / POS),
      ...turn(st[4], st[5]).map((v) => v / VEL),
      ...turn(st[6], st[7]).map((v) => v / VEL),
    ];
    history.set(values, at);
    if (age < length - 1) {
      history.set(turn(...actions[t - age - 1]).map((v) => v / ACT), at + 8);
      history[at + 10] = 1;
    }
    history[at + 11] = 1; // this row is visible
  }
  return { history, goal: distance / POS, origin, c, s };
}

/** Actions for the next steps and, when imagining, the predicted object and pusher path. */
export function plan(m, mode, factor, states, actions, goal, t) {
  const ctx = makeContext(states, actions, goal, t);
  const back = (x, y) => [ctx.c * x - ctx.s * y, ctx.s * x + ctx.c * y];
  let raw;
  let imagined = null;
  if (mode === "imagine") {
    const future = imagine(m, ctx);
    raw = inverse(m, ctx, future);
    imagined = [];
    for (let k = 0; k < HORIZON; k++) {
      const [x, y] = back(future[k * 8 + 2] * POS, future[k * 8 + 3] * POS);
      imagined.push([x + ctx.origin[0], y + ctx.origin[1]]);
    }
  } else {
    raw = act(m, ctx);
  }
  const scale = mode === "matched" ? factor : 1;
  const chunk = [];
  for (let k = 0; k < REPLAN; k++) {
    const [x, y] = back(raw[2 * k] * ACT, raw[2 * k + 1] * ACT);
    chunk.push([scale * f32(x), scale * f32(y)]);
  }
  return { chunk, imagined };
}

// ------------------------------------------------------------------- changes

/**
 * One whole run.
 *
 * task    { state, goal, direction, side, against, noise }: fixed before any mode runs
 * change  { kind, strength }: kind "none", or one of the ten in the page
 * manual  null: the study's timing, at the first replanning step past half way.
 *         A number: the change begins at that step instead. Infinity: it never begins.
 */
export function rollout(m, mode, factor, task, change, manual = null) {
  const { kind, strength } = change;
  let state = task.state.slice();
  const first = task.goal;
  let goal = first.slice();
  const initial = Math.hypot(goal[0] - state[2], goal[1] - state[3]);
  const center = [
    state[2] + PATCH_AT * (goal[0] - state[2]),
    state[3] + PATCH_AT * (goal[1] - state[3]),
  ];
  const patch = { x: center[0], y: center[1], friction: NOMINAL.friction - strength };
  const inPatch = (s) => (s[2] - patch.x) ** 2 + (s[3] - patch.y) ** 2 < PATCH_RADIUS ** 2;

  let onset = STEPS;
  let friction = NOMINAL.friction;
  let mass = NOMINAL.mass;
  let chunk;
  const states = [];
  const seen = [];
  const commands = [];
  const actions = [];
  const executed = [];
  const goals = [];
  const plans = [];

  for (let t = 0; t <= STEPS; t++) {
    const laid = kind === "ice" && (manual === null || t >= manual);
    let fire = false;
    if (kind === "ice") {
      if (onset === STEPS && laid && inPatch(state)) onset = t;
    } else if (kind !== "none" && onset === STEPS && t < STEPS) {
      if (manual !== null) fire = t === manual;
      else if (t % REPLAN === 0) {
        fire = Math.hypot(first[0] - state[2], first[1] - state[3]) <= 0.5 * initial;
      }
      if (fire) onset = t;
    }
    const active = t >= onset && onset < STEPS;
    if (fire && kind === "shove") {
      const d = Math.max(Math.hypot(goal[0] - state[2], goal[1] - state[3]), 1e-9);
      const ux = (goal[0] - state[2]) / d;
      const uy = (goal[1] - state[3]) / d;
      const push = task.against ? [-ux, -uy] : [-uy * task.side, ux * task.side];
      state = state.slice();
      state[6] += strength * push[0];
      state[7] += strength * push[1];
    }
    if (fire && kind === "goal") {
      goal = [0, 1].map((i) => goal[i] + (strength / 100) * task.direction[i]);
    }
    if (fire && kind === "friction") friction = strength;
    if (fire && kind === "mass") mass = strength;

    goals.push(goal);
    states.push(state);
    // The study keeps its log in single precision, and the model reads that log.
    const shown = state.map((v, i) =>
      kind === "noise" && active
        ? f32(v + (strength / 100) * task.noise[t][i] * (i < 4 ? 1 : VELOCITY_NOISE))
        : f32(v),
    );
    seen.push(shown);
    if (t === STEPS) break;

    const k = t % REPLAN;
    if (k === 0) {
      const next = plan(m, mode, factor, seen, actions, goal.map(f32), t);
      chunk = next.chunk;
      if (next.imagined) plans.push({ t, path: next.imagined });
    }
    commands.push(chunk[k]);
    actions.push(chunk[k].map(f32));
    let command = chunk[k];
    if (active && kind === "delay") {
      const source = t - strength;
      if (source >= onset) command = commands[source];
      else command = onset > 0 ? commands[onset - 1] : [0, 0];
    }
    if (active && kind === "motor") command = command.map((v) => (1 - strength) * v);
    executed.push(command);
    const blowing = active && (kind === "wind" || (kind === "gust" && t < onset + GUST_STEPS));
    const force = blowing ? task.direction.map((v) => strength * v) : null;
    state = step(state, command, friction, mass, force, laid ? patch : null);
  }

  const end = states[STEPS];
  const distance = Math.hypot(f32(end[2]) - f32(goal[0]), f32(end[3]) - f32(goal[1]));
  const speed = Math.hypot(f32(end[6]), f32(end[7]));
  return {
    states, seen, commands, executed, goals, plans, onset, patch, distance, speed,
    success: distance < SUCCESS_RADIUS && speed < REST_SPEED,
  }; // prettier-ignore
}

// --------------------------------------------------------------------- tasks

/** Small seeded generator (mulberry32), so that a link reproduces the same new task. */
export function random(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** A new task from the same distribution as the study's (sample_tasks in toywam/sim.py). */
export function newTask(seed) {
  const next = random(seed);
  const uniform = (low, high) => low + (high - low) * next();
  const obj = [uniform(-0.1, 0.1), uniform(-0.1, 0.1)];
  const heading = uniform(-Math.PI, Math.PI);
  const distance = uniform(0.25, 0.45);
  const goal = [obj[0] + distance * Math.cos(heading), obj[1] + distance * Math.sin(heading)];
  const bearing = heading + Math.PI + uniform(-Math.PI / 2, Math.PI / 2);
  const radius = CONTACT + uniform(0.02, 0.1);
  const pusher = [obj[0] + radius * Math.cos(bearing), obj[1] + radius * Math.sin(bearing)];
  const angle = uniform(-Math.PI, Math.PI);
  const normal = () => Math.sqrt(-2 * Math.log(1 - next())) * Math.cos(2 * Math.PI * next());
  return {
    state: [...pusher, ...obj, 0, 0, 0, 0],
    goal,
    direction: [Math.cos(angle), Math.sin(angle)],
    side: next() < 0.5 ? -1 : 1,
    against: next() < 0.5,
    noise: Array.from({ length: STEPS + 1 }, () => Array.from({ length: 8 }, normal)),
  };
}
