// node --test tests/engine.test.mjs
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { DT, STEPS, newTask, readModel, rollout, step } from "../docs/engine.js";

const data = new URL("../docs/data/", import.meta.url);
const study = JSON.parse(readFileSync(new URL("study.json", data)));
const file = readFileSync(new URL("models/13.bin", data));
const model = readModel(file.buffer.slice(file.byteOffset, file.byteOffset + file.length), study.layout);
const factor = study.factors[13];
const run = (task, kind, strength, manual, mode = "direct") =>
  rollout(model, mode, factor, task, { kind, strength }, manual);
const KINDS = { motor: 0.66, friction: 0.1, mass: 2.8, gust: 7.5, wind: 2.6, delay: 2, goal: 70, shove: 1.6, noise: 1.2 };

test("friction slows a free puck by mu g t", () => {
  const end = step([-5, 0, 0, 0, 0, 0, 0.5, 0], [0, 0], 0.3, 1);
  assert.ok(Math.abs(end[6] - (0.5 - 0.3 * 9.81 * DT)) < 1e-9);
});

test("the same seed gives the same task, and tasks look like the study's", () => {
  assert.deepEqual(newTask(5), newTask(5));
  assert.notDeepEqual(newTask(5).state, newTask(6).state);
  for (let seed = 0; seed < 200; seed++) {
    const { state, goal, direction } = newTask(seed);
    const away = Math.hypot(goal[0] - state[2], goal[1] - state[3]);
    const gap = Math.hypot(state[0] - state[2], state[1] - state[3]);
    assert.ok(away >= 0.25 && away <= 0.45 && gap >= 0.09 && gap <= 0.17);
    assert.ok(Math.abs(Math.hypot(...direction) - 1) < 1e-12);
  }
});

test("triggering at the study's moment gives exactly the study's run", () => {
  for (const [kind, strength] of Object.entries(KINDS)) {
    const auto = run(newTask(3), kind, strength, null);
    assert.ok(auto.onset < STEPS);
    assert.deepEqual(run(newTask(3), kind, strength, auto.onset).states, auto.states);
  }
});

test("a triggered change alters nothing before it, and something after", () => {
  for (const [kind, strength] of Object.entries({ ...KINDS, ice: 0.22 })) {
    const plain = run(newTask(8), kind, strength, Infinity);
    const changed = run(newTask(8), kind, strength, 16);
    assert.deepEqual(changed.states.slice(0, 16), plain.states.slice(0, 16));
    assert.notDeepEqual(changed.states, plain.states);
  }
});

test("a change that never comes is the same as no change", () => {
  const plain = run(newTask(2), "none", 0, null);
  for (const [kind, strength] of Object.entries({ ...KINDS, ice: 0.22 })) {
    assert.deepEqual(run(newTask(2), kind, strength, Infinity).states, plain.states);
  }
});

test("only imagine mode draws a predicted path, one per plan", () => {
  assert.equal(run(newTask(1), "none", 0, null).plans.length, 0);
  const { plans } = run(newTask(1), "none", 0, null, "imagine");
  assert.equal(plans.length, 18);
  assert.ok(plans.every((p) => p.path.length === 8));
});

test("the shipped examples end the way the demo file says", () => {
  const demo = JSON.parse(readFileSync(new URL("../results/changes/demo.json", import.meta.url)));
  const names = { mild: 0, strong: 1 };
  for (const change of demo.changes) {
    const shipped = study.changes.find((c) => c.id === change.id);
    for (const [level, i] of Object.entries(names)) {
      const s = shipped.settings[i];
      const seed = String(s.seed).padStart(2, "0");
      const bytes = readFileSync(new URL(`models/${seed}.bin`, data));
      const own = readModel(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.length), study.layout);
      for (const [mode, expected] of Object.entries(change.settings[level].examples)) {
        const got = rollout(own, mode, study.factors[s.seed], s.task, { kind: change.id, strength: s.strength });
        const where = `${change.id} ${level} ${mode}`;
        assert.equal(got.success, expected.success, where);
        assert.equal(got.onset, expected.change_begins_at_step, where);
        // Rounding alone moves one of these runs by 0.05 cm; Python does the same to itself.
        assert.ok(Math.abs(100 * got.distance - expected.final_distance_cm) < 0.1, where);
      }
    }
  }
});
