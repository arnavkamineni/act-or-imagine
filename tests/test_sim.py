import numpy as np
import pytest

from toywam.evaluate import EvalConfig, ExpertController, evaluation_tasks, rollout
from toywam.sim import CONFIG, GRAVITY, OBJECT, OBJECT_VEL, PUSHER, PUSHER_VEL, step


def make_state(pusher=(-1.0, 0.0), obj=(0.0, 0.0), v_pusher=(0.0, 0.0), v_obj=(0.0, 0.0)):
    return np.array([[*pusher, *obj, *v_pusher, *v_obj]], dtype=float)


def simulate(state, action, friction, mass, steps):
    for _ in range(steps):
        state = step(state, np.array([action]), np.array([friction]), np.array([mass]))
    return state


@pytest.mark.parametrize("friction", [0.1, 0.3, 0.75])
@pytest.mark.parametrize("mass", [0.35, 2.8])
def test_coasting_distance_matches_coulomb_friction(friction, mass):
    speed = 0.4
    end = simulate(make_state(v_obj=(speed, 0)), (0, 0), friction, mass, 40)
    expected = speed**2 / (2 * friction * GRAVITY)
    # The integrator is first order, so allow the distance covered in one substep.
    substep = CONFIG.control_dt / CONFIG.substeps
    assert end[0, 2] == pytest.approx(expected, abs=speed * substep)
    assert end[0, 6] == 0.0


def test_object_at_rest_stays_at_rest_without_contact():
    end = simulate(make_state(), (0, 0.2), 0.3, 1.0, 20)
    np.testing.assert_array_equal(end[0, OBJECT], [0, 0])


def test_free_pusher_reaches_commanded_velocity():
    end = simulate(make_state(), (-0.3, 0.1), 0.3, 1.0, 20)
    np.testing.assert_allclose(end[0, PUSHER_VEL], [-0.3, 0.1], atol=1e-3)


def test_heavier_load_slows_the_pusher_by_the_servo_sag():
    start = make_state(pusher=(-CONFIG.contact_distance, 0))
    for mass in (0.35, 1.0):
        end = simulate(start, (0.6, 0), 0.3, mass, 30)
        sag = 0.3 * mass * GRAVITY / CONFIG.servo_gain
        assert end[0, 6] == pytest.approx(0.6 - sag, abs=0.02)


def test_contact_conserves_momentum_without_friction():
    # Zero servo force: the command follows the pusher's own velocity over one short step.
    from dataclasses import replace

    cfg = replace(CONFIG, servo_gain=0.0)
    state = make_state(pusher=(-0.075, 0), v_pusher=(0.5, 0))
    for _ in range(4):
        state = step(state, np.zeros((1, 2)), np.zeros(1), np.array([2.0]), cfg)
    assert state[0, 4] * cfg.pusher_mass + state[0, 6] * 2.0 == pytest.approx(0.5, abs=1e-9)
    assert state[0, 6] > 0


def test_dynamics_are_rotation_equivariant():
    rng = np.random.default_rng(0)
    c, s = np.cos(0.7), np.sin(0.7)
    rot = np.array([[c, -s], [s, c]])
    state = make_state(pusher=(-0.08, 0.01), v_pusher=(0.2, 0))
    action = rng.normal(size=(1, 2)) * 0.1 + [0.5, 0]

    def turn(x):
        return (x.reshape(-1, 2) @ rot.T).reshape(x.shape)

    a, b = state, turn(state)
    for _ in range(10):
        a = step(a, action, np.array([0.3]), np.array([1.0]))
        b = step(b, turn(action), np.array([0.3]), np.array([1.0]))
    np.testing.assert_allclose(turn(a), b, atol=1e-9)
    assert np.linalg.norm(a[0, OBJECT]) > 0.05  # there was contact


def test_substep_is_small_enough():
    from dataclasses import replace

    fine = replace(CONFIG, substeps=CONFIG.substeps * 8)
    state = make_state(pusher=(-0.08, 0.005))
    coarse_end, fine_end = state, state
    for _ in range(12):
        args = (np.array([[0.5, 0.0]]), np.array([0.3]), np.array([0.35]))
        coarse_end = step(coarse_end, *args)
        fine_end = step(fine_end, *args, fine)
    assert np.abs(coarse_end[0, OBJECT] - fine_end[0, OBJECT]).max() < 0.003
    assert np.abs(coarse_end[0, PUSHER] - fine_end[0, PUSHER]).max() < 0.003
    assert np.isfinite(coarse_end[0, OBJECT_VEL]).all()


def test_informed_expert_solves_every_shift_and_uninformed_does_not():
    cfg = EvalConfig(replan_every=1)
    state, goal = evaluation_tasks(0, 200)

    def success(informed, shift, timing):
        run = rollout(ExpertController(informed), state, goal, shift, timing, cfg)
        return run.success(cfg).mean()

    for shift in ("friction_down", "friction_up", "mass_down", "mass_up"):
        assert success(True, shift, "mid") > 0.9
    assert success(False, "friction_down", "mid") < 0.2
