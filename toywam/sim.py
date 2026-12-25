"""Batched 2D pushing simulator.

A force-limited disc pusher shoves a second disc across a table with Coulomb
friction. Contact between the discs is frictionless and nearly inelastic, so
the object never spins and its state is just position and velocity.

State layout, shape (N, 8): pusher xy, object xy, pusher velocity, object velocity.
Actions, shape (N, 2): commanded pusher velocity in m/s.
"""

from dataclasses import dataclass

import numpy as np

GRAVITY = 9.81
PUSHER, OBJECT, PUSHER_VEL, OBJECT_VEL = (slice(i, i + 2) for i in (0, 2, 4, 6))
STATE_DIM = 8
ACTION_DIM = 2


@dataclass(frozen=True)
class SimConfig:
    control_dt: float = 0.05
    substeps: int = 25
    object_radius: float = 0.05
    pusher_radius: float = 0.02
    pusher_mass: float = 1.0
    servo_gain: float = 15.0  # N per m/s of velocity error
    max_force: float = 40.0
    max_speed: float = 3.0  # clip on the commanded speed
    contact_stiffness: float = 4000.0
    contact_damping: float = 60.0

    @property
    def contact_distance(self) -> float:
        return self.object_radius + self.pusher_radius


CONFIG = SimConfig()


@dataclass(frozen=True)
class IcePatch:
    """A disc on the table with its own friction."""

    center: np.ndarray  # (N, 2)
    radius: float
    friction: float

    def contains(self, position: np.ndarray) -> np.ndarray:
        return ((position - self.center) ** 2).sum(1) < self.radius**2


def clip_norm(vec: np.ndarray, limit: float) -> np.ndarray:
    """Scale rows of `vec` down so that no row is longer than `limit`."""
    norm = np.linalg.norm(vec, axis=-1, keepdims=True)
    return vec * np.minimum(1.0, limit / np.maximum(norm, 1e-12))


def step(
    state: np.ndarray,
    action: np.ndarray,
    friction: np.ndarray,
    mass: np.ndarray,
    cfg: SimConfig = CONFIG,
    force: np.ndarray | None = None,
    patch: IcePatch | None = None,
) -> np.ndarray:
    """Advance every environment by one control step and return the new state.

    `force` (N, 2) in newtons pushes on the object throughout the step. Inside `patch`
    the object feels the friction of the patch; outside, `friction`.
    """
    dt = cfg.control_dt / cfg.substeps
    command = clip_norm(action, cfg.max_speed)
    pusher, obj = state[:, PUSHER].copy(), state[:, OBJECT].copy()
    v_pusher, v_obj = state[:, PUSHER_VEL].copy(), state[:, OBJECT_VEL].copy()
    inv_mass = 1.0 / mass[:, None]
    friction_dv = (friction * GRAVITY * dt)[:, None]
    wind = np.zeros_like(obj) if force is None else force

    for _ in range(cfg.substeps):
        servo = clip_norm(cfg.servo_gain * (command - v_pusher), cfg.max_force)

        offset = obj - pusher
        dist = np.sqrt((offset**2).sum(1, keepdims=True))
        normal = offset / np.maximum(dist, 1e-9)
        depth = cfg.contact_distance - dist
        closing = ((v_pusher - v_obj) * normal).sum(1, keepdims=True)
        push = cfg.contact_stiffness * depth + cfg.contact_damping * closing
        contact = np.where(depth > 0, np.maximum(push, 0.0), 0.0) * normal

        v_pusher += dt * (servo - contact) / cfg.pusher_mass
        v_obj += dt * (contact + wind) * inv_mass
        if patch is not None:
            here = np.where(patch.contains(obj), patch.friction, friction)
            friction_dv = (here * GRAVITY * dt)[:, None]
        # Coulomb friction can stop the object within a substep but not reverse it.
        speed = np.sqrt((v_obj**2).sum(1, keepdims=True))
        v_obj *= np.maximum(speed - friction_dv, 0.0) / np.maximum(speed, 1e-12)

        pusher += dt * v_pusher
        obj += dt * v_obj

    return np.concatenate([pusher, obj, v_pusher, v_obj], axis=1)


def sample_tasks(
    n: int, rng: np.random.Generator, cfg: SimConfig = CONFIG
) -> tuple[np.ndarray, np.ndarray]:
    """Random start states and goals. The pusher starts roughly behind the object."""
    obj = rng.uniform(-0.1, 0.1, (n, 2))
    heading = rng.uniform(-np.pi, np.pi, n)
    distance = rng.uniform(0.25, 0.45, n)
    goal = obj + distance[:, None] * np.stack([np.cos(heading), np.sin(heading)], 1)

    bearing = heading + np.pi + rng.uniform(-np.pi / 2, np.pi / 2, n)
    radius = cfg.contact_distance + rng.uniform(0.02, 0.10, n)
    pusher = obj + radius[:, None] * np.stack([np.cos(bearing), np.sin(bearing)], 1)
    return np.concatenate([pusher, obj, np.zeros((n, 4))], axis=1), goal
