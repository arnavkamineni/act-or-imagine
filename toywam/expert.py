"""Scripted demonstrator that is told the true friction and mass."""

import numpy as np

from .sim import CONFIG, GRAVITY, OBJECT, OBJECT_VEL, PUSHER, SimConfig, clip_norm

PUSH_SPEED = 0.5
MIN_PUSH_SPEED = 0.05
TRAVEL_SPEED = 0.5
CLEARANCE = 0.02  # gap kept while circling the object
STOP_DISTANCE = 0.008
PUSH_CONE = np.deg2rad(20)


def expert_action(
    state: np.ndarray,
    goal: np.ndarray,
    friction: np.ndarray,
    mass: np.ndarray,
    cfg: SimConfig = CONFIG,
) -> np.ndarray:
    """Circle behind the object, push it, and let go early enough for it to coast in."""
    to_goal = goal - state[:, OBJECT]
    distance = np.linalg.norm(to_goal, axis=1)
    forward = to_goal / np.maximum(distance, 1e-9)[:, None]
    left = np.stack([-forward[:, 1], forward[:, 0]], 1)

    rel = state[:, PUSHER] - state[:, OBJECT]
    along, across = (rel * forward).sum(1), (rel * left).sum(1)
    radius = np.hypot(along, across)
    # Bearing of the pusher measured from the point directly behind the object.
    bearing = np.arctan2(-across, -along)

    # Circle: servo the radius, and swing the bearing to zero.
    radial = rel / np.maximum(radius, 1e-9)[:, None]
    tangent = np.stack([-radial[:, 1], radial[:, 0]], 1)
    radial_speed = 5.0 * (cfg.contact_distance + CLEARANCE - radius)
    tangent_speed = -np.clip(6.0 * bearing, -5, 5) * radius
    circle = radial_speed[:, None] * radial + tangent_speed[:, None] * tangent
    circle = clip_norm(circle, TRAVEL_SPEED)

    # Push: never faster than the speed from which friction would stop the object at
    # the goal after one more control step at that speed.
    decel = friction * GRAVITY
    held = decel * cfg.control_dt
    speed = np.sqrt(held**2 + 2 * decel * distance) - held
    speed = np.clip(speed, MIN_PUSH_SPEED, PUSH_SPEED)
    touching = radius < cfg.contact_distance + 0.003
    push = speed[:, None] * forward - (8.0 * across)[:, None] * left
    # The servo sags under load, so add the sag back along the line of contact.
    push -= np.where(touching, decel * mass / cfg.servo_gain, 0.0)[:, None] * radial

    # Let go: friction alone will carry the object to (or past) the goal.
    v_obj = (state[:, OBJECT_VEL] * forward).sum(1)
    coasting = (np.maximum(v_obj, 0) ** 2 / (2 * decel) >= distance) | (distance < STOP_DISTANCE)

    action = np.where((np.abs(bearing) < PUSH_CONE)[:, None], push, circle)
    action = np.where(coasting[:, None], 0.0, action)
    return clip_norm(action, cfg.max_speed)
