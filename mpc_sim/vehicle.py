"""Kinematic bicycle geometry shared by the plant and MPC."""

from math import cos, pi, sin, tan

from .model import Pose


def travel(speed: float, acceleration: float, dt: float, limit: float) -> tuple[float, float]:
    """Return signed rear-axle travel and speed after one bounded acceleration step."""
    unconstrained_speed = speed + acceleration * dt
    end_speed = max(-limit, min(limit, unconstrained_speed))
    if end_speed == unconstrained_speed or acceleration == 0:
        return (speed + end_speed) * dt / 2, end_speed

    time_to_limit = (end_speed - speed) / acceleration
    distance = (speed + end_speed) * time_to_limit / 2
    return distance + end_speed * (dt - time_to_limit), end_speed


def turn_arc(pose: Pose, distance: float, steer: float, wheelbase: float) -> Pose:
    """Advance the body center by integrating the arc of the rear axle."""
    turn = distance * tan(steer) / wheelbase
    half = turn / 2
    displacement = distance * sin(half) / half if half else distance
    middle = pose.yaw + half
    yaw = pose.yaw + turn
    rear_offset = wheelbase / 2
    return Pose(
        pose.x + displacement * cos(middle) + rear_offset * (cos(yaw) - cos(pose.yaw)),
        pose.y + displacement * sin(middle) + rear_offset * (sin(yaw) - sin(pose.yaw)),
        (yaw + pi) % (2 * pi) - pi,
    )

