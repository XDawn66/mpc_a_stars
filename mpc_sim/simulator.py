"""Fixed-step vehicle models, sensor simulation, and autonomous control."""

from collections.abc import Callable
from math import ceil, cos, floor, pi, sin, tan
from random import Random

from . import algorithms
from .algorithms import EvaluationSample
from .vehicle import travel, turn_arc
from .model import (
    DEMO, CarControl, Control, EstimatorState, GridMap, Point, Pose, Scenario, SensorReading, Settings,
)


def integrate(pose: Pose, control: Control, dt: float) -> Pose:
    """Integrate constant speed and yaw rate over dt in world coordinates."""
    turn = control.yaw_rate * dt
    half_turn = turn / 2
    distance = control.speed * dt
    if half_turn:
        distance *= sin(half_turn) / half_turn

    direction = pose.yaw + half_turn
    return Pose(
        pose.x + distance * cos(direction),
        pose.y + distance * sin(direction),
        (pose.yaw + turn + pi) % (2 * pi) - pi,
    )


class Simulator:
    def __init__(
        self, scenario: Scenario = DEMO, settings: Settings = Settings()
    ) -> None:
        self.scenario = scenario
        self.settings = settings
        if not scenario.is_free(scenario.start.xy):
            raise ValueError("The start must have clearance for the robot.")
        if not scenario.is_free(scenario.goal):
            raise ValueError("The goal must have clearance for the robot.")
        self.reset()

    def reset(self) -> None:
        self._rng = Random(self.settings.seed)
        self.tick = 0
        self.truth = self.scenario.start
        self.applied_control = Control()
        self.applied_car_control = CarControl()
        self.steering_angle = 0.0
        self._sensor_motion = Control()
        self.collision = False
        self.reading = self._read_sensors()

    @property
    def time(self) -> float:
        return self.tick * self.settings.dt

    def _read_sensors(self) -> SensorReading:
        noise = self._rng.gauss
        return SensorReading(
            time=self.time,
            gps=(
                self.truth.x + noise(0, self.settings.gps_noise),
                self.truth.y + noise(0, self.settings.gps_noise),
            ),
            wheel_speed=(
                self._sensor_motion.speed + noise(0, self.settings.wheel_noise)
            ),
            gyro_yaw_rate=(
                self._sensor_motion.yaw_rate + noise(0, self.settings.gyro_noise)
            ),
        )

    def step(self, control: Control | CarControl) -> EvaluationSample:
        if self.settings.car is not None:
            if not isinstance(control, CarControl):
                raise ValueError("Car mode expects acceleration and front-wheel steering.")
            self._step_car(control)
        else:
            if not isinstance(control, Control):
                raise ValueError("Unicycle mode expects speed and yaw rate.")
            self._step_unicycle(control)
        self.tick += 1
        self.reading = self._read_sensors()
        return EvaluationSample(
            self.truth, self.reading, self.applied_control, self.collision
        )

    def _step_unicycle(self, control: Control) -> None:
        self.settings.check_control(control)
        dt = self.settings.dt
        distance = abs(control.speed) * dt
        slices = max(1, ceil(distance / (self.scenario.radius / 2)))
        self.collision = any(
            not self.scenario.is_free(
                integrate(self.truth, control, dt * index / slices).xy
            )
            for index in range(1, slices + 1)
        )
        self.applied_control = Control() if self.collision else control
        self.truth = integrate(self.truth, self.applied_control, dt)
        self._sensor_motion = self.applied_control

    def _step_car(self, control: CarControl) -> None:
        settings = self.settings
        car = settings.car
        assert car is not None
        car.check_control(control)
        speed = self.applied_control.speed
        dt = settings.dt
        distance, end_speed = travel(speed, control.acceleration, dt, settings.max_speed)
        slices = max(1, ceil(max(abs(speed), abs(end_speed)) * dt / (self.scenario.radius / 2)))
        sample_times = [dt * index / slices for index in range(1, slices + 1)]
        if speed * end_speed < 0:
            sample_times.append(-speed / control.acceleration)

        def pose_at(elapsed: float) -> Pose:
            arc_length, _ = travel(speed, control.acceleration, elapsed, settings.max_speed)
            return turn_arc(self.truth, arc_length, control.steering_angle, car.wheelbase)

        self.steering_angle = control.steering_angle
        self.collision = any(not self.scenario.is_free(pose_at(t).xy) for t in sample_times)
        if self.collision:
            self.applied_control = Control()
            self.applied_car_control = CarControl(0.0, self.steering_angle)
            self._sensor_motion = Control()
            return

        self.truth = pose_at(dt)
        curvature = tan(control.steering_angle) / car.wheelbase
        self.applied_control = Control(end_speed, end_speed * curvature)
        self.applied_car_control = control
        self._sensor_motion = Control(distance / dt, distance * curvature / dt)


class NoRouteError(RuntimeError):
    """The planner did not yield a route from its current start."""


class Autonomy:
    """Connect the hooks in sensing, planning, and control order."""

    def __init__(self, simulator: Simulator) -> None:
        self.simulator = simulator
        self.grid = simulator.scenario.grid()
        self.reset()

    def reset(self) -> None:
        sim = self.simulator
        self.estimator_state = EstimatorState(
            sim.scenario.start, sim.settings.initial_covariance
        )
        self.path: tuple[Point, ...] = ()
        self.prediction: tuple[Pose, ...] = ()
        self._estimate_tick: int | None = None

    @property
    def estimate(self) -> Pose | None:
        """Expose a pose for display once the estimator has returned an update."""
        if self._estimate_tick is None:
            return None
        return self.estimator_state.pose

    def update_estimate(self) -> EstimatorState:
        sim = self.simulator
        if self._estimate_tick == sim.tick:
            return self.estimator_state

        dt = 0.0 if self._estimate_tick is None else sim.time - (
            self._estimate_tick * sim.settings.dt
        )
        self.estimator_state = algorithms.estimate_state(
            self.estimator_state, sim.reading, sim.applied_control, dt,
            settings=sim.settings if sim.settings.car is not None else None,
        )
        self._estimate_tick = sim.tick
        return self.estimator_state

    def command(self) -> Control | CarControl:
        self.prediction = ()
        control, self.prediction = self.prepare_command()()
        return control

    def prepare_command(self) -> Callable[[], tuple[Control | CarControl, tuple[Pose, ...]]]:
        """Prepare a solver call using immutable data from the current tick."""
        sim = self.simulator
        estimate = self.update_estimate().pose
        goal = sim.scenario.goal
        if not self.path or algorithms.should_replan(
            estimate, self.path, goal, self.grid
        ):
            start_cell = floor(estimate.x), floor(estimate.y)
            goal_cell = floor(goal[0]), floor(goal[1])
            self.path = ()
            result = algorithms.astar_search(self.grid, start_cell, goal_cell)
            if result is None:
                raise NoRouteError("The planner found no route.")
            cells = algorithms.reconstruct_path(result, start_cell, goal_cell)
            if not cells:
                raise NoRouteError("Path reconstruction returned an empty route.")
            self.path = tuple(GridMap.center(cell) for cell in cells)

        path, settings, scenario = self.path, sim.settings, sim.scenario
        previous = sim.applied_control
        previous_car = sim.applied_car_control

        def solve() -> tuple[Control | CarControl, tuple[Pose, ...]]:
            predictions: list[tuple[Pose, ...]] = []
            if settings.car is not None:
                control = algorithms.solve_car_mpc(
                    estimate, path, previous.speed, previous_car, settings, scenario,
                    on_prediction=predictions.append,
                )
            else:
                control = algorithms.solve_mpc(
                    estimate, path, previous, settings, scenario,
                    on_prediction=predictions.append,
                )
            return control, predictions[0] if predictions else ()

        return solve
