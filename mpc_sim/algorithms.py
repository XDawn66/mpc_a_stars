"""Implement the six TODO hooks in this module.

Distances use meters, angles use radians, and time uses seconds.
"""

from collections.abc import Callable, Mapping
from dataclasses import dataclass

from .model import CarControl, Cell, Control, EstimatorState, GridMap, Point, Pose, SensorReading, Settings, Scenario
from .vehicle import travel, turn_arc
import heapq
import numpy as np
from scipy.optimize import minimize


@dataclass(frozen=True)
class SearchResult:
    """A search may omit the start cell from the predecessor map."""

    predecessors: Mapping[Cell, Cell]


def astar_search(grid: GridMap, start: Cell, goal: Cell) -> SearchResult | None:
    """Return the search result, or None when the goal is unreachable."""
    # TODO: Implement A* using GridMap dimensions and blocked cells.

    # initialization
    pq = []

    cost_map: dict[Cell, float] = {start:0.0}
    shortest_path: dict [Cell, Cell] = {}

    h_start = abs(goal[0] - start[0])**2 + abs(goal[1] - start[1])**2
    h_start = h_start ** 0.5

    pq = [(h_start, 0, start)]


    while len(pq) > 0:
        f, g, current = heapq.heappop(pq)

        if current == goal:
            return SearchResult(predecessors=shortest_path)

        x,y = current
        neighbors = ((x-1,y),(x+1,y), (x,y-1), (x,y+1))

        for node in neighbors:
            nx, ny = node
            if not (0 <= nx < grid.columns and 0 <= ny < grid.rows) or node in grid.blocked:
                continue

            cost = g + 1

            h = abs(goal[0] - nx)**2 + abs(goal[1] - ny)**2
            h = h ** 0.5

            f = cost + h

            if cost < cost_map.get(node, float("inf")):
                cost_map[node] = cost
                shortest_path[node] = current
                heapq.heappush(pq, (f, cost, node))

    return None



def reconstruct_path(
    result: SearchResult, start: Cell, goal: Cell
) -> tuple[Cell, ...]:
    """Return an ordered sequence of cells including both endpoints."""
    # TODO: Reconstruct the route from the search result.
    path = []
    next_node = None
    current_node = goal

    if start == goal:
        return (start,)

    while True:
        next_node = result.predecessors[current_node]
        path.append(current_node)
        current_node = next_node

        if next_node == start:
            path.append(start)
            break

    return tuple(reversed(path))



def estimate_state(
    prior: EstimatorState,
    reading: SensorReading,
    previous_control: Control,
    dt: float,
    *,
    settings: Settings | None = None,
) -> EstimatorState:
    """Return the updated pose and 3×3 covariance.

    The first call after reset uses the scenario's start pose and the configured
    initial covariance, with dt=0. Later calls receive the previous estimator
    state and the elapsed simulation time.
    """
    # TODO: Implement the EKF prediction and measurement update.
    settings = settings or Settings()
    rear_offset = settings.car.wheelbase / 2 if settings.car else 0.0
    state = prior.pose
    P_pred = np.asarray(prior.covariance)
    pose = prior.pose
    new_state = np.array([pose.x, pose.y, pose.yaw])

    if dt > 0:

        # motion_model
        v = reading.wheel_speed
        theta = state.yaw
        new_state = motion_model(new_state, (reading.wheel_speed, reading.gyro_yaw_rate), dt)

        F = np.array([[1,0,-v*np.sin(theta)*dt],
                      [0,1,v*np.cos(theta)*dt],
                      [0,0,1]])

        
        M = np.diag([settings.wheel_noise**2, settings.gyro_noise**2])
        
        G = np.array([
            [dt * np.cos(theta), 0],
            [dt * np.sin(theta), 0],
            [0,                 dt],
        ])


        if rear_offset:
            # Wheel speed describes the rear axle; GPS observes the car center.
            turn = reading.gyro_yaw_rate * dt
            middle = theta + turn / 2
            yaw = theta + turn
            distance = v * dt
            new_state = np.array([
                pose.x + distance * np.cos(middle) + rear_offset * (np.cos(yaw) - np.cos(theta)),
                pose.y + distance * np.sin(middle) + rear_offset * (np.sin(yaw) - np.sin(theta)),
                yaw,
            ])
            F[0, 2] = -distance * np.sin(middle) + rear_offset * (np.sin(theta) - np.sin(yaw))
            F[1, 2] = distance * np.cos(middle) + rear_offset * (np.cos(yaw) - np.cos(theta))
            G[:2, 0] = (dt * np.cos(middle), dt * np.sin(middle))
            G[:2, 1] = (
                -dt * (0.5 * distance * np.sin(middle) + rear_offset * np.sin(yaw)),
                dt * (0.5 * distance * np.cos(middle) + rear_offset * np.cos(yaw)),
            )

        Q = G @ M @ G.T
        P_pred = F @ P_pred @ F.T + Q

    # measurement model
    H = np.array([
        [1, 0, 0],
        [0, 1, 0],
    ])

    z = np.asarray(reading.gps)         # Actual GPS reading
    z_pred = H @ new_state
    R = settings.gps_noise**2 * np.eye(2)

    y = z - z_pred

    S = H @ P_pred @ H.T + R

    K = P_pred @ H.T @ np.linalg.inv(S)

    state = new_state + K @ y

    pred_cov = (np.eye(3) - K @ H) @ P_pred

    return EstimatorState(
    pose=Pose(*state.tolist()),
    covariance=tuple(tuple(row) for row in pred_cov.tolist()),
)

def solve_mpc(
    estimate: Pose,
    path: tuple[Point, ...],
    previous_control: Control,
    settings: Settings,
    scenario: Scenario,
    *,
    on_prediction: Callable[[tuple[Pose, ...]], None] | None = None,
) -> Control:
    """Return the first command and optionally publish the optimized rollout."""
    horizon = 20
    state = [estimate.x, estimate.y, estimate.yaw]
    reference = comput_reference(state, path, horizon, settings)
    guess = np.zeros((horizon, 2))
    guess[:] = [previous_control.speed, previous_control.yaw_rate]

    motion_model(state, guess[0],settings.dt)

    bounds = [
    (-settings.max_speed, settings.max_speed),
    (-settings.max_yaw_rate, settings.max_yaw_rate),
    ] * horizon


    result = optimize(mpc_objective, guess.ravel(), state, reference, bounds, settings.dt, scenario)

    if not result.success:
        print(f"MPC solve failed: {result.message}")
        return Control(speed=0.0, yaw_rate=0.0)

    if on_prediction is not None:
        states = rollout(state, result.x.reshape(horizon, 2), settings.dt)
        on_prediction(tuple(Pose(*map(float, row)) for row in states))

    speed, yaw_rate = result.x[:2]
    return Control(speed=float(speed), yaw_rate=float(yaw_rate))

        



def _car_rollout(
    initial_pose: Pose, speed: float, controls: np.ndarray, settings: Settings
) -> tuple[np.ndarray, np.ndarray]:
    car = settings.car
    assert car is not None
    poses = np.empty((len(controls) + 1, 3))
    poses[0] = (*initial_pose.xy, initial_pose.yaw)
    speeds = np.empty(len(controls))
    pose = initial_pose
    for index, (acceleration, steering) in enumerate(controls):
        distance, speed = travel(speed, acceleration, settings.dt, settings.max_speed)
        pose = turn_arc(pose, distance, steering, car.wheelbase)
        poses[index + 1] = (*pose.xy, pose.yaw)
        speeds[index] = speed
    return poses, speeds


def solve_car_mpc(
    estimate: Pose,
    path: tuple[Point, ...],
    speed: float,
    previous_control: CarControl,
    settings: Settings,
    scenario: Scenario,
    *,
    on_prediction: Callable[[tuple[Pose, ...]], None] | None = None,
) -> CarControl:
    """Optimize acceleration and front-wheel angle with the bicycle plant model."""
    car = settings.car
    assert car is not None
    horizon = 20
    state = (*estimate.xy, estimate.yaw)
    reference = comput_reference(state, path, horizon, settings, project=True, target_speed=0.55)
    walls = np.asarray(
        [(r.left, r.bottom, r.right, r.top) for r in scenario.obstacles], dtype=float
    ).reshape(-1, 4)
    centers = (walls[:, :2] + walls[:, 2:]) / 2
    half_sizes = (walls[:, 2:] - walls[:, :2]) / 2
    clearance = scenario.radius + 0.15
    goal_in_horizon = np.linalg.norm(reference[-1] - path[-1]) < 1e-8

    def objective(flat_controls: np.ndarray) -> float:
        controls = flat_controls.reshape(horizon, 2)
        poses, speeds = _car_rollout(estimate, speed, controls, settings)
        positions = poses[1:, :2]
        error = reference - positions
        cost = 5 * np.sum(error**2) + 10 * np.sum(error[-1]**2)
        cost += 0.4 * np.sum(controls[:, 0]**2) + 0.8 * np.sum(controls[:, 1]**2)
        cost += 0.35 * np.sum(speeds**2) + 12 * np.sum(np.minimum(speeds, 0)**2)
        if goal_in_horizon:
            cost += 2 * speeds[-1]**2

        offset = np.abs(positions[:, None, :] - centers) - half_sizes
        outside = np.linalg.norm(np.maximum(offset, 0.0), axis=2)
        signed = outside + np.minimum(np.max(offset, axis=2), 0.0)
        cost += 400 * np.sum(np.maximum(clearance - signed, 0.0)**2)

        boundary = np.minimum(positions, (scenario.columns, scenario.rows) - positions)
        cost += 400 * np.sum(np.maximum(clearance - boundary, 0.0)**2)
        return float(cost)

    bounds = [
        (-car.max_acceleration, car.max_acceleration),
        (-car.max_steering_angle, car.max_steering_angle),
    ] * horizon
    guess = np.zeros((horizon, 2))
    guess[:, 1] = previous_control.steering_angle
    result = minimize(
        objective, guess.ravel(), method="SLSQP", bounds=bounds,
        options={"maxiter": 100, "ftol": 1e-4},
    )
    if not result.success:
        print(f"Car MPC solve failed: {result.message}")
        brake = np.clip(-speed / settings.dt, -car.max_acceleration, car.max_acceleration)
        return CarControl(float(brake), 0.0)

    controls = result.x.reshape(horizon, 2)
    if on_prediction is not None:
        poses, _ = _car_rollout(estimate, speed, controls, settings)
        on_prediction(tuple(Pose(*map(float, row)) for row in poses))
    return CarControl(*map(float, controls[0]))



def should_replan(
    estimate: Pose, path: tuple[Point, ...], goal: Point, grid: GridMap
) -> bool:
    """Decide whether to replace an existing path before the next command."""
    # TODO: Implement your replanning policy.
    if not path:
        return True
    
    x,y = estimate.x, estimate.y
    robot_xy = np.array([x, y])

    min_dist = np.linalg.norm(robot_xy - path[0])

    for start_point, end_point in zip(path, path[1:]):
        a = np.asarray(start_point, dtype=float)
        b = np.asarray(end_point, dtype=float)
        segment = b - a


        length_sq = np.dot(segment, segment)
        closest = a

        if length_sq > 0:
            t = np.dot(robot_xy - a, segment) / length_sq
            closest = a + np.clip(t, 0.0, 1.0) * segment

        dist = np.linalg.norm(robot_xy - closest)
        min_dist = min(min_dist, dist)

    # if closetest point to robot is greater by too much, replan
    if min_dist > 0.75:
        return True
    else:
        return False



@dataclass(frozen=True)
class EvaluationSample:
    truth: Pose
    reading: SensorReading
    applied_control: Control
    collision: bool
    estimate: EstimatorState | None = None


def evaluate_run(samples: tuple[EvaluationSample, ...]) -> Mapping[str, float]:
    """Return named metrics for a completed run."""
    # TODO: Define and calculate evaluation metrics from the supplied samples.
    if not samples:
        return {"elapsed_s":0.0, "collisions":0}

    metrics = {
        "elapsed_s": samples[-1].reading.time - samples[0].reading.time,
        "collisions": sum(sample.collision for sample in samples),
    }


    squared_errors = []
    for sample in samples:
        if sample.estimate is None:
            continue

        truth = sample.truth
        estimate = sample.estimate.pose
        squared_errors.append((truth.x - estimate.x) ** 2 + (truth.y - estimate.y) ** 2)

    if squared_errors:
        metrics["ekf_pos_rmse_m"] = (sum(squared_errors)/len(squared_errors) )** 0.5


    return metrics

def rollout(initial_state, controls,dt):
    horizon = 20
    states = np.empty((len(controls) + 1, 3))
    states[0] = initial_state
    for k, control in enumerate(controls):
        states[k+1] = motion_model(states[k],control,dt)
    return states

def motion_model(state, control, dt):
    x,y,theta = state
    v,yaw_rate = control
 
    
    dx = x + np.cos(theta) *v * dt
    dy = y + np.sin(theta) * v * dt
    new_theta = theta + yaw_rate *dt

    new_state = np.array([dx,dy,new_theta])
    return new_state

def mpc_objective(flat_controls, initial_state, reference_states, dt, scenario):
    horizon = 20
    flat_controls = np.reshape(flat_controls, (horizon,2))
    rolled_states = rollout(initial_state, flat_controls, dt)

    total_cost = 0.0

    for k, control in enumerate(flat_controls):
        error = reference_states[k] - rolled_states[k + 1, :2]
        total_error = np.sum(error**2)

        control_effort = 2* control[0] ** 2 + control[1] **2

        cost = total_error + control_effort 

        total_cost += cost

    final_state = rolled_states[-1, :2]
    final_ref = reference_states[-1]

    terminal_error = np.sum((final_ref - final_state) **2)

    total_cost += 2 * terminal_error

    desired_clearance = scenario.radius + 0.15

    for x, y in rolled_states[1:, :2]:
        for wall in scenario.obstacles:
            dx = max(wall.left - x, x - wall.right)
            dy = max(wall.bottom - y, y - wall.top)

            outside = np.hypot(max(dx, 0.0), max(dy, 0.0))
            inside = min(max(dx, dy), 0.0)
            distance = outside + inside

            shortfall = max(0.0, desired_clearance - distance)
            total_cost += 200.0 * shortfall**2
    return total_cost

    
def optimize(objective,initial_guess, initial_state, reference_states, bounds,dt, scenario):
    """Minimize the horizon cost using bounded SLSQP optimization.

    Returns a solver result containing success, controls, and a message.
    Iterations are capped at 100 with a cost tolerance of 1e-4.
    """
    result = minimize(fun = objective, x0 = initial_guess, args=(initial_state,reference_states,dt, scenario),
                        method="SLSQP", bounds=bounds, options={"maxiter":100, "ftol": 1e-4})

    return result

def comput_reference(robot_state, path, horizon, settings, *, project=False, target_speed=1.0):
    target_speed = min(target_speed, settings.max_speed)
    reference = np.empty((horizon,2))
    waypoints = np.asanyarray(path)
    robot_xy = np.asarray(robot_state[:2])

    length_bewteen_waypoint = np.linalg.norm(np.diff(waypoints, axis=0), axis=1)
    path_distances = np.concatenate(([0.0], np.cumsum(length_bewteen_waypoint)))

    closest = np.argmin(np.sum((waypoints - robot_xy) **2, axis=1))
    start_distance = path_distances[closest]
    if project and len(waypoints) > 1:
        segments = np.diff(waypoints, axis=0)
        offsets = robot_xy - waypoints[:-1]
        length_sq = np.sum(segments**2, axis=1)
        fractions = np.divide(
            np.sum(offsets * segments, axis=1), length_sq,
            out=np.zeros_like(length_sq), where=length_sq > 0,
        ).clip(0.0, 1.0)
        error = offsets - fractions[:, None] * segments
        index = np.argmin(np.sum(error**2, axis=1))
        start_distance = path_distances[index] + fractions[index] * length_bewteen_waypoint[index]
    total_path_length = path_distances[-1]

    for k in range(horizon):
        distance_per_horizon = min(start_distance + (k+1) * target_speed * settings.dt, total_path_length)
        reference[k, 0] = np.interp(distance_per_horizon, path_distances, waypoints[:, 0]) # x corrd
        reference[k, 1] = np.interp(distance_per_horizon, path_distances, waypoints[:, 1]) # y corrd

    return reference 