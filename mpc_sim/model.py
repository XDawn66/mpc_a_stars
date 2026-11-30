"""Data shared by the simulator and the algorithm hooks."""

from dataclasses import dataclass
from math import isfinite, pi, radians

Point = tuple[float, float]
Cell = tuple[int, int]
CovarianceRow = tuple[float, float, float]
PoseCovariance = tuple[CovarianceRow, CovarianceRow, CovarianceRow]


@dataclass(frozen=True)
class Pose:
    x: float
    y: float
    yaw: float

    @property
    def xy(self) -> Point:
        return self.x, self.y


@dataclass(frozen=True)
class EstimatorState:
    """Pose and its 3×3 covariance, ordered x, y, yaw."""

    pose: Pose
    covariance: PoseCovariance


@dataclass(frozen=True)
class Control:
    speed: float = 0.0
    yaw_rate: float = 0.0


@dataclass(frozen=True)
class CarControl:
    acceleration: float = 0.0
    steering_angle: float = 0.0


@dataclass(frozen=True)
class CarSettings:
    """Dimensions and actuator limits for the small car on the demo map."""

    wheelbase: float = 0.29
    max_acceleration: float = 1.5
    max_steering_angle: float = radians(42)

    def __post_init__(self) -> None:
        if not isfinite(self.wheelbase) or self.wheelbase <= 0:
            raise ValueError("Wheelbase must be positive.")
        if not isfinite(self.max_acceleration) or self.max_acceleration <= 0:
            raise ValueError("Maximum acceleration must be positive.")
        if not 0 < self.max_steering_angle < pi / 2:
            raise ValueError("Maximum steering angle must be between 0 and 90 degrees.")

    def check_control(self, control: CarControl) -> None:
        if not isfinite(control.acceleration) or abs(control.acceleration) > self.max_acceleration:
            raise ValueError(f"Acceleration must be within ±{self.max_acceleration:g} m/s².")
        if not isfinite(control.steering_angle) or abs(control.steering_angle) > self.max_steering_angle:
            raise ValueError("Steering angle exceeds the front wheel limit.")


@dataclass(frozen=True)
class SensorReading:
    time: float
    gps: Point
    wheel_speed: float
    gyro_yaw_rate: float


@dataclass(frozen=True)
class Rectangle:
    left: float
    bottom: float
    right: float
    top: float

    def overlaps_disk(self, point: Point, radius: float) -> bool:
        x, y = point
        nearest_x = min(max(x, self.left), self.right)
        nearest_y = min(max(y, self.bottom), self.top)
        return (x - nearest_x) ** 2 + (y - nearest_y) ** 2 <= radius ** 2


@dataclass(frozen=True)
class GridMap:
    """Unit cells in world coordinates. The origin is at the lower left."""

    columns: int
    rows: int
    blocked: frozenset[Cell]

    @staticmethod
    def center(cell: Cell) -> Point:
        col, row = cell
        return col + 0.5, row + 0.5


@dataclass(frozen=True)
class Scenario:
    start: Pose
    goal: Point
    obstacles: tuple[Rectangle, ...]
    columns: int = 24
    rows: int = 16
    radius: float = 0.30
    name: str = "Custom map"

    def is_free(self, point: Point) -> bool:
        x, y = point
        if not (
            self.radius < x < self.columns - self.radius
            and self.radius < y < self.rows - self.radius
        ):
            return False
        return not any(
            obstacle.overlaps_disk(point, self.radius) for obstacle in self.obstacles
        )

    def grid(self) -> GridMap:
        blocked = frozenset(
            (col, row)
            for col in range(self.columns)
            for row in range(self.rows)
            if not self.is_free(GridMap.center((col, row)))
        )
        return GridMap(self.columns, self.rows, blocked)


@dataclass(frozen=True)
class Settings:
    dt: float = 0.10
    max_speed: float = 2.0
    max_yaw_rate: float = pi / 2
    gps_noise: float = 0.16
    wheel_noise: float = 0.04
    gyro_noise: float = 0.025
    seed: int = 7
    initial_covariance: PoseCovariance = (
        (0.25, 0.0, 0.0),
        (0.0, 0.25, 0.0),
        (0.0, 0.0, 0.04),
    )

    car: CarSettings | None = None

    def check_control(self, control: Control) -> None:
        if not isfinite(control.speed) or abs(control.speed) > self.max_speed:
            raise ValueError(f"Speed must be within ±{self.max_speed:g} m/s.")
        if not isfinite(control.yaw_rate) or abs(control.yaw_rate) > self.max_yaw_rate:
            raise ValueError(f"Yaw rate must be within ±{self.max_yaw_rate:g} rad/s.")


DEMO = Scenario(
    name="Obstacle Course",
    start=Pose(2.5, 2.5, 0.0),
    goal=(21.5, 13.5),
    obstacles=(
        Rectangle(6, 0, 7, 6),
        Rectangle(6, 8, 7, 13),
        Rectangle(10, 5, 14, 8),
        Rectangle(16, 9, 17, 16),
        Rectangle(19, 3, 22, 6),
    ),
)


MAPS: tuple[Scenario, ...] = (
    DEMO,
    Scenario(
        name="Loading Yard",
        columns=16,
        rows=12,
        start=Pose(2.5, 2.5, 0.0),
        goal=(13.5, 8.5),
        obstacles=(
            Rectangle(5, 0, 7, 4),
            Rectangle(5, 8, 7, 12),
            Rectangle(9, 5, 10, 8),
        ),
    ),
    Scenario(
        name="Switchback",
        columns=16,
        rows=10,
        start=Pose(2.5, 2.5, 0.0),
        goal=(14.5, 4.5),
        obstacles=(
            Rectangle(5, 0, 6, 5),
            Rectangle(9, 5, 10, 10),
        ),
    ),
    Scenario(
        name="Courtyard",
        columns=16,
        rows=12,
        start=Pose(2.5, 8.5, 0.0),
        goal=(13.5, 3.5),
        obstacles=(
            Rectangle(5, 4, 10, 8),
            Rectangle(4, 10, 11, 11),
            Rectangle(9, 1, 14, 2),
        ),
    ),
)
