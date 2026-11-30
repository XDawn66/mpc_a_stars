"""Tkinter controls, telemetry, and map."""

from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from math import cos, degrees, dist, radians, sin, sqrt, tau
from random import choice
import tkinter as tk
from tkinter import messagebox, ttk
from typing import TYPE_CHECKING

import numpy as np

from . import algorithms
from .algorithms import EvaluationSample
from .model import MAPS, CarControl, Control, EstimatorState, Point, Pose
from .simulator import Autonomy, NoRouteError, Simulator

if TYPE_CHECKING:
    from .view3d import DrivingView

BG = "#101923"
PANEL = "#182533"
GRID = "#2d3e50"
TEXT = "#f0f5fa"
MUTED = "#acbdcf"
TRUTH = "#67e8d8"
GPS = "#f8d775"
ESTIMATE = "#b4a0f4"
PATH = "#83adfc"
FORECAST = "#ffc271"
GOAL = "#f08591"


def _position_ellipse(state: EstimatorState) -> tuple[Point, ...]:
    covariance = np.asarray(state.covariance)[:2, :2]
    variance, axes = np.linalg.eigh((covariance + covariance.T) / 2)
    if variance.max() <= 0:
        return ()
    # The 95% quantile of chi-square with two degrees of freedom is 5.991.
    radii = np.sqrt(np.maximum(variance, 0) * 5.991)
    angles = np.linspace(0, tau, 41)
    circle = np.array((np.cos(angles), np.sin(angles)))
    points = np.asarray(state.pose.xy) + (axes @ (radii[:, None] * circle)).T
    return tuple((float(x), float(y)) for x, y in points)


class SimulatorWindow:
    def __init__(self, root: tk.Tk, sim: Simulator, *, show_3d: bool = False) -> None:
        self.root = root
        self.sim = sim
        self.autonomy = Autonomy(sim)
        self.view3d: DrivingView | None = None
        self._solver = ThreadPoolExecutor(max_workers=1) if show_3d else None
        self._pending: Future[tuple[Control | CarControl, tuple[Pose, ...]]] | None = None
        self.running = False
        self.timer: str | None = None
        self.mode = tk.StringVar(value="Manual")
        car = sim.settings.car
        initial_input = min(0.8, car.max_acceleration) if car else min(1.25, sim.settings.max_speed)
        self.speed = tk.DoubleVar(value=initial_input)
        self.yaw_rate = tk.DoubleVar(value=0.0)
        self.status = tk.StringVar()
        self.telemetry = tk.StringVar()
        self.gps_rmse = tk.StringVar()
        self.ekf_rmse = tk.StringVar()
        self.trail: deque[Point] = deque(maxlen=600)
        self.samples: list[EvaluationSample] = []

        root.title(f"Mobile Robot Simulator — {sim.scenario.name}")
        if not show_3d:
            root.geometry("1080x700")
            root.minsize(810, 580)
        root.configure(bg=BG)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(1, weight=1)

        tk.Label(
            root, text="Mobile Robot Simulator", font=("Segoe UI", 22, "bold"),
            bg=BG, fg=TEXT,
        ).grid(row=0, column=0, columnspan=2, sticky="w", padx=20, pady=(14, 12))

        view_frame = None
        if show_3d:
            view_frame = tk.Frame(root, bg=PANEL)
            view_frame.grid(row=1, column=0, sticky="nsew", padx=(20, 12))
            rail = tk.Frame(root, bg=BG)
            rail.grid(row=1, column=1, sticky="nsew", padx=(0, 20))
            rail.columnconfigure(0, weight=1)
            rail.rowconfigure(0, weight=1)
            self.canvas = tk.Canvas(rail, bg=PANEL, highlightthickness=0, width=380, height=255)
            self.canvas.grid(row=0, column=0, sticky="nsew", pady=(0, 10))
            sidebar = tk.Frame(rail, bg=PANEL, padx=14, pady=12)
            sidebar.grid(row=1, column=0, sticky="ew")
        else:
            self.canvas = tk.Canvas(root, bg=PANEL, highlightthickness=0)
            self.canvas.grid(row=1, column=0, sticky="nsew", padx=(20, 12))
            sidebar = tk.Frame(root, bg=PANEL, padx=14, pady=12)
            sidebar.grid(row=1, column=1, sticky="ns", padx=(0, 20))
        self.canvas.bind("<Configure>", lambda _event: self.draw())

        drive_controls = readings = sidebar
        if show_3d:
            drive_controls = tk.Frame(sidebar, bg=PANEL)
            drive_controls.pack(side="left", fill="x", expand=True, anchor="n")
            readings = tk.Frame(sidebar, bg=PANEL)
            readings.pack(side="right", anchor="n", padx=(16, 0))

        self._label(drive_controls, "Control mode")
        modes = ttk.Combobox(
            drive_controls, width=22, state="readonly", textvariable=self.mode,
            values=("Manual", "Autonomous"),
        )
        modes.pack(fill="x", pady=(4, 12))
        modes.bind("<<ComboboxSelected>>", self._change_mode)
        if car:
            self.speed_scale = self._slider(drive_controls, "Acceleration (m/s²)", self.speed, car.max_acceleration)
            self.turn_scale = self._slider(
                drive_controls, "Front steering (°)", self.yaw_rate, degrees(car.max_steering_angle)
            )
        else:
            self.speed_scale = self._slider(drive_controls, "Speed (m/s)", self.speed, sim.settings.max_speed)
            self.turn_scale = self._slider(
                drive_controls, "Yaw rate (rad/s)", self.yaw_rate, sim.settings.max_yaw_rate
            )

        controls = tk.Frame(drive_controls, bg=PANEL)
        controls.pack(fill="x", pady=7)
        self.run_button = ttk.Button(controls, text="Run", width=9, command=self.toggle)
        self.run_button.pack(side="left", expand=True, fill="x")
        ttk.Button(controls, text="Step", width=9, command=self.step_once).pack(
            side="left", expand=True, fill="x", padx=(6, 0)
        )
        map_controls = tk.Frame(drive_controls, bg=PANEL)
        map_controls.pack(fill="x")
        ttk.Button(map_controls, text="Reset", width=8, command=self.reset).pack(
            side="left", fill="x", expand=True,
        )
        ttk.Button(map_controls, text="Random map", width=11, command=self.new_map).pack(
            side="left", fill="x", expand=True, padx=(6, 0),
        )
        ttk.Button(drive_controls, text="Evaluate run", command=self.evaluate).pack(
            fill="x", pady=(7, 12)
        )

        self._label(readings, "Live readings")
        tk.Label(
            readings, textvariable=self.telemetry, justify="left", width=26 if show_3d else 28,
            anchor="w", font=("Consolas", 10), bg=PANEL, fg=MUTED, pady=5,
        ).pack(fill="x")

        self._label(readings, "Recent position RMSE")
        for variable, color in ((self.gps_rmse, GPS), (self.ekf_rmse, ESTIMATE)):
            tk.Label(
                readings, textvariable=variable, anchor="w", font=("Consolas", 10),
                fg=color, bg=PANEL,
            ).pack(fill="x")

        footer = tk.Frame(root, bg=BG)
        footer.grid(row=2, column=0, columnspan=2, sticky="ew", padx=20, pady=(10, 9))
        legend = [
            ("Truth / trail", TRUTH), ("GPS fixes", GPS), ("EKF trail / 95% ellipse", ESTIMATE),
            ("Planned path", PATH), ("Goal", GOAL), ("Obstacle", MUTED),
        ]
        if show_3d:
            legend.insert(4, ("MPC prediction", FORECAST))
        for label, color in legend:
            tk.Label(
                footer, text="● " + label, bg=BG, fg=color, padx=4,
                font=("Segoe UI", 9),
            ).pack(side="left")
        tk.Label(
            root, textvariable=self.status, anchor="w", bg=BG, fg=TEXT,
            font=("Segoe UI", 10),
        ).grid(row=3, column=0, columnspan=2, sticky="ew", padx=24, pady=(0, 12))

        self.reset()
        if view_frame is not None:
            from .view3d import DrivingView

            self._size_split_window(rail, sidebar)
            self.view3d = DrivingView(
                view_frame, self.sim.scenario, wheelbase=car.wheelbase if car else None,
            )
            self.draw()
        else:
            root.update_idletasks()
            min_height = min(max(580, root.winfo_reqheight()), root.winfo_screenheight() - 90)
            root.minsize(810, min_height)
        root.protocol("WM_DELETE_WINDOW", self.close)

    def _size_split_window(self, rail: tk.Frame, sidebar: tk.Frame) -> None:
        root = self.root
        root.update_idletasks()
        # Leave desktop space for the title bar and taskbar. Base the minimum
        # height on the controls' requested size at the current font scaling.
        width = min(1440, root.winfo_screenwidth() - 40)
        height = min(900, root.winfo_screenheight() - 90)
        outer_height = root.winfo_reqheight() - rail.winfo_reqheight()
        min_height = outer_height + sidebar.winfo_reqheight() + 10 + 120
        root.minsize(min(1000, width), min(height, min_height))
        root.geometry(f"{width}x{height}")

    def close(self) -> None:
        self.pause()
        if self.view3d is not None:
            self.view3d.close()
            self.view3d = None
        if self._solver is not None:
            self._solver.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()

    @staticmethod
    def _label(parent: tk.Widget, text: str) -> None:
        tk.Label(
            parent, text=text, bg=PANEL, fg=TEXT, font=("Segoe UI", 10, "bold")
        ).pack(anchor="w")

    def _slider(
        self, parent: tk.Widget, title: str, variable: tk.DoubleVar, limit: float
    ) -> ttk.Scale:
        row = tk.Frame(parent, bg=PANEL)
        row.pack(fill="x")
        value = tk.StringVar(value=f"{variable.get():+.2f}")
        variable.trace_add("write", lambda *_: value.set(f"{variable.get():+.2f}"))
        tk.Label(row, text=title, bg=PANEL, fg=TEXT).pack(side="left")
        tk.Label(row, textvariable=value, bg=PANEL, fg=MUTED).pack(side="right")
        scale = ttk.Scale(parent, from_=-limit, to=limit, variable=variable)
        scale.pack(fill="x", pady=(3, 8))
        return scale

    def _change_mode(self, _event: tk.Event) -> None:
        self.pause()
        self.autonomy.reset()
        autonomous = self.mode.get() == "Autonomous"
        for scale in (self.speed_scale, self.turn_scale):
            scale.state(["disabled"] if autonomous else ["!disabled"])
        self.status.set(f"{self.mode.get()} mode · paused")
        self.draw()

    def new_map(self) -> None:
        self.pause()
        scenario = choice(tuple(s for s in MAPS if s != self.sim.scenario))
        self.sim = Simulator(scenario, self.sim.settings)
        self.autonomy = Autonomy(self.sim)
        if self.view3d is not None:
            self.view3d.set_scenario(scenario)
        self.root.title(f"Mobile Robot Simulator — {scenario.name}")
        self.reset()

    def reset(self) -> None:
        self.pause()
        self.sim.reset()
        self.autonomy.reset()
        self.trail.clear()
        self.trail.append(self.sim.truth.xy)
        self.samples = [EvaluationSample(
            self.sim.truth, self.sim.reading, self.sim.applied_control, False
        )]
        self.status.set("Paused")
        self.draw()

    def toggle(self) -> None:
        if self.running:
            self.pause()
            self.status.set("Paused")
        else:
            self.running = True
            self.run_button.configure(text="Pause")
            self._advance()

    def pause(self) -> None:
        self.running = False
        self.run_button.configure(text="Run")
        if self._pending is not None:
            self._pending.cancel()
            self._pending = None
        if self.timer is not None:
            self.root.after_cancel(self.timer)
            self.timer = None

    def step_once(self) -> None:
        self.pause()
        self._advance()

    def _advance(self) -> None:
        self.timer = None
        try:
            autonomous = self.mode.get() == "Autonomous"
            if self._pending is not None:
                if not self._pending.done():
                    self.timer = self.root.after(8, self._advance)
                    return
                pending, self._pending = self._pending, None
                control, self.autonomy.prediction = pending.result()
            elif autonomous:
                state = self.autonomy.update_estimate()
                self.samples[-1] = replace(self.samples[-1], estimate=state)
                if self.running and self._solver is not None:
                    self._pending = self._solver.submit(self.autonomy.prepare_command())
                    self.timer = self.root.after(8, self._advance)
                    return
                control = self.autonomy.command()
            elif self.sim.settings.car is not None:
                control = CarControl(self.speed.get(), radians(self.yaw_rate.get()))
            else:
                control = Control(self.speed.get(), self.yaw_rate.get())
            self.samples.append(self.sim.step(control))
            self.trail.append(self.sim.truth.xy)
            if autonomous:
                state = self.autonomy.update_estimate()
                self.samples[-1] = replace(self.samples[-1], estimate=state)
            if self.sim.collision:
                self.pause()
                self.status.set("Collision detected · movement paused")
            elif (
                autonomous
                and dist(state.pose.xy, self.sim.scenario.goal) <= 0.15
                and abs(self.sim.applied_control.speed) <= 0.05
            ):
                self.pause()
                self.status.set("Goal reached")
            else:
                self.status.set("Running" if self.running else "Paused")
        except NotImplementedError as exc:
            self.pause()
            self.autonomy.prediction = ()
            self.status.set(f"TODO in algorithms.py · {exc}")
        except (NoRouteError, ValueError) as exc:
            self.pause()
            self.autonomy.prediction = ()
            self.status.set(str(exc))

        self.draw()
        if self.running:
            self.timer = self.root.after(
                max(1, round(self.sim.settings.dt * 1000)), self._advance
            )

    def evaluate(self) -> None:
        self.pause()
        try:
            metrics = algorithms.evaluate_run(tuple(self.samples))
        except NotImplementedError as exc:
            self.status.set(f"TODO in algorithms.py · {exc}")
            return
        self.status.set("Paused")
        messagebox.showinfo(
            "Evaluation", "\n".join(f"{key}  {value:g}" for key, value in metrics.items()),
            parent=self.root,
        )

    def draw(self) -> None:
        sim = self.sim
        if self.view3d is not None:
            prediction = () if sim.collision else self.autonomy.prediction
            self.view3d.sync(
                sim.truth, self.autonomy.path, prediction,
                transition=sim.settings.dt if self.running else 0.0,
                steering_angle=sim.steering_angle,
            )
        sensor = sim.reading
        steering_readout = (
            f"\nSpeed      {sim.applied_control.speed:6.2f} m/s"
            f"\nSteering   {degrees(sim.steering_angle):6.1f} °"
            if sim.settings.car is not None else ""
        )
        self.telemetry.set(
            f"Time       {sim.time:6.2f} s\n"
            f"Truth      {sim.truth.x:6.2f}, {sim.truth.y:5.2f}\n"
            f"GPS        {sensor.gps[0]:6.2f}, {sensor.gps[1]:5.2f}\n"
            f"Wheel      {sensor.wheel_speed:6.2f} m/s\n"
            f"Gyro       {sensor.gyro_yaw_rate:6.2f} rad/s"
            f"{steering_readout}"
        )
        recent = [
            (sample.reading.gps, sample.truth.xy, sample.estimate.pose.xy)
            for sample in self.samples[-50:]
            if sample.estimate is not None
        ] if self.autonomy.estimate is not None else []
        if recent:
            gps_rmse = sqrt(sum(dist(gps, truth)**2 for gps, truth, _ in recent) / len(recent))
            ekf_rmse = sqrt(sum(dist(ekf, truth)**2 for _, truth, ekf in recent) / len(recent))
            self.gps_rmse.set(f"GPS  {gps_rmse:.3f} m")
            self.ekf_rmse.set(f"EKF  {ekf_rmse:.3f} m")
        else:
            self.gps_rmse.set("GPS  —")
            self.ekf_rmse.set("EKF  —  (Autonomous)")

        canvas = self.canvas
        width, height = canvas.winfo_width(), canvas.winfo_height()
        if width < 60 or height < 60:
            return

        scenario = sim.scenario
        scale = min((width - 54) / scenario.columns, (height - 54) / scenario.rows)
        left = (width - scenario.columns * scale) / 2
        bottom = (height + scenario.rows * scale) / 2

        def project(point: Point) -> Point:
            x, y = point
            return left + x * scale, bottom - y * scale

        def polyline(
            points: tuple[Point, ...], color: str, width: int, dash: tuple[int, ...] | None = None
        ) -> None:
            if len(points) >= 2:
                coords = [component for point in points for component in project(point)]
                canvas.create_line(*coords, fill=color, width=width, dash=dash)

        def dot(point: Point, radius: float, **options: object) -> None:
            x, y = project(point)
            canvas.create_oval(x - radius, y - radius, x + radius, y + radius, **options)

        def robot(pose: Pose, color: str) -> None:
            x, y = pose.xy
            dot(pose.xy, scenario.radius * scale, outline=color, width=2)
            end = (x + 0.65 * cos(pose.yaw), y + 0.65 * sin(pose.yaw))
            canvas.create_line(*project(pose.xy), *project(end), fill=color, width=2)

        canvas.delete("all")
        for col in range(scenario.columns + 1):
            canvas.create_line(
                *project((col, 0)), *project((col, scenario.rows)), fill=GRID
            )
            if col % 4 == 0:
                x, y = project((col, 0))
                canvas.create_text(x, y + 13, text=str(col), fill=MUTED)
        for row in range(scenario.rows + 1):
            canvas.create_line(
                *project((0, row)), *project((scenario.columns, row)), fill=GRID
            )
            if row % 4 == 0:
                x, y = project((0, row))
                canvas.create_text(x - 13, y, text=str(row), fill=MUTED)

        canvas.create_rectangle(
            *project((0, scenario.rows)), *project((scenario.columns, 0)),
            outline=MUTED,
        )
        for obstacle in scenario.obstacles:
            canvas.create_rectangle(
                *project((obstacle.left, obstacle.top)),
                *project((obstacle.right, obstacle.bottom)),
                fill="#4b5c6f", outline="#74879a",
            )

        polyline(tuple(self.trail), "#389f99", 2)
        polyline(self.autonomy.path, PATH, 3)
        if self.view3d is not None and not sim.collision:
            polyline(tuple(pose.xy for pose in self.autonomy.prediction), FORECAST, 2, (5, 3))
        dot(scenario.start.xy, 3, fill=TRUTH, outline="")
        dot(scenario.goal, 8, outline=GOAL, width=2)
        dot(scenario.goal, 2, fill=GOAL, outline="")
        if recent:
            for gps, _truth, _ekf in recent:
                dot(gps, 2, fill=GPS, outline="")
            polyline(tuple(ekf for _, _, ekf in recent), ESTIMATE, 2)
        dot(sensor.gps, 4, fill=GPS, outline=PANEL)
        if self.autonomy.estimate is not None:
            polyline(_position_ellipse(self.autonomy.estimator_state), ESTIMATE, 1, (3, 3))
            robot(self.autonomy.estimate, ESTIMATE)
        robot(sim.truth, TRUTH)


def launch(simulator: Simulator, *, show_3d: bool = False) -> None:
    root = tk.Tk()
    try:
        SimulatorWindow(root, simulator, show_3d=show_3d)
    except Exception:
        root.destroy()
        raise
    root.mainloop()
