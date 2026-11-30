"""Embedded Panda3D chase camera for the Tkinter simulator."""

from math import atan2, cos, degrees, exp, hypot, sin, tau
from time import perf_counter
import tkinter as tk

from panda3d.core import (
    AmbientLight,
    Camera,
    DirectionalLight,
    FrameBufferProperties,
    Geom,
    GeomNode,
    GeomTriangles,
    GeomVertexData,
    GeomVertexFormat,
    GeomVertexWriter,
    GraphicsEngine,
    GraphicsPipe,
    GraphicsPipeSelection,
    LineSegs,
    NodePath,
    PerspectiveLens,
    PNMImage,
    StringStream,
    WindowProperties,
)

from .model import Point, Pose, Scenario


def _unit_box() -> NodePath:
    """Make a centered unit cube with a separate normal for each face."""
    corners = (
        (-0.5, -0.5, -0.5), (0.5, -0.5, -0.5),
        (0.5, 0.5, -0.5), (-0.5, 0.5, -0.5),
        (-0.5, -0.5, 0.5), (0.5, -0.5, 0.5),
        (0.5, 0.5, 0.5), (-0.5, 0.5, 0.5),
    )
    faces = (
        ((0, 3, 2, 1), (0, 0, -1)), ((4, 5, 6, 7), (0, 0, 1)),
        ((0, 1, 5, 4), (0, -1, 0)), ((3, 7, 6, 2), (0, 1, 0)),
        ((0, 4, 7, 3), (-1, 0, 0)), ((1, 2, 6, 5), (1, 0, 0)),
    )
    data = GeomVertexData("box", GeomVertexFormat.getV3n3(), Geom.UHStatic)
    data.setNumRows(24)
    vertices = GeomVertexWriter(data, "vertex")
    normals = GeomVertexWriter(data, "normal")
    triangles = GeomTriangles(Geom.UHStatic)
    for index, (indices, normal) in enumerate(faces):
        for corner in indices:
            vertices.addData3(*corners[corner])
            normals.addData3(*normal)
        first = index * 4
        triangles.addVertices(first, first + 1, first + 2)
        triangles.addVertices(first, first + 2, first + 3)
    geom = Geom(data)
    geom.addPrimitive(triangles)
    node = GeomNode("box")
    node.addGeom(geom)
    return NodePath(node)


def _remaining_route(pose: Pose, path: tuple[Point, ...]) -> tuple[Point, ...]:
    """Start the visible route at the closest point on the planned polyline."""
    if len(path) < 2:
        return ()

    best_error = float("inf")
    remaining = ()
    for i, ((ax, ay), (bx, by)) in enumerate(zip(path, path[1:])):
        dx, dy = bx - ax, by - ay
        length_squared = dx * dx + dy * dy
        if length_squared == 0:
            continue
        fraction = ((pose.x - ax) * dx + (pose.y - ay) * dy) / length_squared
        fraction = max(0.0, min(1.0, fraction))
        projected = (ax + fraction * dx, ay + fraction * dy)
        error = (pose.x - projected[0]) ** 2 + (pose.y - projected[1]) ** 2
        if error <= best_error:
            best_error = error
            remaining = ((projected,) if fraction < 1.0 else ()) + path[i + 1:]
    return remaining


def _route_ribbon(
    path: tuple[Point, ...], *, half_width: float = 0.055, height: float = 0.025
) -> GeomNode:
    """Build a ground ribbon with a visible width in the chase view."""
    data = GeomVertexData("route", GeomVertexFormat.getV3(), Geom.UHStatic)
    vertices = GeomVertexWriter(data, "vertex")
    triangles = GeomTriangles(Geom.UHStatic)
    first = 0
    for (ax, ay), (bx, by) in zip(path, path[1:]):
        dx, dy = bx - ax, by - ay
        length = hypot(dx, dy)
        if length == 0:
            continue
        along_x, along_y = dx * half_width / length, dy * half_width / length
        across_x, across_y = -along_y, along_x
        # Extend internal joins a little so the ribbon stays continuous on turns.
        if first:
            ax, ay = ax - along_x, ay - along_y
        bx, by = bx + along_x, by + along_y
        for x, y in (
            (ax - across_x, ay - across_y), (bx - across_x, by - across_y),
            (bx + across_x, by + across_y), (ax + across_x, ay + across_y),
        ):
            vertices.addData3(x, y, height)
        triangles.addVertices(first, first + 1, first + 2)
        triangles.addVertices(first, first + 2, first + 3)
        first += 4

    geom = Geom(data)
    geom.addPrimitive(triangles)
    node = GeomNode("trajectory ribbon")
    node.addGeom(geom)
    return node


def _blend_pose(start: Pose, end: Pose, fraction: float) -> Pose:
    if fraction >= 1:
        return end
    turn = end.yaw - start.yaw
    return Pose(
        start.x + fraction * (end.x - start.x),
        start.y + fraction * (end.y - start.y),
        start.yaw + fraction * atan2(sin(turn), cos(turn)),
    )


class DrivingView:
    def __init__(self, host: tk.Frame, scenario: Scenario, *, wheelbase: float | None = None) -> None:
        self.host = host
        self._wheelbase = wheelbase
        self._timer: str | None = None
        self._resize_binding: str | None = None
        self._path: tuple[Point, ...] = ()
        self._steering_angle = 0.0
        self._drawn_steering = 0.0
        self._transition_steering = 0.0
        self._previous_target_time: float | None = None
        self._visible_path: tuple[Point, ...] = ()
        self._prediction: tuple[Pose, ...] = ()
        self._pose: Pose | None = None
        self._drawn_pose: Pose | None = None
        self._transition_from: Pose | None = None
        self._transition_started = 0.0
        self._transition_duration = 0.0
        self._chase_pose: Pose | None = None
        self._last_frame = perf_counter()
        self._frame = PNMImage()
        self._frame_data = StringStream()
        self._photo: tk.PhotoImage | None = None
        self._back_photo: tk.PhotoImage | None = None
        host.update_idletasks()
        self._size = (max(1, host.winfo_width()), max(1, host.winfo_height()))

        # Keep Tk as the only native window rendering and dispatching events.
        selection = GraphicsPipeSelection.getGlobalPtr()
        selection.makeModulePipe("p3tinydisplay")
        pipe = next(
            (selection.makePipe(pipe_type) for pipe_type in selection.getPipeTypes()
             if pipe_type.getName() == "TinyOffscreenGraphicsPipe"),
            None,
        )
        if pipe is None:
            raise RuntimeError("Panda3D's offscreen renderer is unavailable.")

        self.engine = GraphicsEngine()
        self.buffer = self.engine.makeOutput(
            pipe, "driving view", 0, FrameBufferProperties.getDefault(),
            WindowProperties.size(*self._size),
            GraphicsPipe.BFRefuseWindow | GraphicsPipe.BFResizeable,
        )
        if self.buffer is None:
            raise RuntimeError("Panda3D could not create the driving view buffer.")

        try:
            self.engine.openWindows()
            if not self.buffer.isValid():
                raise RuntimeError("Panda3D could not open the driving view buffer.")
            self.buffer.setClearColor((0.10, 0.15, 0.21, 1))
            self.scene = NodePath("driving scene")
            self.lens = PerspectiveLens()
            self.lens.setFov(65)
            self.lens.setNearFar(0.05, 100)
            self.lens.setAspectRatio(self._size[0] / self._size[1])
            self.camera = self.scene.attachNewNode(Camera("chase camera", self.lens))
            self.buffer.makeDisplayRegion().setCamera(self.camera)

            self._box_model = _unit_box()
            self._world = self.scene.attachNewNode("map geometry")
            self._build_scene(scenario)
            self._path_node = self.scene.attachNewNode("planned path")
            self._path_node.setLightOff()
            self._path_node.setColor(0.42, 0.66, 1, 1)
            self._forecast_node = self.scene.attachNewNode("MPC forecast")
            self._forecast_node.setLightOff()

            self._canvas = tk.Canvas(host, bg="#182533", highlightthickness=0, width=1, height=1)
            self._canvas.pack(fill="both", expand=True)
            self._photo = tk.PhotoImage(master=self._canvas)
            self._back_photo = tk.PhotoImage(master=self._canvas)
            self._image_item = self._canvas.create_image(0, 0, anchor="nw", image=self._photo)
            self._resize_binding = host.bind("<Configure>", self._resize, add="+")
        except Exception:
            self.close()
            raise

    def _box(self, parent, pos, size, color) -> NodePath:
        box = self._box_model.copyTo(parent)
        box.setPos(*pos)
        box.setScale(*size)
        box.setColor(*color, 1)
        return box

    def set_scenario(self, scenario: Scenario) -> None:
        """Replace the map inside the existing scene and render buffer."""
        self._world.removeNode()
        self._world = self.scene.attachNewNode("map geometry")
        self._build_scene(scenario)
        self._path_node.getChildren().detach()
        self._draw_forecast(())
        self._path = self._visible_path = ()
        self._prediction = ()
        self._pose = self._drawn_pose = self._transition_from = None
        self._steering_angle = self._drawn_steering = 0.0

    def _build_scene(self, scenario: Scenario) -> None:
        cols, rows = scenario.columns, scenario.rows
        self._box(self._world, (cols / 2, rows / 2, -0.06), (cols, rows, 0.12), (0.22, 0.30, 0.35))

        grid = LineSegs("floor grid")
        grid.setColor(0.30, 0.39, 0.45, 1)
        for x in range(cols + 1):
            grid.moveTo(x, 0, 0.005)
            grid.drawTo(x, rows, 0.005)
        for y in range(rows + 1):
            grid.moveTo(0, y, 0.005)
            grid.drawTo(cols, y, 0.005)
        self._world.attachNewNode(grid.create()).setLightOff()

        for wall in scenario.obstacles:
            x = (wall.left + wall.right) / 2
            y = (wall.bottom + wall.top) / 2
            width, length = wall.right - wall.left, wall.top - wall.bottom
            self._box(self._world, (x, y, 0.33), (width, length, 0.66), (0.35, 0.44, 0.54))
            self._box(self._world, (x, y, 0.68), (width, length, 0.04), (0.54, 0.64, 0.73))

        goal = LineSegs("goal ring")
        goal.setThickness(3)
        goal.setColor(1, 0.46, 0.56, 1)
        gx, gy = scenario.goal
        goal.moveTo(gx + 0.24, gy, 0.02)
        for i in range(1, 33):
            angle = tau * i / 32
            goal.drawTo(gx + 0.24 * cos(angle), gy + 0.24 * sin(angle), 0.02)
        self._world.attachNewNode(goal.create()).setLightOff()
        self._box(self._world, (gx, gy, 0.13), (0.05, 0.05, 0.26), (1.0, 0.46, 0.56))

        self.car = self._world.attachNewNode("robot")
        scale = scenario.radius / 0.30
        self.car.setScale(scale)
        self._box(self.car, (0, 0, 0.14), (0.34, 0.43, 0.15), (0.14, 0.78, 0.73))
        self._box(self.car, (0, -0.025, 0.245), (0.25, 0.23, 0.10), (0.13, 0.27, 0.35))
        axle = self._wheelbase / (2 * scale) if self._wheelbase is not None else 0.145
        self.front_wheels = []
        for x in (-0.17, 0.17):
            for y in (-axle, axle):
                wheel = self._box(
                    self.car, (x, y, 0.075), (0.075, 0.14, 0.14), (0.08, 0.10, 0.13)
                )
                if y > 0:
                    self.front_wheels.append(wheel)
        for x in (-0.10, 0.10):
            self._box(self.car, (x, 0.216, 0.15), (0.065, 0.012, 0.035), (1.0, 0.83, 0.47))

        ambient = AmbientLight("ambient")
        ambient.setColor((0.57, 0.60, 0.67, 1))
        self._world.setLight(self._world.attachNewNode(ambient))
        sun = DirectionalLight("sun")
        sun.setColor((0.70, 0.67, 0.59, 1))
        sun_node = self._world.attachNewNode(sun)
        sun_node.setHpr(-35, -55, 0)
        self._world.setLight(sun_node)

    def sync(
        self, pose: Pose, path: tuple[Point, ...], prediction: tuple[Pose, ...],
        *, transition: float = 0.0, steering_angle: float = 0.0,
    ) -> None:
        """Update the target pose and the latest optimized trajectory."""
        path_changed = path != self._path
        pose_changed = pose != self._pose
        prediction_changed = prediction != self._prediction
        steering_changed = steering_angle != self._steering_angle
        snap = transition <= 0 or self._drawn_pose is None
        if not (path_changed or pose_changed or prediction_changed or steering_changed):
            if not snap or (self._drawn_pose == pose and self._chase_pose == pose
                            and self._drawn_steering == steering_angle):
                return

        now = perf_counter()
        self._path = path
        self._pose = pose
        self._steering_angle = steering_angle
        if snap:
            self._transition_from = None
            self._previous_target_time = None
            self._chase_pose = pose
            self._update_transforms(now)
        elif pose_changed or steering_changed:
            self._transition_from = self._drawn_pose
            self._transition_steering = self._drawn_steering
            self._transition_started = now
            interval = now - self._previous_target_time if self._previous_target_time is not None else transition
            self._transition_duration = max(transition, min(interval, 2 * transition))
            self._previous_target_time = now

        if prediction_changed:
            self._prediction = prediction
            self._draw_forecast(prediction)

        self._queue_render()

    def _draw_forecast(self, prediction: tuple[Pose, ...]) -> None:
        self._forecast_node.getChildren().detach()
        points = tuple(pose.xy for pose in prediction)
        if len(points) < 2 or all(point == points[0] for point in points[1:]):
            return

        outline = self._forecast_node.attachNewNode(
            _route_ribbon(points, half_width=0.107, height=0.052)
        )
        outline.setColor(0.46, 0.25, 0.09, 1)
        ribbon = self._forecast_node.attachNewNode(
            _route_ribbon(points, half_width=0.078, height=0.064)
        )
        ribbon.setColor(1, 0.76, 0.44, 1)

    def _update_transforms(self, now: float) -> bool:
        pose = self._pose
        if pose is None:
            return False

        steering = self._steering_angle
        if self._transition_from is not None:
            fraction = min(1.0, (now - self._transition_started) / self._transition_duration)
            pose = _blend_pose(self._transition_from, pose, fraction)
            steering = self._transition_steering + fraction * (steering - self._transition_steering)
            if fraction >= 1.0:
                self._transition_from = None

        if steering != self._drawn_steering:
            self._drawn_steering = steering
            for wheel in self.front_wheels:
                wheel.setH(degrees(steering))

        chase = self._chase_pose or pose
        # A time-based filter keeps the camera response the same when frames vary.
        fraction = 1 - exp(-(now - self._last_frame) / 0.16)
        chase = _blend_pose(chase, pose, fraction)
        yaw_error = pose.yaw - chase.yaw
        settling = (
            hypot(pose.x - chase.x, pose.y - chase.y) > 0.002
            or abs(atan2(sin(yaw_error), cos(yaw_error))) > 0.003
        )
        if not settling:
            chase = pose

        self._drawn_pose = pose
        self._chase_pose = chase
        self._last_frame = now
        x, y = pose.xy
        self.car.setPos(x, y, 0)
        self.car.lookAt(x + cos(pose.yaw), y + sin(pose.yaw), 0)

        forward_x, forward_y = cos(chase.yaw), sin(chase.yaw)
        self.camera.setPos(chase.x - 3.0 * forward_x, chase.y - 3.0 * forward_y, 2.7)
        self.camera.lookAt(chase.x + 0.75 * forward_x, chase.y + 0.75 * forward_y, 0.18)

        remaining = _remaining_route(pose, self._path)
        if remaining != self._visible_path:
            self._visible_path = remaining
            self._path_node.getChildren().detach()
            if len(remaining) >= 2:
                self._path_node.attachNewNode(_route_ribbon(remaining))

        return self._transition_from is not None or settling

    def _resize(self, event: tk.Event) -> None:
        size = (max(1, event.width), max(1, event.height))
        if size != self._size:
            self._size = size
            self.buffer.setSize(*size)
            self.lens.setAspectRatio(size[0] / size[1])
            self._queue_render()

    def _queue_render(self) -> None:
        if self._timer is None:
            self._timer = self.host.after_idle(self._render)

    def _render(self) -> None:
        self._timer = None
        if self._photo is None or self._back_photo is None:
            return
        start = perf_counter()
        animating = self._update_transforms(start)
        self.engine.renderFrame()
        self._frame_data.clearData()
        if self.buffer.getScreenshot(self._frame) and self._frame.write(self._frame_data, "view.ppm"):
            self._back_photo.configure(data=self._frame_data.getData(), format="PPM")
            self._canvas.itemconfigure(self._image_item, image=self._back_photo)
            self._photo, self._back_photo = self._back_photo, self._photo
        if animating:
            delay = max(1, round(1000 * (1 / 30 - (perf_counter() - start))))
            self._timer = self.host.after(delay, self._render)

    def close(self) -> None:
        if self._timer is not None:
            self.host.after_cancel(self._timer)
            self._timer = None
        if self._resize_binding is not None:
            self.host.unbind("<Configure>", self._resize_binding)
            self._resize_binding = None
        self._photo = None
        self._back_photo = None
        self.engine.removeWindow(self.buffer)
