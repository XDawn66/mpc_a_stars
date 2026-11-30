# MPC with sensor fusion

A Python driving simulator with A* route planning, an extended Kalman filter (EKF), and model predictive control (MPC). Drive with a 3D chase camera and a live side map, or use the standalone 2D view.

## Quick start

Use Python 3.10 or newer with Tkinter. Run these commands from the project directory.

```bash
python -m pip install numpy scipy panda3d
python -m mpc_sim --3d --car
```

The EKF uses NumPy, and SciPy solves the MPC optimization. Panda3D is needed for `--3d`.

| Command | View and driving model |
| --- | --- |
| `python -m mpc_sim --3d --car` | Chase camera and side map with front-wheel steering and acceleration |
| `python -m mpc_sim --car` | 2D map with the same car model |
| `python -m mpc_sim --3d` | Chase camera and side map with speed and yaw-rate controls |
| `python -m mpc_sim` | 2D map with speed and yaw-rate controls |

## Drive the simulator

- In **Manual** mode, use the sliders and click **Run** or **Step**. In Car mode, zero acceleration coasts and negative acceleration brakes forward motion, then builds reverse speed. Front steering rotates the wheels, and the car turns as it moves.
- In **Autonomous** mode, click **Run** to have A* plan a route and MPC drive it. The simulator pauses on a collision or when the estimated position is within 0.15 m of the goal and speed is at most 0.05 m/s.
- The window opens on a random map. **Random map** switches to a different course and starts a fresh, paused run. **Reset** restarts the current course with its seeded sensor stream.

The map pool includes **Obstacle Course**, **Loading Yard**, **Switchback**, and **Courtyard**. The title bar shows the active map.

## Demonstrate MPC and the EKF

![Autonomous 3D car with an amber MPC forecast and a side map showing GPS fixes, the EKF trail, and position RMSE](docs/simulator-demo.gif)

1. Launch `python -m mpc_sim --3d --car`, select **Autonomous**, and click **Run**.
2. Watch the **blue route** and **amber MPC forecast**. The blue route shows where A* wants the car to go. The amber ribbon shows the predicted motion from MPC’s current solve and updates as the car moves. The side map shows the same forecast as a dashed amber line.
3. On the side map, compare **yellow raw GPS fixes**, the **purple EKF trail**, and the **teal ground-truth trail**. The dashed purple ellipse shows the EKF’s estimated 95% position uncertainty.
4. Look at **Recent position RMSE** to compare GPS and EKF error against ground truth over the same recent samples. Click **Evaluate run** to pause and see elapsed simulation time, collision count, and EKF position RMSE for the recorded run.

In one test on Courtyard, the first 25 Car-mode ticks reported **0.223 m GPS RMSE** and **0.064 m EKF RMSE**. Results vary with the course and the part of the run being measured.

## Headless runs

These examples drive the original Obstacle Course with fixed manual inputs and print the final state as JSON. They stop early on collision.

```bash
python -m mpc_sim --steps 20 --speed 1 --yaw-rate 0.3
python -m mpc_sim --car --steps 20 --acceleration 0.8 --steering 10
```

Headless steering is in degrees. Acceleration is in m/s² and yaw rate is in rad/s.

## How it works

- **Planning.** A* searches a four-connected occupancy grid. Path reconstruction follows predecessor links. Autonomy converts the resulting grid cells into world-coordinate waypoints. Autonomous mode requests a new path when the estimated pose strays more than 0.75 m from the current route.
- **Estimation.** The EKF predicts motion from noisy wheel-speed and gyro measurements, then corrects position using GPS. Its state carries `(x, y, yaw)` and a 3×3 covariance. A reset restores the scenario’s starting pose and the configured initial covariance.
- **Control.** MPC rolls out a sequence of commands and scores path tracking, control effort, and obstacle clearance. The simulator applies the first command and solves again on the next tick. Car mode uses the same kinematic bicycle geometry and speed limits in both the simulator and MPC rollout.
- **Display.** Tkinter runs the map and controls. Panda3D renders the offscreen chase view, which interpolates between simulator states. During 3D autonomous runs, the optimizer runs in the background so the window can keep responding.

## Contributions

- **Project author.** Implemented the original six algorithm hooks: A* search, path reconstruction, EKF state estimation, unicycle MPC, replanning, and run evaluation. Tested and tuned them in the simulator with help from ChatGPT.
- **ChatGPT (Codex).** Built the project scaffold, simulator, simulated sensors, and 2D interface. Helped explain, debug, and test the original algorithms. Added the 3D chase view, bicycle-model Car mode with its MPC controller and EKF integration, random maps and map switching, visualization overlays, goal detection, and documentation.

## Project layout

| File | Responsibility |
| --- | --- |
| [`mpc_sim/model.py`](mpc_sim/model.py) | State types, settings, occupancy grids, and maps |
| [`mpc_sim/vehicle.py`](mpc_sim/vehicle.py) | Bicycle motion and bounded acceleration |
| [`mpc_sim/simulator.py`](mpc_sim/simulator.py) | Simulation ticks, sensors, collision checks, and autonomy |
| [`mpc_sim/algorithms.py`](mpc_sim/algorithms.py) | A*, reconstruction, EKF, MPC, replanning, and evaluation |
| [`mpc_sim/gui.py`](mpc_sim/gui.py) | Controls, map overlays, readings, and results |
| [`mpc_sim/view3d.py`](mpc_sim/view3d.py) | 3D scene, chase camera, and forecast ribbon |
| [`mpc_sim/__main__.py`](mpc_sim/__main__.py) | GUI and headless commands |

