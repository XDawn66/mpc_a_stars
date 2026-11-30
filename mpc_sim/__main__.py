"""Run the visual simulator or step it from the terminal."""

import argparse
import json
from math import radians
from importlib.util import find_spec
from random import choice

from .model import DEMO, MAPS, CarControl, CarSettings, Control, Settings
from .simulator import Simulator


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--steps", type=int, help="Run this many manual steps without a window.")
    mode.add_argument("--3d", dest="show_3d", action="store_true", help="Show the 3D chase view and side map.")
    parser.add_argument("--speed", type=float, default=1.25, help="Headless speed in m/s.")
    parser.add_argument("--yaw-rate", type=float, default=0.0, help="Headless yaw rate in rad/s.")
    parser.add_argument("--car", action="store_true", help="Use front-wheel steering and acceleration.")
    parser.add_argument("--acceleration", type=float, default=0.8, help="Headless car acceleration in m/s².")
    parser.add_argument("--steering", type=float, default=0.0, help="Headless front steering angle in degrees.")
    args = parser.parse_args()
    if args.show_3d and find_spec("panda3d") is None:
        parser.error("--3d requires Panda3D. Install it with python -m pip install panda3d.")
    scenario = choice(MAPS) if args.steps is None else DEMO
    sim = Simulator(scenario, Settings(car=CarSettings() if args.car else None))
    if args.steps is None:
        from .gui import launch

        launch(sim, show_3d=args.show_3d)
        return

    if args.steps < 0:
        parser.error("--steps must be nonnegative.")
    car = sim.settings.car
    try:
        if car is not None:
            control = CarControl(args.acceleration, radians(args.steering))
            car.check_control(control)
        else:
            control = Control(args.speed, args.yaw_rate)
            sim.settings.check_control(control)
    except ValueError as exc:
        parser.error(str(exc))

    for _ in range(args.steps):
        if sim.step(control).collision:
            break

    print(json.dumps({
        "time": sim.time,
        "truth": vars(sim.truth),
        "sensors": vars(sim.reading),
        "applied_control": vars(sim.applied_control),
        "collision": sim.collision,
    }, indent=2))


if __name__ == "__main__":
    main()
