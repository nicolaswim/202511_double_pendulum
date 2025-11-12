#!/usr/bin/env python3
"""
Interactive double pendulum demo with draggable bobs and configurable gravity.

Run `python double_pendulum.py --gravity 1.62` to experience lunar gravity.
"""

from __future__ import annotations

import argparse
import csv
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np


@dataclass
class PendulumParams:
    l1: float = 1.0
    l2: float = 1.0
    m1: float = 1.0
    m2: float = 1.0
    g: float = 9.81
    damping: float = 0.02
    joint_friction: float = 0.05


class DoublePendulum:
    """Minimal double pendulum integrator using RK4."""

    def __init__(
        self,
        params: PendulumParams,
        theta1: float = np.radians(120),
        theta2: float = np.radians(-10),
        omega1: float = 0.0,
        omega2: float = 0.0,
    ) -> None:
        self.params = params
        self.state = np.array([theta1, omega1, theta2, omega2], dtype=float)

    def _derivatives(self, state: np.ndarray) -> np.ndarray:
        theta1, omega1, theta2, omega2 = state
        p = self.params
        delta = theta1 - theta2

        denom = 2 * p.m1 + p.m2 - p.m2 * np.cos(2 * delta)
        denom = np.where(np.abs(denom) < 1e-9, 1e-9, denom)  # prevent blow-ups

        dtheta1 = omega1
        dtheta2 = omega2

        domega1 = (
            -p.g * (2 * p.m1 + p.m2) * np.sin(theta1)
            - p.m2 * p.g * np.sin(theta1 - 2 * theta2)
            - 2 * np.sin(delta) * p.m2 * (omega2**2 * p.l2 + omega1**2 * p.l1 * np.cos(delta))
        ) / (p.l1 * denom)

        domega2 = (
            2
            * np.sin(delta)
            * (
                omega1**2 * p.l1 * (p.m1 + p.m2)
                + p.g * (p.m1 + p.m2) * np.cos(theta1)
                + omega2**2 * p.l2 * p.m2 * np.cos(delta)
            )
        ) / (p.l2 * denom)

        # Viscous damping + Coulomb friction capture energy loss in the joints.
        coulomb = np.where(np.abs([omega1, omega2]) < 1e-6, 0.0, np.sign([omega1, omega2]))
        domega1 -= p.damping * omega1 + p.joint_friction * coulomb[0]
        domega2 -= p.damping * omega2 + p.joint_friction * coulomb[1]

        return np.array([dtheta1, domega1, dtheta2, domega2], dtype=float)

    def step(self, dt: float) -> np.ndarray:
        """Advance the system by dt seconds using RK4."""
        s = self.state
        k1 = self._derivatives(s)
        k2 = self._derivatives(s + 0.5 * dt * k1)
        k3 = self._derivatives(s + 0.5 * dt * k2)
        k4 = self._derivatives(s + dt * k3)
        self.state = s + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        return self.state

    def positions(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return x and y coordinates for pivot, bob1, bob2."""
        theta1, _, theta2, _ = self.state
        x1 = self.params.l1 * np.sin(theta1)
        y1 = -self.params.l1 * np.cos(theta1)
        x2 = x1 + self.params.l2 * np.sin(theta2)
        y2 = y1 - self.params.l2 * np.cos(theta2)
        return np.array([0.0, x1, x2]), np.array([0.0, y1, y2])

    def set_bob_angle(self, bob_index: int, x: float, y: float) -> None:
        """Update the angle of bob_index (1 or 2) based on a desired cartesian point."""
        if bob_index == 1:
            l = self.params.l1
            if l == 0:
                return
            theta = np.arctan2(x / l, -y / l)
            self.state[0] = theta
            self.state[1] = 0.0
        elif bob_index == 2:
            xs, ys = self.positions()
            x1, y1 = xs[1], ys[1]
            l = self.params.l2
            if l == 0:
                return
            dx = (x - x1) / l
            dy = (y - y1) / l
            theta = np.arctan2(dx, -dy)
            self.state[2] = theta
            self.state[3] = 0.0


def build_params_from_args(args: argparse.Namespace) -> PendulumParams:
    return PendulumParams(
        l1=args.length1,
        l2=args.length2,
        m1=args.mass1,
        m2=args.mass2,
        g=args.gravity,
        damping=args.damping,
        joint_friction=args.joint_friction,
    )


def build_simulator(args: argparse.Namespace, params: PendulumParams | None = None) -> DoublePendulum:
    params = params or build_params_from_args(args)
    return DoublePendulum(
        params=params,
        theta1=np.radians(args.theta1),
        theta2=np.radians(args.theta2),
    )


class DoublePendulumAnimator:
    def __init__(self, args: argparse.Namespace) -> None:
        params = build_params_from_args(args)
        self.sim = build_simulator(args, params)
        self.dt = args.time_step
        self.dragging = False
        self.selected_bob = None
        self.trace = deque(maxlen=args.trace_points)

        total_length = params.l1 + params.l2
        padding = 0.3 * total_length

        self.fig, self.ax = plt.subplots(figsize=(6, 6))
        self.ax.set_aspect("equal")
        self.ax.set_xlim(-total_length - padding, total_length + padding)
        self.ax.set_ylim(-total_length - padding, total_length + padding)
        self.ax.set_title("Double Pendulum Playground")
        self.ax.axis("off")

        self.line, = self.ax.plot([], [], lw=2.5, color="#444444")
        self.bob1, = self.ax.plot([], [], "o", color="#2E86AB", markersize=14)
        self.bob2, = self.ax.plot([], [], "o", color="#C70039", markersize=14)
        self.trace_line, = self.ax.plot([], [], "-", lw=1.2, alpha=0.5, color="#C70039")
        self.info_text = self.ax.text(
            0.02,
            0.98,
            "",
            transform=self.ax.transAxes,
            va="top",
            ha="left",
            fontsize=9,
            color="#222222",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8, edgecolor="none"),
        )

        self.fig.canvas.mpl_connect("button_press_event", self._on_press)
        self.fig.canvas.mpl_connect("motion_notify_event", self._on_motion)
        self.fig.canvas.mpl_connect("button_release_event", self._on_release)

        self.anim = None  # assigned in run

    def _on_press(self, event) -> None:
        if event.inaxes != self.ax or event.xdata is None or event.ydata is None:
            return
        xs, ys = self.sim.positions()
        cursor = np.array([event.xdata, event.ydata])
        bob_positions = [np.array([xs[1], ys[1]]), np.array([xs[2], ys[2]])]

        distances = [np.linalg.norm(cursor - pos) for pos in bob_positions]
        min_dist = min(distances)
        threshold = 0.15 * (self.sim.params.l1 + self.sim.params.l2)

        if min_dist < threshold:
            self.selected_bob = distances.index(min_dist) + 1
            self.dragging = True

    def _on_motion(self, event) -> None:
        if not self.dragging or self.selected_bob is None:
            return
        if event.inaxes != self.ax or event.xdata is None or event.ydata is None:
            return
        self.sim.set_bob_angle(self.selected_bob, event.xdata, event.ydata)

    def _on_release(self, _event) -> None:
        self.dragging = False
        self.selected_bob = None

    def _step_simulation(self) -> None:
        if not self.dragging:
            self.sim.step(self.dt)

    def _update_artists(self):
        xs, ys = self.sim.positions()
        self.line.set_data(xs, ys)
        self.bob1.set_data([xs[1]], [ys[1]])
        self.bob2.set_data([xs[2]], [ys[2]])

        self.trace.append((xs[2], ys[2]))
        trace_x, trace_y = zip(*self.trace) if self.trace else ([], [])
        self.trace_line.set_data(trace_x, trace_y)

        self.info_text.set_text(
            "\n".join(
                [
                    f"Gravity: {self.sim.params.g:.2f} m/s²",
                    "Click and drag a bob to reposition.",
                    "Release to resume the simulation.",
                ]
            )
        )
        return self.line, self.bob1, self.bob2, self.trace_line, self.info_text

    def _update(self, _frame):
        self._step_simulation()
        return self._update_artists()

    def run(self) -> None:
        interval_ms = max(1, int(self.dt * 1000 / 1.5))
        self.anim = FuncAnimation(
            self.fig,
            self._update,
            interval=interval_ms,
            blit=True,
            cache_frame_data=False,
        )
        plt.show()


def export_motion_profile(args: argparse.Namespace) -> Path:
    params = build_params_from_args(args)
    sim = build_simulator(args, params)
    dt = max(1e-3, args.time_step)
    duration = max(dt, args.record_duration)
    steps = int(duration / dt)

    export_path = Path(args.export_motion).expanduser()
    export_path.parent.mkdir(parents=True, exist_ok=True)

    with export_path.open("w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["time_s", "theta1_rad", "theta2_rad", "omega1_rad_s", "omega2_rad_s"])
        current_time = 0.0
        for step in range(steps + 1):
            theta1, omega1, theta2, omega2 = sim.state
            writer.writerow([f"{current_time:.6f}", f"{theta1:.6f}", f"{theta2:.6f}", f"{omega1:.6f}", f"{omega2:.6f}"])
            if step == steps:
                break
            sim.step(dt)
            current_time += dt

    print(f"Wrote motion profile to {export_path} ({steps + 1} samples over {duration:.2f}s).")
    return export_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive double pendulum playground.")
    parser.add_argument("--gravity", "-g", type=float, default=9.81, help="Gravity in m/s^2.")
    parser.add_argument("--length1", type=float, default=1.0, help="Length of the first rod (m).")
    parser.add_argument("--length2", type=float, default=1.0, help="Length of the second rod (m).")
    parser.add_argument("--mass1", type=float, default=1.0, help="Mass of the first bob (kg).")
    parser.add_argument("--mass2", type=float, default=1.0, help="Mass of the second bob (kg).")
    parser.add_argument("--theta1", type=float, default=120.0, help="Initial angle of bob 1 (degrees).")
    parser.add_argument("--theta2", type=float, default=-10.0, help="Initial angle of bob 2 (degrees).")
    parser.add_argument("--time-step", type=float, default=0.01, help="Simulation time step in seconds.")
    parser.add_argument(
        "--trace-points", type=int, default=400, help="Number of points retained in the trailing trace."
    )
    parser.add_argument(
        "--damping",
        type=float,
        default=0.02,
        help="Linear damping coefficient applied to both bobs (s⁻¹). Use 0 for ideal motion.",
    )
    parser.add_argument(
        "--joint-friction",
        type=float,
        default=0.05,
        help="Dry friction torque term resisting motion at each joint. Set to 0 for frictionless joints.",
    )
    parser.add_argument(
        "--export-motion",
        type=str,
        help="Optional CSV file path to record time/angle data for hardware playback.",
    )
    parser.add_argument(
        "--record-duration",
        type=float,
        default=15.0,
        help="Duration in seconds for exported motion data (used with --export-motion).",
    )
    parser.add_argument(
        "--no-gui",
        action="store_true",
        help="Skip launching the Matplotlib window (useful when only exporting motion data).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.export_motion:
        export_motion_profile(args)
    if args.no_gui:
        return
    animator = DoublePendulumAnimator(args)
    animator.run()


if __name__ == "__main__":
    main()
