# Double Pendulum Playground

Interactive double pendulum visualizer written in Python with Matplotlib. Drag either bob to reposition it, then release the mouse to watch the chaotic motion resume. Gravity and other physical parameters are configurable from the command line.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The only runtime dependencies are `numpy` and `matplotlib`.

## Running the demo

```bash
python double_pendulum.py --gravity 9.81
```

Suggested presets:

- Realistic metal rods + rubber joints (feels like a physical build):
  ```bash
  python double_pendulum.py --gravity 9.81 --damping 0.03 --joint-friction 0.18
  ```
- Extra-long second link for dramatic swoops:
  ```bash
  python double_pendulum.py --length1 1.0 --length2 2.0 --gravity 9.81 --damping 0.02 --joint-friction 0.08
  ```
- Heavy base link with a lightweight upper link (flip the lengths):
  ```bash
  python double_pendulum.py --length1 2.0 --length2 1.0 --mass1 1.5 --mass2 0.5 --gravity 9.81
  ```

Useful options:

- `--gravity` / `-g`: specify the gravitational acceleration (m/s²), e.g. `-g 1.62` for lunar gravity.
- `--length1`, `--length2`: rod lengths in meters.
- `--mass1`, `--mass2`: masses of the bobs.
- `--theta1`, `--theta2`: initial angles in degrees.
- `--time-step`: integration step size in seconds.
- `--damping`: linear damping coefficient; increase it to make the motion settle faster (use `0` for ideal motion).
- `--joint-friction`: Coulomb friction torque at each joint (in normalized units) to mimic rubber/metal joints.
- `--export-motion`: path to a CSV file containing timestamped angles (for hardware playback).
- `--record-duration`: total time captured inside the exported CSV.
- `--no-gui`: skip launching Matplotlib—useful when you only need data for motors.

While the window is open:

1. Click near either bob to grab it.
2. Drag the mouse to set the new angle (the rod length remains fixed).
3. Release the mouse button to let the system evolve again.

You can close the window or press `Ctrl+C` in the terminal to exit.

## Driving Real Stepper Hardware

To feed the simulated angles to a dual-stepper rig (e.g., hollow-shaft motor controlling the first link plus a coaxial second motor for the distal link):

1. Pick the environment you want (gravity, damping, friction, lengths, etc.).
2. Export the motion profile:
   ```bash
   python double_pendulum.py --gravity 9.81 --damping 0.03 --joint-friction 0.18 \
     --export-motion motion.csv --record-duration 20 --no-gui
   ```
   The CSV contains `time_s`, `theta1_rad`, `theta2_rad`, `omega1_rad_s`, `omega2_rad_s`.
3. On your controller (Arduino, Raspberry Pi, etc.) convert radians to motor steps. For example, if each motor is 200 steps/rev with 16× microstepping:
   ```python
   import csv, math

   STEPS_PER_RAD_AXIS1 = 200 * 16 / (2 * math.pi)
   STEPS_PER_RAD_AXIS2 = 200 * 16 / (2 * math.pi)

   with open("motion.csv") as f:
       reader = csv.DictReader(f)
       for row in reader:
           theta1 = float(row["theta1_rad"])
           theta2 = float(row["theta2_rad"])
           steps_axis1 = round(theta1 * STEPS_PER_RAD_AXIS1)
           steps_axis2 = round(theta2 * STEPS_PER_RAD_AXIS2)
           # Send steps_axis1/steps_axis2 over serial/SPI to your stepper drivers.
   ```
4. Stream the step targets at the same cadence as the simulation time step (`--time-step`). You can do this by buffering a few rows and scheduling them with a high-resolution timer on the microcontroller.

Tips:
- Tune `--damping` and `--joint-friction` to match the natural back-drive resistance of your physical links.
- If you need to offset for gear reductions, multiply the radians before converting to steps.
- For live closed-loop control later, you can reuse the same CSV idea but regenerate trajectories on demand and stream them directly.
