#!/usr/bin/env python3
"""
UR Accuracy Test – Plus Pattern

Goal:
- Draw a configurable plus (+) pattern with the UR robot.
- Vary arm length, rotation, and offsets.
- Measure the drawn lengths on paper (with a ruler/caliper) and compare
  against the commanded values to check UR accuracy, repeatability, and
  scaling on each axis and orientation.
"""

import time
import math
import numpy as np
from rtde_control import RTDEControlInterface
from rtde_receive import RTDEReceiveInterface


# CONFIGURATION

ROBOT_IP = "192.168.1.199"

SPEED = 0.05               # Linear speed (m/s)
ACCEL = 0.05               # Linear acceleration (m/s^2)
LIFT_HEIGHT = 0.010        # 10 mm lift between strokes
Z_DOWN_OFFSET = 0.0058     # How far to go down from center pose to touch paper
DT = 0.02                  # Delay between moves (s)

# Home joint angles (deg) – for pen mount home pose
HOME_JOINTS_DEG = [91.68, -128.36, 131.28, 0.0, 90.00, 90.0]


# CONNECT TO ROBOT

print("Connecting to UR robot...")
rtde_c = RTDEControlInterface(ROBOT_IP)
rtde_r = RTDEReceiveInterface(ROBOT_IP)
print("UR connected.")


# DRAW PLUS PATTERN

def draw_plus_pattern(rtde_c, rtde_r, center_pose,
                      up_len=0.05, down_len=0.05,
                      right_len=0.05, left_len=0.05,
                      lift=LIFT_HEIGHT, speed=SPEED,
                      offset_x=0.0, offset_y=0.0,
                      rotation_deg=0.0):
    """
    Draw a configurable plus (+) pattern.

    Parameters:
        center_pose   : 6D UR pose [x,y,z,rx,ry,rz] selected as the center above the page.
        up_len        : length of the "up" arm (m)
        down_len      : length of the "down" arm (m)
        right_len     : length of the "right" arm (m)
        left_len      : length of the "left" arm (m)
        lift          : how much to lift between strokes (m)
        speed         : linear speed (m/s)
        offset_x/y    : shift the center in base frame (m)
        rotation_deg  : rotate the cross about Z (deg)

    Idea:
        - Start at center above page.
        - Go down by Z_DOWN_OFFSET to pen contact.
        - Draw each arm by moving linearly from center to arm end.
        - Lift, return to center, lower, repeat.
    """
    print("\n--- Drawing Configurable Plus Pattern ---")

    base_pose = np.array(center_pose, dtype=float)
    x0, y0, z0 = base_pose[:3]
    print(f"Base center: ({x0:.3f}, {y0:.3f}, {z0:.3f})")

    # Apply XY offset to center (if desired)
    x0 += offset_x
    y0 += offset_y
    print(f"Offset applied → new center: ({x0:.3f}, {y0:.3f})")

    # Rotation matrix about Z for rotating the pattern
    theta = math.radians(rotation_deg)
    Rz = np.array([
        [math.cos(theta), -math.sin(theta), 0],
        [math.sin(theta),  math.cos(theta), 0],
        [0,               0,               1],
    ])
    print(f"Rotation: {rotation_deg:.1f}°")

    # Arm directions in local pattern coordinates
    # Note: signs here are tuned for your setup; don't change unless your axes differ.
    arms_local = {
        "up":    np.array([0, -up_len, 0]),
        "down":  np.array([0,  down_len, 0]),
        "right": np.array([-right_len, 0, 0]),
        "left":  np.array([ left_len,  0, 0]),
    }

    def move_linear(target_xyz, label):
        """Helper: move TCP linearly to target_xyz, keep orientation from base_pose."""
        pose = base_pose.copy()
        pose[:3] = target_xyz
        print(f"→ Moving {label} to {np.round(target_xyz, 4)}")
        rtde_c.moveL(pose.tolist(), speed, ACCEL)
        time.sleep(DT)

    # 1) Move to center above page
    start_pos = np.array([x0, y0, z0])
    move_linear(start_pos, "to drawing plane")

    # 2) Go slightly down to drawing height (pen touching page)
    pen_down = start_pos.copy()
    pen_down[2] -= Z_DOWN_OFFSET
    move_linear(pen_down, f"down by {Z_DOWN_OFFSET*1000:.1f} mm (pen down)")

    # 3) Draw each arm (if non-zero length)
    for name, offset_local in arms_local.items():
        if np.isclose(np.linalg.norm(offset_local), 0.0):
            continue  # skip if length is zero

        # Rotate local arm vector about Z
        offset_rot = (Rz @ offset_local).flatten()
        print(f"\nDrawing {name.upper()} arm (offset: {np.round(offset_rot*1000, 2)} mm)...")

        # 3a) Move to arm end (drawing stroke)
        end_pos = pen_down + offset_rot
        move_linear(end_pos, f"{name} arm end")

        # 3b) Lift up at end of stroke
        lifted = end_pos.copy()
        lifted[2] += lift
        move_linear(lifted, "lift up")

        # 3c) Return to center (lifted)
        lifted_center = pen_down.copy()
        lifted_center[2] += lift
        move_linear(lifted_center, "back to center (lifted)")

        # 3d) Lower back to drawing height for next arm
        move_linear(pen_down, "lower to start height")

    # 4) Final lift before exiting
    final_lift = pen_down.copy()
    final_lift[2] += lift
    move_linear(final_lift, "final lift up")

    print("\nPattern completed.")
    time.sleep(1.0)


# ==============================
# MAIN
# ==============================

def main():
    home_rad = [math.radians(d) for d in HOME_JOINTS_DEG]

    print(f"\n→ Moving to home joints (deg): {HOME_JOINTS_DEG}")
    # Uncomment to actually send robot home:
    # rtde_c.moveJ(home_rad, 1.0, 1.0)
    print("Reached home (simulated).")

    # ---- Center pose above the test page ----
    # IMPORTANT:
    # 1) Jog the robot so the TCP is centered above the page.
    # 2) Read the current TCP pose from the UR teach pendant or a script.
    # 3) Paste that 6D pose here as [x, y, z, rx, ry, rz].
    plus_center = [
        0.023464485655497815,
       -0.3894519763688656,
       -0.034003889278037464,
        1.5963517729260568,
       -0.05385778816454206,
       -0.04570146046495467,
    ]

    # ---- Example test: 150 mm arms, rotated 0°, with no XY offset ----
    draw_plus_pattern(
        rtde_c,
        rtde_r,
        center_pose=plus_center,
        up_len=0.150,    # command 150 mm
        down_len=0.150,
        right_len=0.150,
        left_len=0.150,
        offset_x=0.0,    # shift where the cross is drawn
        offset_y=-0.0,
        rotation_deg=0.0, # try 0°, 45°, 90°, etc. to test orientation accuracy
    )

    # You can add more calls here with different lengths / rotations, e.g.:
    # draw_plus_pattern(rtde_c, rtde_r, plus_center,
    #                   up_len=0.10, down_len=0.10,
    #                   right_len=0.10, left_len=0.10,
    #                   offset_x=0.0, offset_y=0.0,
    #                   rotation_deg=45.0)

    print(f"\n→ Moving back to home joints (deg): {HOME_JOINTS_DEG}")
    # rtde_c.moveJ(home_rad, 1.0, 1.0)
    print("Reached home (simulated).")

    rtde_c.stopScript()
    print("RTDE script stopped, test complete.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nCtrl+C — stopping safely.")
        rtde_c.stopScript()
