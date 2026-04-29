#!/usr/bin/env python3
"""
DoodleBot – Tool-Frame Drawing with Milo + UR

High-level behavior:
- Connect to a UR robot and a Humatics Milo base station.
- Track a rigid-body of 4 Milo transponders mounted in front of the robot.
- Use the Milo→Robot transform to convert Milo pose into robot base frame.
- Move the robot TCP above that point, then down to the paper.
- Draw a shape (∞ or +) in the TOOL frame using poseTrans.
- Lift up, go home, wait so you can move the table, repeat.
"""

import sys
import time
import math
import random
import signal
import numpy as np
import humatics_milo as milo

from typing import Tuple
from rtde_control import RTDEControlInterface
from rtde_receive import RTDEReceiveInterface
from sim_centroid_calc import (
    register_transponders,
    set_transponder_positions,
    set_state as sim_set_state,
)


# USER CONFIGURATION

# ---------------- Robot & Milo connection ----------------
ROBOT_IP = "127.0.0.1"  # UR robot IP address
BASE_STATION_URL = "http://localhost:8080"  # Milo base station URL

# Home joint angles (degrees) for the home pose
HOME_JOINTS_DEG = [91.68, -128.36, 131.28, 0.0, 90.00, 0.0]

# Motion & sampling parameters
SPEED = 0.05  # General linear speed (m/s)
ACCEL = 0.05  # General linear acceleration (m/s^2)
SAMPLES = 500  # Number of Milo samples to average per cycle
SLEEP_BETWEEN_RUNS = 15.0  # Seconds to wait so you can move the table

# Drawing height & shape parameters
PEN_DOWN_DELTA = 0.021  # Distance from Milo cluster height down to paper (m)
LIFT_HEIGHT = 0.010  # Lift height after drawing (m)
A = 0.16  # Infinity "size" parameter (meters)
DT = 0.02  # Servo period (seconds)

# Which shape to draw:
# - "plus" uses draw_plus_pattern()
# - "infinity" uses draw_infinity()
SHAPE = "infinity"

# Simulate Table Changes
# - "True" if the demo is simulated and will move the transponders in milo_sim
# - "False" table will be moved with real hardware
IS_SIM = True


# Milo → Robot Transform (H2)
# These values come from transformdiscovery.cpp (Milo SDK)

T_vec = np.array(
    [
        2.265428180262436,
        -0.763313702185384,
        -0.077995130500771,
    ]
)

q_wxyz = np.array(
    [
        0.001597193457769,
        -0.701718285972871,
        0.012240891684635,
        0.712347567325894,
    ]
)


def quat_to_R_from_wxyz(q: np.ndarray) -> np.ndarray:
    """
    Convert Euler quaternion (w, x, y, z) to a 3×3 rotation matrix.

    This uses the standard quaternion → rotation matrix formula.
    """
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


# Rotation matrix from Milo frame to Robot frame
R_H2 = quat_to_R_from_wxyz(q_wxyz)


def milo_to_robot_H2(p_milo: np.ndarray) -> np.ndarray:
    """
    Transform a 3D point from Milo coordinates to robot base coordinates.

    p_robot = R^T * (p_milo - T_vec)

    This matches the convention used by transformdiscovery.cpp.
    """
    return R_H2.T @ (p_milo - T_vec)


# Helper Math (for debugging / yaw analysis)


def rotvec_to_R(rotvec: np.ndarray) -> np.ndarray:
    """
    Convert a rotation vector (axis * angle) to a 3×3 rotation matrix
    using Rodrigues' formula.
    """
    theta = np.linalg.norm(rotvec)
    if theta < 1e-9:
        return np.eye(3)
    k = rotvec / theta
    K = np.array(
        [
            [0, -k[2], k[1]],
            [k[2], 0, -k[0]],
            [-k[1], k[0], 0],
        ]
    )
    return np.eye(3) + math.sin(theta) * K + (1 - math.cos(theta)) * (K @ K)


def yaw_from_R(R: np.ndarray) -> float:
    """
    Extract yaw (rotation about Z axis) from a 3×3 rotation matrix.
    This is only used for logging and debugging (not for control).
    """
    return math.atan2(R[1, 0], R[0, 0])


def angle_diff(a: float, b: float) -> float:
    """
    Compute shortest signed angle from b to a (both in radians).
    Result is in (-pi, pi].
    """
    return (a - b + math.pi) % (2 * math.pi) - math.pi


# Rotate TCP about its own axes


def rotate_tcp_no_pose_trans(
    x_deg: float = 0,
    y_deg: float = 0,
    z_deg: float = 0,
    speed: float = 0.05,
    accel: float = 0.2,
):
    """
    Rotate the TCP around its own X/Y/Z axes by given degrees WITHOUT
    using poseTrans.

    This is useful if you later want to compensate Milo yaw by rotating
    the tool about its own Z axis. Currently **not called** in main()
    but kept here as a utility.
    """
    pose_cur = rtde_r.getActualTCPPose()
    x, y, z, rx, ry, rz = pose_cur

    print(
        f"\n[ROT] Current pose xyz = {np.round([x, y, z], 4)}, "
        f"rotvec = {np.round([rx, ry, rz], 4)}"
    )

    # Convert current rotvec → rotation matrix
    theta = math.sqrt(rx * rx + ry * ry + rz * rz)
    if theta < 1e-6:
        R = np.eye(3)
    else:
        kx, ky, kz = rx / theta, ry / theta, rz / theta
        c, s, v = math.cos(theta), math.sin(theta), 1 - math.cos(theta)
        R = np.array(
            [
                [kx * kx * v + c, kx * ky * v - kz * s, kx * kz * v + ky * s],
                [ky * kx * v + kz * s, ky * ky * v + c, ky * kz * v - kx * s],
                [kz * kx * v - ky * s, kz * ky * v + kx * s, kz * kz * v + c],
            ]
        )

    # Desired incremental rotations (about TCP axes) in radians
    dx, dy, dz = map(math.radians, [x_deg, y_deg, z_deg])

    Rx = np.array(
        [
            [1, 0, 0],
            [0, math.cos(dx), -math.sin(dx)],
            [0, math.sin(dx), math.cos(dx)],
        ]
    )
    Ry = np.array(
        [
            [math.cos(dy), 0, math.sin(dy)],
            [0, 1, 0],
            [-math.sin(dy), 0, math.cos(dy)],
        ]
    )
    Rz = np.array(
        [
            [math.cos(dz), -math.sin(dz), 0],
            [math.sin(dz), math.cos(dz), 0],
            [0, 0, 1],
        ]
    )

    # New desired rotation matrix
    Rdelta = Rz @ (Ry @ Rx)
    Rnew = Rdelta @ R

    # Convert back to rotation vector
    tr = np.trace(Rnew)
    tr = max(min(tr, 3), -1)
    theta_new = math.acos((tr - 1) / 2)
    if abs(theta_new) < 1e-6:
        rxn = ryn = rzn = 0.0
    else:
        denom = 2 * math.sin(theta_new)
        rxn = (Rnew[2, 1] - Rnew[1, 2]) / denom * theta_new
        ryn = (Rnew[0, 2] - Rnew[2, 0]) / denom * theta_new
        rzn = (Rnew[1, 0] - Rnew[0, 1]) / denom * theta_new

    target = [x, y, z, rxn, ryn, rzn]
    print(
        f"[ROT] Commanding Δ({x_deg}, {y_deg}, {z_deg})° "
        f"→ new rotvec = {np.round([rxn, ryn, rzn], 4)}"
    )

    rtde_c.moveL(target, speed, accel, True)
    time.sleep(0.3)

    pose_new = rtde_r.getActualTCPPose()
    xyz_diff = np.array(pose_new[:3]) - np.array(pose_cur[:3])
    print(f"[ROT] Rotation complete. ΔXYZ = {np.round(xyz_diff * 1000, 3)} mm")
    return target


# INTERRUPT HANDLER
stop_requested = False


def signal_handler(sig, frame):
    """
    When Ctrl+C is pressed, set a global flag so the main loop
    finishes the current cycle and exits gracefully.
    """
    global stop_requested
    stop_requested = True
    rtde_c.stopScript()
    print("\nCtrl+C pressed — stopping robot safely...")


# MILO POSE CAPTURE
def get_one_milo_pose(bs_frame, pose_handle, target_samples=500):
    """
    Capture a number of Milo pose samples and return their averaged pose.

    - We subscribe a callback to Milo pose updates.
    - We collect 'target_samples' samples.
    - We skip the first 10 samples (warm-up / initial noise).
    - We average position and quaternion separately.

    Returns:
        (True, mean_p, mean_q)
        mean_p: np.array([x, y, z]) in Milo frame
        mean_q: normalized quaternion [w, x, y, z]
    """
    samples_p = []
    samples_q = []

    def cb(data):
        p = np.array(
            [data.position.x, data.position.y, data.position.z],
            dtype=float,
        )
        q = np.array(
            [
                data.orientation.w,
                data.orientation.x,
                data.orientation.y,
                data.orientation.z,
            ],
            dtype=float,
        )
        samples_p.append(p)
        samples_q.append(q)

    out = milo.outputs.add_event_callback(cb)
    out.subscribe_to_pose(pose_handle, bs_frame)

    print(f"Collecting {target_samples} Milo samples...")
    while len(samples_p) < target_samples:
        # Busy-wait; Milo callback fills samples_p / samples_q
        pass

    # Drop the first 10 samples to avoid startup noise
    valid_p = samples_p[10:]
    valid_q = samples_q[10:]

    mean_p = np.mean(valid_p, axis=0)
    mean_q = np.mean(valid_q, axis=0)
    mean_q /= np.linalg.norm(mean_q)

    print(f"[MILO AVG] Collected {len(samples_p)} samples (skipped 10).")
    print(f"[MILO AVG] mean_p = {mean_p}, mean_q = {mean_q}")
    return True, mean_p, mean_q


# TOOL-FRAME DRAWING FUNCTIONS


def draw_infinity(
    rtde_c,
    rtde_r,
    center_xyz,
    z_offset,
    a=0.05,
    speed=0.05,
    dt=0.02,
    num_points=400,
    loops=1,
):
    """
    Draw an infinity (∞) shape in the TCP's TOOL frame (X–Z plane).

    Steps:
    - Take current TCP pose as the "center".
    - Move to that center + z_offset.
    - Generate infinity path in local tool coordinates (x,z).
    - Use poseTrans(center_pose, local_wp) to map to BASE frame.
    """
    print("\n--- Drawing infinity (TOOL FRAME X–Z) ---")

    # Base pose for the drawing (lifted by z_offset)
    center_pose = rtde_r.getActualTCPPose()
    center_pose[2] += z_offset
    rtde_c.moveL(center_pose, speed, 0.3)
    time.sleep(0.1)

    # Build local infinity path in tool frame
    waypoints_local = []
    for i in range(num_points):
        t = 2 * math.pi * (i / num_points)
        denom = math.sin(t) ** 2 + 1.0

        x_local = (a * math.sqrt(2) * math.cos(t)) / denom
        z_local = (a * math.sqrt(2) * math.cos(t) * math.sin(t)) / denom
        waypoints_local.append([x_local, 0.0, z_local, 0, 0, 0])

    # Start at the point closest to the tool origin (0,0,0)
    distances = [math.sqrt(wp[0] ** 2 + wp[2] ** 2) for wp in waypoints_local]
    min_idx = int(np.argmin(distances))

    ordered = waypoints_local[min_idx:] + waypoints_local[:min_idx]
    # Add a few extra points at the end to smooth the closure
    for i in range(4):
        ordered.append(ordered[i])

    print(f"Start index = {min_idx}  |  Total waypoints = {len(ordered)}")

    # Draw using servoL for smooth motion
    for loop in range(loops):
        print(f"Loop {loop + 1}/{loops}")
        for local_wp in ordered:
            target = rtde_c.poseTrans(center_pose, local_wp)
            rtde_c.servoL(target, speed, 0.3, dt, 0.125, 300)
            time.sleep(dt)

    rtde_c.servoStop()
    print("Infinity completed.\n")


def draw_plus_pattern(
    rtde_c,
    rtde_r,
    center_xyz,
    up_len=0.05,
    down_len=0.05,
    right_len=0.05,
    left_len=0.05,
    lift=0.010,
    speed=0.05,
    dt=0.02,
):
    """
    Draw a plus (+) pattern in TOOL frame (X–Z plane).

    - Arms are defined as offsets in the tool frame.
    - Each arm:
        1) Moves out to end point.
        2) Lifts up by 'lift'.
        3) Returns to center while lifted.
        4) Lowers back to drawing plane.
    """
    print("\n--- PLUS in tool frame (X–Z plane, with lift and return) ---")

    # Center pose in BASE frame (current TCP pose)
    center_pose = rtde_r.getActualTCPPose()

    # TOOL-frame offsets for each arm
    arms = {
        "up": [0, 0, up_len, 0, 0, 0],
        "down": [0, 0, -down_len, 0, 0, 0],
        "right": [right_len, 0, 0, 0, 0, 0],
        "left": [-left_len, 0, 0, 0, 0, 0],
    }

    def draw_arm(name, local_offset):
        print(f"\n→ Drawing {name.upper()} arm")

        # 1) End of arm in BASE frame
        arm_end = rtde_c.poseTrans(center_pose, local_offset)

        # 2) Move linearly to arm end
        rtde_c.moveL(arm_end, speed, speed)
        time.sleep(dt)

        # 3) Lift up in Z
        lifted = arm_end.copy()
        lifted[2] += lift
        rtde_c.moveL(lifted, speed, speed)
        time.sleep(dt)

        # 4) Return above center (still lifted)
        lifted_center = center_pose.copy()
        lifted_center[2] += lift
        rtde_c.moveL(lifted_center, speed, speed)
        time.sleep(dt)

        # 5) Lower back to center drawing plane
        rtde_c.moveL(center_pose, speed, speed)
        time.sleep(dt)

    # Draw all 4 arms
    for name, offset in arms.items():
        draw_arm(name, offset)

    print("\nPlus completed.\n")


def move_transponder_randomly() -> Tuple[float, float]:
    base_centroid = np.array([0.0, -0.5, 0.3])

    # add random deviations to simulate moving the table [-0.1, 0.1]
    deviation_amount = 0.1
    movement_x = random.uniform(-deviation_amount, deviation_amount)
    movement_y = random.uniform(-deviation_amount, deviation_amount)

    base_centroid[0] += movement_x
    base_centroid[1] += movement_y
    # keep height the same

    register_transponders()
    set_transponder_positions(base_centroid)
    sim_set_state("RUN")
    return movement_x, movement_y


# MAIN LOOP


def main():
    if len(sys.argv) < 3:
        print(f"Usage: {sys.argv[0]} milo_user milo_pass [base_url]")
        sys.exit(1)

    user, pw = sys.argv[1], sys.argv[2]
    url = sys.argv[3] if len(sys.argv) >= 4 else BASE_STATION_URL

    # Convert HOME joint angles to radians for moveJ
    home_rad = [math.radians(d) for d in HOME_JOINTS_DEG]

    # ---------------- Connect to Milo ----------------
    print("Connecting to Milo base station...")
    milo.set_min_log_level(milo.LogLevel.Warning)
    bs_frame = milo.frames.get_root_frame()
    milo.base_stations.add(url, user, pw, bs_frame)

    # Rigid-body points (XPIDs) and model offsets
    # These IDs and offsets must match your physical transponder mount.
    pt1 = milo.points.add(0xE4670A21)
    pt2 = milo.points.add(0x785E8304)
    pt3 = milo.points.add(0xADEC3365)
    pt4 = milo.points.add(0x834F498D)
    model = [
        (pt1, (-0.003079, -0.200965, -0.361520)),
        (pt2, (-0.004423, 0.217565, -0.326064)),
        (pt3, (0.005202, 0.184853, 0.335821)),
        (pt4, (0.002301, -0.201453, 0.351764)),
    ]
    pose_handle = milo.poses.add(model, bs_frame)

    # These are used just for logging / sanity checks between cycles
    prev_p_milo = None
    prev_target_robot = None
    yaw_ref = None

    # Main loop: run until Ctrl+C
    while not stop_requested:
        # -------- 1) Move robot to HOME --------
        print(f"\n→ Moving to HOME joints {HOME_JOINTS_DEG}")
        rtde_c.moveJ(home_rad, 1.0, 1.0)
        print("Reached HOME.")
        print(f"[DEBUG] Current pose: {rtde_r.getActualTCPPose()}")

        # -------- 2) Get Milo pose (averaged) --------
        print("Acquiring current Milo pose...")
        ok, p_milo, q_milo = get_one_milo_pose(
            bs_frame,
            pose_handle,
            target_samples=int(SAMPLES),
        )
        if not ok:
            print("[ERROR] Milo pose failed, retrying...")
            time.sleep(1.0)
            continue

        # Convert Milo quaternion → rotation matrix, then yaw (for logging only)
        R_milo = quat_to_R_from_wxyz(
            np.array([q_milo[0], q_milo[1], q_milo[2], q_milo[3]])
        )
        yaw_milo = yaw_from_R(R_milo)
        print(f"[MILO] p={np.round(p_milo, 6)}, yaw={math.degrees(yaw_milo):.3f}°")

        # -------- 3) Transform Milo position → robot base frame --------
        target_robot = milo_to_robot_H2(p_milo)
        # target_robot = [0.05, -0.329, 0.324]  # testing for sim
        print(f"[TARGET] Robot frame target XYZ = {np.round(target_robot, 6)}")

        # -------- 4) Reference yaw tracking (for debug only) --------
        if yaw_ref is None:
            yaw_ref = yaw_milo
            print(f"[INIT] Reference yaw set to {math.degrees(yaw_ref):.3f}°")
            delta_yaw = 0.0
        else:
            delta_yaw = angle_diff(yaw_milo, yaw_ref)

        if prev_p_milo is not None and prev_target_robot is not None:
            dist_milo = np.linalg.norm(p_milo - prev_p_milo)
            dist_robot = np.linalg.norm(target_robot - prev_target_robot)
            print(
                f"[ΔCHECK] |Δp| Milo={dist_milo:.6f} m "
                f"|Δp| Robot={dist_robot:.6f} m "
                f"|Δyaw (ref)|={math.degrees(delta_yaw):.3f}°"
            )
        else:
            print("[INIT] First run — no previous pose to diff against.")

        # -------- 5) Move TCP above target point --------
        print("Moving robot to target position...")
        cur_pose = rtde_r.getActualTCPPose()
        tgt_pose = cur_pose[:]  # Copy current pose
        tgt_pose[0:3] = target_robot  # Replace xyz with transformed Milo xyz
        rtde_c.moveL(tgt_pose, SPEED, ACCEL)
        print("Reached target pose.")

        # -------- 5B) Apply rotation compensation BEFORE pen down --------
        # This rotates the TCP about its OWN Z axis (tool axis),
        # so the drawing orientation stays consistent even if the Milo rigid-body rotates.
        delta_yaw_deg = math.degrees(delta_yaw)

        print(f"[ROT] Compensating Milo yaw by rotating TCP Z = {-delta_yaw_deg:.3f}°")

        rotate_tcp_no_pose_trans(
            z_deg=-delta_yaw_deg,  # IMPORTANT: negative sign matches the old version
            speed=SPEED,
            accel=0.2,
        )

        time.sleep(0.5)

        # -------- 6) Move down to the paper --------
        down_pose = rtde_r.getActualTCPPose()
        down_target = down_pose[:]
        down_target[2] -= PEN_DOWN_DELTA  # apply fixed Z offset
        print(f"[DEBUG] Current pose: {rtde_r.getActualTCPPose()}")
        print(f"[DOWN] Z: {down_pose[2]:.6f} → {down_target[2]:.6f}")
        rtde_c.moveL(down_target, 0.02, 0.02)
        print("[DOWN] Reached drawing height.")

        # -------- 7) Draw pattern in TOOL FRAME --------
        if SHAPE == "infinity":
            draw_infinity(
                rtde_c,
                rtde_r,
                down_target[:3],
                z_offset=0.0,
                a=A,
                speed=SPEED,
                dt=DT,
            )
        else:  # default to plus
            draw_plus_pattern(
                rtde_c,
                rtde_r,
                down_target[:3],
                up_len=0.10,
                down_len=0.10,
                right_len=0.10,
                left_len=0.10,
                speed=SPEED,
                dt=DT,
            )

        # -------- 8) Lift off the paper + go HOME --------
        lift_pose = rtde_r.getActualTCPPose()
        lift_pose[2] += LIFT_HEIGHT
        print(f"[LIFT] Z: {rtde_r.getActualTCPPose()[2]:.6f} → {lift_pose[2]:.6f}")
        rtde_c.moveL(lift_pose, SPEED, ACCEL)

        print("Returning to HOME...")
        rtde_c.moveJ(home_rad, 1.0, 1.0)
        print("HOME reached.")

        # -------- 9) Save state for next iteration (for logging) --------
        prev_p_milo = p_milo.copy()
        prev_target_robot = target_robot.copy()

        # -------- 10) Wait so you can move the table --------
        print(f"\Waiting {SLEEP_BETWEEN_RUNS:.0f}s so you can move the table...")

        # Update posistion of transponders in sim
        if IS_SIM:
            move_x, move_y = move_transponder_randomly()
            print(f"[SIM] Table Moved by X: {move_x} Y: {move_y}")

        for _ in range(int(SLEEP_BETWEEN_RUNS * 10)):
            if stop_requested:
                break
            time.sleep(0.1)


# Register signal handler
signal.signal(signal.SIGINT, signal_handler)


if __name__ == "__main__":
    try:
        print("Connecting to UR robot...")
        rtde_c = RTDEControlInterface(ROBOT_IP)
        rtde_r = RTDEReceiveInterface(ROBOT_IP)
        print("UR connected.")

        main()

    except KeyboardInterrupt:
        print("\nstopping robot safely...")
