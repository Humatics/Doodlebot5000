import sys, time, math, signal, numpy as np
import humatics_milo as milo
from rtde_control import RTDEControlInterface
from rtde_receive import RTDEReceiveInterface

# ---------------- CONFIG ----------------
ROBOT_IP = "192.168.1.199"
BASE_STATION_URL = "http://localhost:8080"
HOME_JOINTS_DEG = [91.68, -128.36, 131.28, 0.0, 90.00, 0.0]
SPEED = 0.05
ACCEL = 0.05
SAMPLES = 500.0
SLEEP_BETWEEN_RUNS = 15.0
DELTA = 0.026

print("Connecting to UR robot...")
rtde_c = RTDEControlInterface(ROBOT_IP)
rtde_r = RTDEReceiveInterface(ROBOT_IP)
print("UR connected.")

# ---- H2 Transform (Milo → Robot) ----
T_vec = np.array([2.27735, -0.733999, -0.118029])
q_wxyz = np.array([0.00366519, 0.704308, -0.000470192, 0.709885])

# Model fit error: 0.00289972
# Pose position: <2.27735, -0.733999, -0.118029>
# Pose orientation: <w=-0.00366519, x=-0.704308, y=-0.000470192, z=0.709885>


def quat_to_R_from_wxyz(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2*(y*y + z*z),   2*(x*y - z*w),       2*(x*z + y*w)],
        [2*(x*y + z*w),       1 - 2*(x*x + z*z),   2*(y*z - x*w)],
        [2*(x*z - y*w),       2*(y*z + x*w),       1 - 2*(x*x + y*y)]
    ])

R_H2 = quat_to_R_from_wxyz(q_wxyz)
def milo_to_robot_H2(p):
    return R_H2.T @ (p - T_vec) #transform from milo to robot 

# ---------------- INTERRUPT HANDLER ----------------
stop_requested = False
def signal_handler(sig, frame):
    global stop_requested
    stop_requested = True
    rtde_c.stopScript()
    print("\nCtrl+C pressed — stopping robot safely...")

# ---------------- Math helpers ----------------
def rotvec_to_R(rotvec):
    theta = np.linalg.norm(rotvec)
    if theta < 1e-9:
        return np.eye(3)
    k = rotvec / theta
    K = np.array([[0, -k[2], k[1]],
                  [k[2], 0, -k[0]],
                  [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(theta)*K + (1 - math.cos(theta))*(K @ K)

def yaw_from_R(R):
    return math.atan2(R[1, 0], R[0, 0])

def angle_diff(a, b):
    return (a - b + math.pi) % (2 * math.pi) - math.pi

# ------------------- plus pattern --------------------------------

def draw_plus_pattern(rtde_c, rtde_r, center, arm_len=0.05, speed=0.05, dt=0.02):

    print("\nStarting plus (+) pattern...")

    # Current TCP center
    center_pose = rtde_r.getActualTCPPose()
    x0, y0, z0 = center_pose[:3]

    # Define arm endpoints (in meters)
    points = {
        "up":    [x0, y0 + arm_len, z0],
        "up_lift":    [x0, y0 + arm_len, z0 + 0.01],
        "down":  [x0, y0 - arm_len, z0],
        "down_lift":    [x0, y0 - arm_len, z0+ 0.01],
        "right": [x0 + arm_len, y0, z0],
        "right_lift":    [x0 + arm_len, y0, z0+ 0.01],
        "left":  [x0 - arm_len, y0, z0],
        "left_lift":    [x0 - arm_len, y0, z0+ 0.01],
    }

    print(f"Center = ({x0:.3f}, {y0:.3f}, {z0:.3f}), Arm length = {arm_len*1000:.0f} mm")

    # Helper: move linearly
    def move_to(target, label):
        pose = rtde_r.getActualTCPPose()
        pose[:3] = target
        print(f"→ Moving {label} to {np.round(target, 4)}")
        rtde_c.moveL(pose, speed, speed)
        time.sleep(dt)

    # Draw vertical line
    move_to(points["up"], "up")
    move_to(points["up_lift"], 'up_lift')
    move_to([x0, y0, z0 + 0.01], "back to center")
    move_to([x0, y0, z0], "back to center")
    move_to(points["down"], "down_lift")
    move_to(points["down_lift"], "down_lift")
    move_to([x0, y0, z0 + 0.01], "back to center")
    move_to([x0, y0, z0], "back to center")

    # Draw horizontal line
    move_to(points["right"], "right")
    move_to(points["right_lift"], "right_lift")
    move_to([x0, y0, z0 + 0.01], "back to center")
    move_to([x0, y0, z0], "back to center")
    move_to(points["left"], "left")
    move_to(points["left_lift"],"left_lift")
    move_to([x0, y0, z0 + 0.01], "back to center")
    move_to([x0, y0, z0], "back to center")

    print("Plus (+) pattern completed.\n")


# ---------------- Infinity drawing ----------------
def draw_infinity(rtde_c, rtde_r, center, z_offset, a=0.16, speed=0.05,
                  dt=0.02, num_points=400, loops=1, extra_points=100,
                  delta_yaw=0.0):

    center_pose = rtde_r.getActualTCPPose()
    rx, ry, rz = center_pose[3:6]
    R_tcp = rotvec_to_R(np.array([rx, ry, rz]))
    yaw = yaw_from_R(R_tcp)
    total_yaw = yaw + delta_yaw

    print(f"Detected TCP yaw={math.degrees(yaw):.2f}°, "
          f"Δyaw={math.degrees(delta_yaw):.2f}°, "
          f"using total_yaw={math.degrees(total_yaw):.2f}°")

    def generate_infinity(center, a, z_offset, num_points, yaw):
        waypoints = []
        Rz = np.array([[math.cos(-yaw), -math.sin(-yaw)],
                       [math.sin(-yaw),  math.cos(-yaw)]])
        for i in range(num_points):
            t = 2 * math.pi * (i / num_points)
            denom = math.sin(t)**2 + 1
            x_local = (a * math.sqrt(2) * math.cos(t)) / denom
            y_local = (a * math.sqrt(2) * math.cos(t) * math.sin(t)) / denom
            xy_rot = Rz @ np.array([x_local, y_local])
            x, y = center[0] + xy_rot[0], center[1] + xy_rot[1]
            z = center[2]
            waypoints.append([x, y, z])

        min_idx = min(range(len(waypoints)),
                      key=lambda i: np.linalg.norm(np.array(waypoints[i]) - center))
        ordered = waypoints[min_idx:] + waypoints[:min_idx]
        ordered.append(ordered[0])
        return ordered

    path = generate_infinity(center, a, z_offset, num_points, total_yaw)
    print(f"Generated {len(path)} waypoints with rotation {math.degrees(delta_yaw):.2f}°")

    print("Drawing infinity...")
    for loop in range(loops):
        print(f"Loop {loop + 1}/{loops}")
        for wp in path:
            pose = rtde_r.getActualTCPPose()
            pose[:3] = wp
            rtde_c.servoL(pose, speed, 0.3, dt, 0.125, 300)
            time.sleep(dt)

    for _ in range(extra_points):
        pose = rtde_r.getActualTCPPose()
        pose[:3] = center
        time.sleep(dt)

    rtde_c.servoStop()
    time.sleep(0.1)
    print("Final micro-correction to exact center...")
    pose = rtde_r.getActualTCPPose()
    pose[:3] = center
    final_pose = rtde_r.getActualTCPPose()
    print("Final pose:", np.round(final_pose, 5))
    time.sleep(0.5)
    print("Infinity drawing completed.")

# -------------------corner pattern--------------------------------

def draw_corner_pattern(rtde_c, rtde_r, center, speed=0.05, dt=0.02):
    
    print("\nStarting corner pattern...")

    # Current pose (starting point)
    start_pose = rtde_r.getActualTCPPose()
    x0, y0, z0 = start_pose[:3]

    # Define waypoints (in meters)
    p1 = [x0 - 0.010, y0,       z0]   # 50 mm forward in X
    p2 = [x0 - 0.010, y0 - 0.010, z0] # 50 mm right in Y
    # p3 = [x0,         y0 + 0.050, z0] # back to X start
    # p4 = [x0,         y0,       z0]   # close rectangle (optional)

    waypoints = [p1, p2]
    print(f"Generated 4-corner path from ({x0:.3f},{y0:.3f}) with 50mm offsets.")

    # Draw the path
    for i, wp in enumerate(waypoints):
        pose = rtde_r.getActualTCPPose()
        pose[:3] = wp
        print(f"→ Moving to corner {i+1}: {np.round(wp, 4)}")
        rtde_c.moveL(pose, speed, speed)
        time.sleep(dt)

    # Return to pre-down position (lift back up)
    # print("Returning to pre-down pose...")
    # rtde_c.moveL(pre_down_pose, 0.02, 0.02)
    # print("Returned to pre-down position.")

    print("Corner pattern completed.\n")


# ---------------- Milo pose capture ----------------
def get_one_milo_pose(bs_frame, pose_handle, target_samples=500):
    # samples_p, samples_q = []

    samples_p = []
    samples_q = []

    def cb(data):
        p = np.array([data.position.x, data.position.y, data.position.z], dtype=float)
        q = np.array([data.orientation.w, data.orientation.x, data.orientation.y, data.orientation.z], dtype=float)
        samples_p.append(p)
        samples_q.append(q)

    out = milo.outputs.add_event_callback(cb)
    out.subscribe_to_pose(pose_handle, bs_frame)

    print(f"Collecting {target_samples} Milo samples...")
    while len(samples_p) < target_samples:
        pass

    valid_p = samples_p[10:]
    valid_q = samples_q[10:]
    mean_p = np.mean(valid_p, axis=0)
    mean_q = np.mean(valid_q, axis=0)
    mean_q /= np.linalg.norm(mean_q)
    print(f"[MILO AVG] Collected {len(samples_p)} samples (skipped 10).")
    return True, mean_p, mean_q

# ---------------- MAIN LOOP ----------------
def main():
    if len(sys.argv) < 3:
        print(f"Usage: {sys.argv[0]} milo_user milo_pass [base_url]")
        sys.exit(1)
    user, pw = sys.argv[1], sys.argv[2]
    url = sys.argv[3] if len(sys.argv) >= 4 else BASE_STATION_URL

    home_rad = [math.radians(d) for d in HOME_JOINTS_DEG]
    print("Connecting to Milo base station...")
    milo.set_min_log_level(milo.LogLevel.Warning)
    bs_frame = milo.frames.get_root_frame()
    milo.base_stations.add(url, user, pw, bs_frame)

    # Rigid-body points
    pt1 = milo.points.add(0xE4670A21)
    pt2 = milo.points.add(0x785E8304)
    pt3 = milo.points.add(0xADEC3365)
    pt4 = milo.points.add(0x834F498D)
    model = [
        (pt1, (-0.002036, -0.206539, -0.345232)),
        (pt2, (-0.003664,  0.213372, -0.314997)),
        (pt3, ( 0.001953,  0.187102,  0.317025)),
        (pt4, ( 0.003748, -0.193935,  0.343204)),
    ] #Add your model here



    pose_handle = milo.poses.add(model, bs_frame)

    prev_p_milo = prev_R_milo = prev_target_robot = None
    yaw_ref = None     # absolute reference yaw
    delta_yaw = 0.0


    while not stop_requested:
        print(f"\n→ Moving to home joints (deg): {HOME_JOINTS_DEG}")
        # rtde_c.moveJ(home_rad, 1.0, 1.0)
        print("Reached home.")

        print("Acquiring current Milo pose...")
        ok, p_milo, q_milo = get_one_milo_pose(bs_frame, pose_handle, target_samples=SAMPLES)
        if not ok:
            print("Milo pose failed, retrying...")
            time.sleep(1.0)
            continue

        R_milo = quat_to_R_from_wxyz(np.array([q_milo[3], q_milo[0], q_milo[1], q_milo[2]]))
        yaw_milo = yaw_from_R(R_milo)
        print(f"[MILO] p={np.round(p_milo, 4)}, yaw={math.degrees(yaw_milo):.2f}°")

        target_robot = milo_to_robot_H2(p_milo)
        print(f"[TARGET] Robot frame target: {np.round(target_robot, 4)}")

        if yaw_ref is None:
            # First iteration → set the reference orientation
            yaw_ref = yaw_milo
            print(f"[INIT] Reference yaw set to {math.degrees(yaw_ref):.2f}°")
            delta_yaw = 0.0
        else:
            dist_milo = np.linalg.norm(p_milo - prev_p_milo) if prev_p_milo is not None else 0.0
            dist_robot = np.linalg.norm(target_robot - prev_target_robot) if prev_target_robot is not None else 0.0
            delta_yaw = angle_diff(yaw_milo, yaw_ref)
            print(f"[ΔCHECK] |Δp| Milo={dist_milo:.4f} m |Δp| Robot={dist_robot:.4f} m |Δyaw(abs)|={math.degrees(delta_yaw):.2f}° (relative to first)")


        print("Moving robot to target position...")
        cur_pose = rtde_r.getActualTCPPose()
        tgt_pose = cur_pose[:]
        tgt_pose[0:3] = target_robot
        rtde_c.moveL(tgt_pose, SPEED, ACCEL)
        print("Reached target.\n")

        down_pose = rtde_r.getActualTCPPose()
        down_target = down_pose[:]
        down_target[2] -= DELTA #adjust the height for the pen to go down here
        print(f"Moving down: Z={down_pose[2]:.4f} → {down_target[2]:.4f}")
        rtde_c.moveL(down_target, 0.02, 0.02)
        # print("Reached 10 mm down position.")

        # draw_infinity(rtde_c, rtde_r, down_target[:3], z_offset=0.0, delta_yaw=delta_yaw)
        # draw_corner_pattern(rtde_c, rtde_r, down_pose[:3])
        draw_plus_pattern(rtde_c, rtde_r, down_target[:3])


        rtde_c.moveL(tgt_pose, 0.02, 0.02)

        prev_p_milo = p_milo.copy()
        prev_R_milo = R_milo.copy()
        prev_target_robot = target_robot.copy()

        print("Returning to home...")
        rtde_c.moveJ(home_rad, 1.0, 1.0)
        print(f"Home reached. Waiting {SLEEP_BETWEEN_RUNS:.0f}s before next cycle...")
        for _ in range(int(SLEEP_BETWEEN_RUNS * 10)):
            if stop_requested:
                break
            time.sleep(0.1)

    signal.signal(signal.SIGINT, signal_handler)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nCtrl+C — stopping robot safely...")