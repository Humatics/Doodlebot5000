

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

PEN_DOWN_DELTA = 0.021
LIFT_HEIGHT = 0.010
A = 0.16
DT = 0.02

print("Connecting to UR robot...")
rtde_c = RTDEControlInterface(ROBOT_IP)
rtde_r = RTDEReceiveInterface(ROBOT_IP)
print("UR connected.")

# ---- H2 Transform (Milo → Robot) ----
T_vec = np.array([2.265428180262436, -0.763313702185384, -0.077995130500771])
q_wxyz = np.array([0.001597193457769, -0.701718285972871, 0.012240891684635, 0.712347567325894])

def quat_to_R_from_wxyz(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2*(y*y + z*z),   2*(x*y - z*w),       2*(x*z + y*w)],
        [2*(x*y + z*w),       1 - 2*(x*x + z*z),   2*(y*z - x*w)],
        [2*(x*z - y*w),       2*(y*z + x*w),       1 - 2*(x*x + y*y)]
    ])

R_H2 = quat_to_R_from_wxyz(q_wxyz)
def milo_to_robot_H2(p):
    return R_H2.T @ (p - T_vec)

# ---------------- INTERRUPT HANDLER ----------------
stop_requested = False
def signal_handler(sig, frame):
    global stop_requested
    stop_requested = True
    rtde_c.stopScript()
    print("\nCtrl+C pressed — stopping robot safely...")

# ---------------- Helper Math ----------------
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

# -----------------------------------------------------------
# TOOL-FRAME INFINITY  (X–Z PLANE using poseTrans)
# -----------------------------------------------------------
def draw_infinity(rtde_c, rtde_r, center, z_offset, a=0.05, speed=0.05,
                  dt=0.02, num_points=400, loops=1, extra_points=100,
                  delta_yaw=0.0):

    print("\n--- Drawing infinity (TOOL FRAME X–Z) ---")

    center_pose = rtde_r.getActualTCPPose()
    center_pose[2] += z_offset
    rtde_c.moveL(center_pose, speed, 0.3)
    time.sleep(0.1)

    waypoints_local = []
    for i in range(num_points):
        t = 2 * math.pi * (i / num_points)
        denom = math.sin(t)**2 + 1

        x_local = (a * math.sqrt(2) * math.cos(t)) / denom
        z_local = (a * math.sqrt(2) * math.cos(t) * math.sin(t)) / denom
        waypoints_local.append([x_local, 0.0, z_local, 0, 0, 0])

    distances = [math.sqrt(wp[0]**2 + wp[2]**2) for wp in waypoints_local]
    min_idx = int(np.argmin(distances))

    ordered = waypoints_local[min_idx:] + waypoints_local[:min_idx]
    for i in range(4):
        ordered.append(ordered[i])

    print(f"Start index = {min_idx}  |  Total waypoints = {len(ordered)}")

    for loop in range(loops):
        print(f"Loop {loop+1}/{loops}")
        for local_wp in ordered:
            target = rtde_c.poseTrans(center_pose, local_wp)
            rtde_c.servoL(target, speed, 0.3, dt, 0.125, 300)
            time.sleep(dt)

    rtde_c.servoStop()
    print("Infinity completed.\n")

def draw_plus_pattern(rtde_c, rtde_r, center,
                      up_len=0.05, down_len=0.05, right_len=0.05, left_len=0.05,
                      lift=0.010,      # 10 mm lift
                      speed=0.05, dt=0.02):

    print("\n--- PLUS in tool frame (X–Z plane, with lift and return) ---")

    # Center pose in BASE frame
    center_pose = rtde_r.getActualTCPPose()

    # TOOL-frame offsets
    arms = {
        "up":    [0, 0,  up_len, 0, 0, 0],
        "down":  [0, 0, -down_len, 0, 0, 0],
        "right": [ right_len, 0, 0, 0, 0, 0],
        "left":  [-left_len, 0, 0, 0, 0, 0]
    }

    def draw_arm(name, local):
        print(f"\n→ Drawing {name.upper()} arm")

        # Compute arm-end in BASE frame using poseTrans
        arm_end = rtde_c.poseTrans(center_pose, local)

        # --- 1) Move to arm end ---
        rtde_c.moveL(arm_end, speed, speed)
        time.sleep(dt)

        # --- 2) Lift 10 mm UP ---
        lifted = arm_end.copy()
        lifted[2] += lift
        rtde_c.moveL(lifted, speed, speed)
        time.sleep(dt)

        # --- 3) Return to center (while lifted) ---
        lifted_center = center_pose.copy()
        lifted_center[2] += lift
        rtde_c.moveL(lifted_center, speed, speed)
        time.sleep(dt)

        # --- 4) Lower back down to center drawing plane ---
        rtde_c.moveL(center_pose, speed, speed)
        time.sleep(dt)

    # ---- draw all 4 arms ----
    for name, offset in arms.items():
        draw_arm(name, offset)

    print("\nPlus completed.\n")

# -----------------------------------------------------------
# ROTATE TCP WITHOUT poseTrans  (about TCP's own axes)
# -----------------------------------------------------------
def rotate_tcp_no_pose_trans(x_deg=0, y_deg=0, z_deg=0, speed=0.05, accel=0.2):
    pose_cur = rtde_r.getActualTCPPose()
    x,y,z, rx,ry,rz = pose_cur

    print(f"\n[ROT] Current pose xyz = {np.round([x,y,z],4)}, rotvec = {np.round([rx,ry,rz],4)}")

    theta = math.sqrt(rx*rx + ry*ry + rz*rz)
    if theta < 1e-6:
        R = np.eye(3)
    else:
        kx,ky,kz = rx/theta, ry/theta, rz/theta
        c,s,v = math.cos(theta), math.sin(theta), 1-math.cos(theta)
        R = np.array([
            [kx*kx*v+c,     kx*ky*v-kz*s, kx*kz*v+ky*s ],
            [ky*kx*v+kz*s,  ky*ky*v+c,    ky*kz*v-kx*s ],
            [kz*kx*v-ky*s,  kz*ky*v+kx*s, kz*kz*v+c    ]
        ])

    dx,dy,dz = map(math.radians,[x_deg,y_deg,z_deg])
    Rx = np.array([[1,0,0],[0,math.cos(dx),-math.sin(dx)],[0,math.sin(dx),math.cos(dx)]])
    Ry = np.array([[math.cos(dy),0,math.sin(dy)],[0,1,0],[-math.sin(dy),0,math.cos(dy)]])
    Rz = np.array([[math.cos(dz),-math.sin(dz),0],[math.sin(dz),math.cos(dz),0],[0,0,1]])

    Rdelta = Rz @ (Ry @ Rx)
    Rnew = Rdelta @ R

    tr = np.trace(Rnew)
    tr = max(min(tr,3),-1)
    theta_new = math.acos((tr-1)/2)
    if abs(theta_new) < 1e-6:
        rxn,ryn,rzn = 0,0,0
    else:
        denom = 2*math.sin(theta_new)
        rxn = (Rnew[2,1]-Rnew[1,2]) / denom * theta_new
        ryn = (Rnew[0,2]-Rnew[2,0]) / denom * theta_new
        rzn = (Rnew[1,0]-Rnew[0,1]) / denom * theta_new

    target = [x,y,z, rxn,ryn,rzn]
    print(f"[ROT] Commanding Δ({x_deg},{y_deg},{z_deg})° → new rotvec = {np.round([rxn,ryn,rzn],4)}")
    rtde_c.moveL(target, speed, accel, True)
    time.sleep(0.3)

    pose_new = rtde_r.getActualTCPPose()
    xyz_diff = np.array(pose_new[:3]) - np.array(pose_cur[:3])
    print(f"[ROT] Rotation complete. ΔXYZ = {np.round(xyz_diff*1000,3)} mm")
    return target

# ---------------- Milo pose capture ----------------
def get_one_milo_pose(bs_frame, pose_handle, target_samples=500):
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
    print(f"[MILO AVG] mean_p = {mean_p}, mean_q = {mean_q}")
    return True, mean_p, mean_q


# ---------------- MAIN LOOP ----------------
def main():
    if len(sys.argv) < 3:
        print(f"Usage: {sys.argv[0]} user pass [base_url]")
        sys.exit(1)

    user, pw = sys.argv[1], sys.argv[2]
    url = sys.argv[3] if len(sys.argv) >= 4 else BASE_STATION_URL

    home_rad = [math.radians(d) for d in HOME_JOINTS_DEG]

    print("Connecting to Milo base station...")
    milo.set_min_log_level(milo.LogLevel.Warning)
    bs_frame = milo.frames.get_root_frame()
    milo.base_stations.add(url, user, pw, bs_frame)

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
# e4670a21:  [-0.003079, -0.200965, -0.361520]
# 785e8304:  [-0.004423, 0.217565, -0.326064]
# adec3365:  [0.005202, 0.184853, 0.335821]
# 834f498d:  [0.002301, -0.201453, 0.351764]

    pose_handle = milo.poses.add(model, bs_frame)

    prev_p_milo = None
    prev_target_robot = None
    yaw_ref = None

    while not stop_requested:

        # -------- 1) Go HOME --------
        print(f"\n→ Moving to HOME joints {HOME_JOINTS_DEG}")
        rtde_c.moveJ(home_rad, 1.0, 1.0)
        print("Reached HOME.")

        # -------- 2) Get Milo pose --------
        print("Acquiring current Milo pose...")
        ok, p_milo, q_milo = get_one_milo_pose(bs_frame, pose_handle, target_samples=SAMPLES)
        if not ok:
            print("[ERROR] Milo pose failed, retrying...")
            time.sleep(1.0)
            continue

        R_milo = quat_to_R_from_wxyz(np.array([q_milo[3], q_milo[0], q_milo[1], q_milo[2]]))
        yaw_milo = yaw_from_R(R_milo)
        print(f"[MILO] p={np.round(p_milo, 6)}, yaw={math.degrees(yaw_milo):.3f}°")

        target_robot = milo_to_robot_H2(p_milo)
        print(f"[TARGET] Robot frame target XYZ = {np.round(target_robot, 6)}")

        # -------- 3) Reference + deltas --------
        if yaw_ref is None:
            yaw_ref = yaw_milo
            print(f"[INIT] Reference yaw set to {math.degrees(yaw_ref):.3f}°")
            delta_yaw = 0.0
        else:
            delta_yaw = angle_diff(yaw_milo, yaw_ref)

        if prev_p_milo is not None and prev_target_robot is not None:
            dist_milo = np.linalg.norm(p_milo - prev_p_milo)
            dist_robot = np.linalg.norm(target_robot - prev_target_robot)
            print(f"[ΔCHECK] |Δp| Milo={dist_milo:.6f} m |Δp| Robot={dist_robot:.6f} m "
                  f"|Δyaw (ref)|={math.degrees(delta_yaw):.3f}°")
        else:
            print("[INIT] First run — no previous pose to diff against.")

        # -------- 4) Go to robot target --------
        print("Moving robot to target position...")
        cur_pose = rtde_r.getActualTCPPose()
        tgt_pose = cur_pose[:]
        tgt_pose[0:3] = target_robot
        rtde_c.moveL(tgt_pose, SPEED, ACCEL)
        print("Reached target pose.")

        # -------- 5) Apply rotation (from ref yaw) BEFORE pen down --------
        delta_yaw_deg = math.degrees(delta_yaw)
        print(f"[ROT] Applying delta yaw (about TCP Z) = {delta_yaw_deg:.3f}°")
        # rotate_tcp_no_pose_trans(z_deg=-delta_yaw_deg, speed=SPEED, accel=0.2)
        time.sleep(3.0)
        # -------- 6) Go down to paper --------
        down_pose = rtde_r.getActualTCPPose()
        down_target = down_pose[:]
        down_target[2] -= PEN_DOWN_DELTA   # your 21 mm paper offset
        print(f"[DOWN] Z: {down_pose[2]:.6f} → {down_target[2]:.6f}")
        rtde_c.moveL(down_target, 0.02, 0.02)
        print("[DOWN] Reached drawing height.")

        # -------- 7) Draw in TOOL FRAME --------
        # draw_infinity(rtde_c, rtde_r, down_target[:3], z_offset=0.0,
                    #   a=A, speed=SPEED, dt=DT)
        draw_plus_pattern(rtde_c, rtde_r, down_target[:3], up_len=0.1, down_len=0.1, right_len=0.1, left_len=0.1, speed=SPEED, dt=DT)

        # -------- 8) Lift & go HOME --------
        lift_pose = rtde_r.getActualTCPPose()
        lift_pose[2] += LIFT_HEIGHT
        print(f"[LIFT] Z: {rtde_r.getActualTCPPose()[2]:.6f} → {lift_pose[2]:.6f}")
        rtde_c.moveL(lift_pose, SPEED, ACCEL)

        print("Returning to HOME...")
        rtde_c.moveJ(home_rad, 1.0, 1.0)
        print("HOME reached.")

        # -------- 9) Save state for next diff --------
        prev_p_milo = p_milo.copy()
        prev_target_robot = target_robot.copy()

        # -------- 10) Wait for you to move table --------
        print(f"\n⏳ Waiting {SLEEP_BETWEEN_RUNS:.0f}s so you can move the table...")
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
