## DoodleBot – Milo + UR Drawing

This project turns a UR robot into a **DoodleBot** that draws shapes (∞ or +) on a page using pose data from a **Humatics Milo** base station.

The script:

- Tracks a rigid-body of 4 Milo transponders on the robot tool.
- Uses a pre-calibrated **Milo → UR transform**.
- Moves the robot TCP above the tracked point.
- Offsets down to the page.
- Draws a shape in the **tool frame** using `poseTrans`.
---

### 1. Requirements

- UR robot with:
  - Network access from your PC
  - RTDE enabled
  - Custom TCP configured at the **pen tip**
- Humatics Milo base station, calibrated and reachable from your PC
- Python packages:
  - `humatics_milo`
  - `ur_rtde`
---

### 2. One-time configuration

Open `doodlebot.py` and edit **only the config section at the top**.

#### 2.1 Robot & Milo connection

```python
ROBOT_IP = "192.168.1.199"          # Your UR robot IP
BASE_STATION_URL = "http://localhost:8080"  # Milo base URL
HOME_JOINTS_DEG = [91.68, -128.36, 131.28, 0.0, 90.00, 0.0]
```

### 3. UR Accuracy Test

This repository also includes a standalone UR-only script for validating robot drawing accuracy without Milo.

#### Purpose

The script commands the robot to draw a configurable plus (+) pattern with precise arm lengths.
You can then measure the resulting lines on paper to check:
  - Linear accuracy
  - Axis symmetry (X vs Y)
  - Accuracy at different workspace locations
  - Rotation-based errors (0°, 45°, 90°)

This test helps verify how well the UR robot reproduces commanded distances

#### How to Use

  - Jog the robot to the center of your test area (page).
  - Read the current TCP pose from the Teach Pendant.
  - Insert it into your accuracy test script:
```
plus_center = [x, y, z, rx, ry, rz]
```

  - Adjust the desired arm lengths:
```
up_len = 0.050  # 50 mm
```

  - Tune the pen contact height:
```
Z_DOWN_OFFSET = 0.0058
```

#### Run the script:
```python
python3 ur_accuracy_test.py
```

Measure each drawn arm and compare it with the commanded values.

#### What You Can Test:

  - Different arm lengths (e.g., 50 mm, 100 mm)
  - Different offsets in workspace:
```
offset_x, offset_y
```

  - Different pattern rotations:
```
rotation_deg = 0, 45, 90
```
This provides a simple but effective accuracy characterization for your UR robot in drawing and fine-motion applications.
