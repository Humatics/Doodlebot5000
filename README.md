## DoodleBot – Milo + UR Tool-Frame Drawing

This project turns a UR robot into a **DoodleBot** that draws shapes (∞ or +) on a page using pose data from a **Humatics Milo** base station.

The script:

- Tracks a rigid-body of 4 Milo transponders on the robot tool.
- Uses a pre-calibrated **Milo → UR transform**.
- Moves the robot TCP above the tracked point.
- Offsets down to the page.
- Draws a shape in the **tool frame** using `poseTrans`.

---

### 1. Files

- `doodlebot.py` – main script (tool-frame only: infinity or plus pattern)

---

### 2. Requirements

- UR robot (e.g., UR5e/UR10e) with:
  - Network access from your PC
  - RTDE enabled
  - Custom TCP configured at the **pen tip**
- Humatics Milo base station, calibrated and reachable from your PC
- Python 3
- Python packages:
  - `humatics_milo`
  - `rtde_control`
  - `rtde_receive`
  - `numpy`

---

### 3. One-time configuration

Open `doodlebot.py` and edit **only the config section at the top**.


#### 3.1 Robot & Milo connection

```python
ROBOT_IP = "192.168.1.199"          # Your UR robot IP
BASE_STATION_URL = "http://localhost:8080"  # Milo base URL
HOME_JOINTS_DEG = [91.68, -128.36, 131.28, 0.0, 90.00, 0.0]
