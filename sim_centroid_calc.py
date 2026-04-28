import numpy as np
import urllib.request
import json

SIM_URL = "http://localhost:8080"

XPIDS = [
    "0xe4670a21",
    "0x785e8304",
    "0xadec3365",
    "0x834f498d",
]

# From doodlebot.py
T_vec = np.array([2.265428, -0.763313, -0.077995])
q_wxyz = np.array([0.001597, -0.701718, 0.012240, 0.712347])

# Model offsets (from doodlebot.py)
OFFSETS = np.array([
    [-0.003079, -0.200965, -0.361520],
    [-0.004423,  0.217565, -0.326064],
    [ 0.005202,  0.184853,  0.335821],
    [ 0.002301, -0.201453,  0.351764],
])


def quat_to_R(q):
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2*(y*y + z*z),   2*(x*y - z*w),   2*(x*z + y*w)],
        [  2*(x*y + z*w), 1 - 2*(x*x + z*z),   2*(y*z - x*w)],
        [  2*(x*z - y*w),   2*(y*z + x*w), 1 - 2*(x*x + y*y)],
    ])


R = quat_to_R(q_wxyz)


def http(method, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(
        SIM_URL + path,
        data=data,
        method=method,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read())


def register_transponders():
    http("PUT", "/api/v1/transponder/participation/persistlist", {"transponders": XPIDS})
    print(f"Registered transponders: {XPIDS}")


def set_transponder_positions(target_robot: np.ndarray):
    centroid_milo = R @ target_robot + T_vec
    print(f"Robot target : {np.round(target_robot, 4)}")
    print(f"Milo centroid: {np.round(centroid_milo, 4)}")
    for xpid, offset in zip(XPIDS, OFFSETS):
        pos = (centroid_milo + offset).tolist()
        http("POST", f"/api/v1/transponder/participation/persistlist/{xpid}", pos)
        print(f"  {xpid}: {[round(v, 4) for v in pos]}")


def set_state(state: str):
    http("PUT", "/api/v1/base/state", {"state": state})
    print(f"State -> {state}")


if __name__ == "__main__":
    # Pick a reachable robot target (meters) and send to sim
    target_robot = np.array([0.0, -0.5, 0.3])

    register_transponders()
    set_transponder_positions(target_robot)
    set_state("RUN")
