"""List available Poppy REST registers for a few known motors.

This is a low-level diagnostic helper for learning what the robot controller
exposes. It only reads register metadata and does not command movement. Pass
the robot URL as the first argument (or set IRIS_POPPY_REST_URL) and motor
names as further arguments:

    python list_registers.py http://192.168.0.182:8080 head_y head_z
"""

import os
import sys
import urllib.request

base_url = (sys.argv[1] if len(sys.argv) > 1 else os.getenv("IRIS_POPPY_REST_URL", "http://poppy.local:8080")).rstrip("/")
motors = sys.argv[2:] or ['r_shoulder_y', 'head_y', 'l_shoulder_y']

def get_val(path):
    try:
        with urllib.request.urlopen(f"{base_url}{path}") as r:
            code = r.getcode()
            body = r.read().decode()
            return code, body
    except Exception as e:
        return 500, str(e)

print(f"Base URL: {base_url}")
for m in motors:
    print(f"Motor: {m}")
    res_code, res_body = get_val(f"/motors/{m}/registers.json")
    print(f"  Registers ({res_code}): {res_body}")
