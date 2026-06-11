"""Quick manual probe for the Poppy REST motor list endpoint.

Use this when debugging a specific robot/IP outside the full Iris app. Pass the
robot URL as the first argument (or set IRIS_POPPY_REST_URL); the script
performs no movement.

    python check_motors.py http://192.168.0.182:8080
"""

import os
import sys
import urllib.request

base_url = (sys.argv[1] if len(sys.argv) > 1 else os.getenv("IRIS_POPPY_REST_URL", "http://poppy.local:8080")).rstrip("/")

def get_val(path):
    try:
        with urllib.request.urlopen(f"{base_url}{path}") as r:
            code = r.getcode()
            body = r.read().decode()
            return code, body
    except Exception as e:
        return 500, str(e)

print(f"Base URL: {base_url}")
print("Motors list:")
print(get_val("/motors.json"))
