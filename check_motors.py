"""Quick manual probe for the Poppy REST motor list endpoint.

Use this when debugging a specific robot/IP outside the full Iris app. Update
``base_url`` before running; the script performs no movement.
"""

import urllib.request
import json

base_url = 'http://192.168.0.182:8080'

def get_val(path):
    try:
        with urllib.request.urlopen(f"{base_url}{path}") as r:
            code = r.getcode()
            body = r.read().decode()
            return code, body
    except Exception as e:
        return 500, str(e)

print("Motors list:")
print(get_val("/motors.json"))
