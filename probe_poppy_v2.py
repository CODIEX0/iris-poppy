"""Inspect and optionally clear safe-compliance on selected Poppy motors.

This helper is for manual bring-up/debugging of the Poppy REST API. It touches
only the motors listed in ``motors`` and should be used carefully while the robot
is supported.
"""

import urllib.request
import json

base_url = 'http://192.168.0.182:8080'
motors = ['r_shoulder_y', 'head_y', 'l_shoulder_y']

def get_val(path):
    try:
        with urllib.request.urlopen(f"{base_url}{path}") as r:
            code = r.getcode()
            body = r.read().decode()
            return code, body
    except Exception as e:
        return 500, str(e)

def post_val(path, val):
    try:
        data = json.dumps(val).encode()
        req = urllib.request.Request(f"{base_url}{path}", data=data, method='POST', headers={'Content-Type': 'application/json'})
        with urllib.request.urlopen(req) as r:
            return r.getcode(), r.read().decode()
    except Exception as e:
        return 500, str(e)

for m in motors:
    print(f"Motor: {m}")
    # Using the corrected path from the root description: /motors/<motor_name>/registers/<register_name>/value.json
    sc_path = f"/motors/{m}/registers/safe_compliant/value.json"
    c_path = f"/motors/{m}/registers/compliant/value.json"
    
    sc_code, sc_val_raw = get_val(sc_path)
    c_code, c_val_raw = get_val(c_path)
    
    print(f"  safe_compliant: {sc_code} -> {sc_val_raw}")
    print(f"  compliant: {c_code} -> {c_val_raw}")
    
    if sc_code == 200:
        try:
            sc_val = json.loads(sc_val_raw)["safe_compliant"]
            if sc_val is True:
                print(f"  Setting safe_compliant to false...")
                # Note: The server might expect a dict or a raw value. 
                # According to the GET response format {"compliant": false}, 
                # we should try POSTing the same structure.
                p_code, p_res = post_val(sc_path, {"safe_compliant": False})
                print(f"  POST Response: {p_code} {p_res}")
                sc_code2, sc_val2_raw = get_val(sc_path)
                print(f"  Re-read safe_compliant: {sc_code2} -> {sc_val2_raw}")
        except:
             pass
