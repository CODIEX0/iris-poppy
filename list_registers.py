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

for m in motors:
    print(f"Motor: {m}")
    res_code, res_body = get_val(f"/motors/{m}/registers.json")
    print(f"  Registers ({res_code}): {res_body}")
