"""Check the Poppy/pypot REST endpoints Iris needs for body control."""

from __future__ import annotations

import argparse
import ipaddress
import json
import os
import re
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any


DEFAULT_URL = os.getenv("POPPY_REST_URL", os.getenv("IRIS_POPPY_REST_URL", "http://poppy.local:8080"))
DISCOVERY_HOSTS = ("poppy.local", "poppy.localdomain", "poppy", "raspberrypi.local")


@dataclass
class CheckResult:
    name: str
    ok: bool
    detail: str


def main() -> int:
    parser = argparse.ArgumentParser(description="Check the Poppy/pypot REST API endpoints Iris uses.")
    parser.add_argument("--url", default=DEFAULT_URL, help="Poppy REST base URL, for example http://poppy.local:8080")
    parser.add_argument("--timeout", type=float, default=float(os.getenv("IRIS_POPPY_REST_CHECK_TIMEOUT", "3.0")))
    parser.add_argument("--discover", action="store_true", help="Also try Poppy hostnames and IPs from the local ARP table.")
    parser.add_argument("--discovery-timeout", type=float, default=float(os.getenv("IRIS_POPPY_DISCOVERY_TIMEOUT", "0.75")))
    parser.add_argument("--max-candidates", type=int, default=int(os.getenv("IRIS_POPPY_DISCOVERY_MAX_CANDIDATES", "32")))
    args = parser.parse_args()

    base_url, connect_result = resolve_base_url(
        args.url,
        args.timeout,
        discover=args.discover,
        discovery_timeout=args.discovery_timeout,
        max_candidates=args.max_candidates,
    )
    results = [connect_result]
    if connect_result.ok:
        results.extend(run_checks(base_url, args.timeout))

    print(f"Poppy REST check: {base_url}")
    for result in results:
        prefix = "OK" if result.ok else "FAIL"
        print(f"[{prefix}] {result.name}: {result.detail}")
    if all(result.ok for result in results):
        print("Iris can reach the Poppy REST motor API.")
        return 0
    print("Iris cannot fully reach the Poppy REST API yet. Check robot power, Wi-Fi, hostname/IP, and port 8080.")
    if not args.discover:
        print("Tip: add --discover if the robot IP changed and this PC has seen it on the local network.")
    return 1


def run_checks(base_url: str, timeout: float) -> list[CheckResult]:
    results: list[CheckResult] = []
    motors_payload = get_json(base_url, "/motors/list.json", timeout)
    motors = motors_payload.get("motors", []) if isinstance(motors_payload, dict) else []
    if isinstance(motors, list) and motors:
        results.append(CheckResult("motors list", True, f"{len(motors)} motors: {', '.join(str(motor) for motor in motors[:6])}"))
    else:
        results.append(CheckResult("motors list", False, "no motors returned"))

    positions_payload = get_json(base_url, "/motors/registers/present_position/list.json", timeout, quiet=True)
    positions = positions_payload.get("present_position", {}) if isinstance(positions_payload, dict) else {}
    results.append(CheckResult("present positions", isinstance(positions, dict) and bool(positions), f"{len(positions) if isinstance(positions, dict) else 0} readable positions"))

    records_payload = get_json(base_url, "/records/list.json", timeout, quiet=True)
    records = records_payload.get("moves", records_payload.get("records", [])) if isinstance(records_payload, dict) else []
    records_ok = isinstance(records, list)
    results.append(CheckResult("recorded moves", records_ok, f"{len(records) if records_ok else 0} REST records available"))

    sensors_payload = get_json(base_url, "/sensors/list.json", timeout, quiet=True)
    sensors = sensors_payload.get("sensors", []) if isinstance(sensors_payload, dict) else []
    camera_ok = isinstance(sensors, list) and "camera" in {str(sensor) for sensor in sensors}
    if camera_ok:
        camera_result = check_binary(base_url, "/sensors/camera/frame.png", timeout)
        results.append(CheckResult("camera frame", camera_result.ok, camera_result.detail))
    else:
        results.append(CheckResult("camera frame", True, "camera sensor not reported by REST API; local webcam can still be used"))
    return results


def resolve_base_url(
    value: str,
    timeout: float,
    discover: bool = False,
    discovery_timeout: float = 0.75,
    max_candidates: int = 32,
) -> tuple[str, CheckResult]:
    errors: list[str] = []
    primary_candidates = candidate_base_urls(value)
    for candidate in primary_candidates:
        candidate, motors, error = probe_base_url(candidate, timeout)
        if motors:
            return candidate, CheckResult("connect", True, f"connected with {len(motors)} motors")
        errors.append(error)
    if discover:
        discovery_candidates = [candidate for candidate in discovery_base_urls(value, max_candidates) if candidate not in primary_candidates]
        discovered = probe_base_urls(discovery_candidates, max(0.2, float(discovery_timeout)))
        for candidate in discovery_candidates:
            motors, error = discovered.get(candidate, (None, f"{candidate}: not checked"))
            if motors:
                return candidate, CheckResult("connect", True, f"discovered with {len(motors)} motors")
            errors.append(error)
    fallback = primary_candidates[-1]
    return fallback, CheckResult("connect", False, format_errors(errors) or "REST API unavailable")


def probe_base_url(base_url: str, timeout: float) -> tuple[str, list[Any] | None, str]:
    try:
        payload = get_json(base_url, "/motors/list.json", timeout)
    except Exception as exc:
        return base_url, None, f"{base_url}: {exc.__class__.__name__}: {exc}"
    motors = payload.get("motors", []) if isinstance(payload, dict) else []
    if isinstance(motors, list) and motors:
        return base_url, motors, ""
    return base_url, None, f"{base_url}: no motors returned"


def probe_base_urls(candidates: list[str], timeout: float) -> dict[str, tuple[list[Any] | None, str]]:
    if not candidates:
        return {}
    results: dict[str, tuple[list[Any] | None, str]] = {}
    workers = max(1, min(12, len(candidates)))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(probe_base_url, candidate, timeout): candidate for candidate in candidates}
        for future in as_completed(futures):
            candidate = futures[future]
            try:
                _, motors, error = future.result()
            except Exception as exc:
                motors = None
                error = f"{candidate}: {exc.__class__.__name__}: {exc}"
            results[candidate] = (motors, error)
    return results


def get_json(base_url: str, path: str, timeout: float, quiet: bool = False) -> dict[str, Any]:
    request = urllib.request.Request(join_url(base_url, path), headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except Exception:
        if quiet:
            return {}
        raise


def check_binary(base_url: str, path: str, timeout: float) -> CheckResult:
    request = urllib.request.Request(join_url(base_url, path), headers={"Accept": "image/png,*/*"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            content_type = response.headers.get("Content-Type", "unknown")
            first_bytes = response.read(16)
        return CheckResult("camera frame", bool(first_bytes), f"{content_type}, {len(first_bytes)} byte header")
    except Exception as exc:
        return CheckResult("camera frame", False, f"{exc.__class__.__name__}: {exc}")


def candidate_base_urls(value: str) -> list[str]:
    base_url = normalize_base_url(value)
    candidates = [base_url]
    parsed = urllib.parse.urlsplit(base_url)
    if parsed.hostname and parsed.port is None:
        netloc = parsed.hostname
        if parsed.username:
            userinfo = parsed.username
            if parsed.password:
                userinfo = f"{userinfo}:{parsed.password}"
            netloc = f"{userinfo}@{netloc}"
        candidates.append(urllib.parse.urlunsplit((parsed.scheme, f"{netloc}:8080", parsed.path, parsed.query, parsed.fragment)).rstrip("/"))
    return list(dict.fromkeys(candidates))


def discovery_base_urls(value: str, max_candidates: int = 32) -> list[str]:
    seeds = [value, DEFAULT_URL]
    for env_name in ("POPPY_REST_URL", "IRIS_POPPY_REST_URL"):
        env_value = os.getenv(env_name)
        if env_value:
            seeds.append(env_value)
    for host in DISCOVERY_HOSTS:
        seeds.append(f"http://{host}:8080")
        seeds.append(f"http://{host}")
    for address in arp_ipv4_addresses():
        seeds.append(f"http://{address}:8080")

    candidates: list[str] = []
    for seed in seeds:
        candidates.extend(candidate_base_urls(seed))
    return list(dict.fromkeys(candidates))[: max(1, int(max_candidates))]


def arp_ipv4_addresses() -> list[str]:
    try:
        completed = subprocess.run(["arp", "-a"], capture_output=True, text=True, timeout=2.0, check=False)
    except Exception:
        return []
    addresses: list[str] = []
    for match in re.findall(r"\b(?:\d{1,3}\.){3}\d{1,3}\b", completed.stdout):
        if is_usable_ipv4(match):
            addresses.append(match)
    return list(dict.fromkeys(addresses))


def is_usable_ipv4(value: str) -> bool:
    try:
        address = ipaddress.ip_address(value)
    except ValueError:
        return False
    if address.version != 4:
        return False
    if address.is_loopback or address.is_multicast or address.is_unspecified or address.is_link_local:
        return False
    return not str(address).endswith(".255")


def format_errors(errors: list[str], limit: int = 8) -> str:
    if len(errors) <= limit:
        return "; ".join(errors)
    shown = errors[:limit]
    shown.append(f"... {len(errors) - limit} more candidates failed")
    return "; ".join(shown)


def normalize_base_url(value: str) -> str:
    value = (value or DEFAULT_URL).strip().rstrip("/")
    if not urllib.parse.urlsplit(value).scheme:
        value = f"http://{value}"
    return value


def join_url(base_url: str, path: str) -> str:
    return f"{base_url.rstrip('/')}/{path.lstrip('/')}"


if __name__ == "__main__":
    raise SystemExit(main())