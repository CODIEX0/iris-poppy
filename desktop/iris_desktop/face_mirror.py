"""Project the Iris face onto a second screen (the Poppy robot's Raspberry Pi).

Two pieces live here:

* :class:`FaceMirrorClient` runs inside the desktop app. Every time the local
  face changes it receives a small JSON snapshot and forwards the latest state
  to the robot over HTTP. Sending happens on a background thread with
  latest-wins coalescing and rate limiting so the 30 FPS desktop face never
  blocks on the network.
* :func:`run_face_mirror_server` runs on the Raspberry Pi. It opens the same
  :class:`~iris_desktop.face.FaceWindow` full-screen and applies the snapshots
  it receives, so the robot head shows exactly the same face as the desktop.

Run the Pi side with::

    python -m iris_desktop.face_mirror --serve --fullscreen
"""

from __future__ import annotations

import argparse
import json
import os
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable, Optional

DEFAULT_PORT = 8089
DEFAULT_PATH = "/face"


class FaceMirrorClient:
    """Forward face-state snapshots from the desktop to the robot Pi screen.

    The client never gives up: it keeps retrying in the background (heartbeat)
    so the robot head face appears as soon as the Pi mirror server is
    reachable, even if it starts after the desktop app. When ``url_provider``
    is given it is consulted before every send so the mirror follows the host
    the Poppy REST body actually connected to (not just the configured one).
    """

    def __init__(
        self,
        url: str = "",
        *,
        url_provider: Optional[Callable[[], str]] = None,
        min_interval: float = 0.05,
        timeout: float = 1.0,
        heartbeat: float = 2.0,
    ) -> None:
        self._configured_url = (url or "").strip()
        self._url_provider = url_provider
        self.min_interval = max(0.0, min_interval)
        self.timeout = max(0.2, timeout)
        self.heartbeat = max(0.5, heartbeat) if heartbeat > 0 else 0.0
        self.status = "face mirror: idle"
        self._latest: Optional[dict] = None
        self._last_snapshot: Optional[dict] = None
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._last_sent_at = 0.0
        self._active_url = ""
        self._reachable: Optional[bool] = None
        self._thread = threading.Thread(target=self._loop, name="face-mirror", daemon=True)
        self._thread.start()

    @property
    def url(self) -> str:
        """The endpoint currently being targeted (kept for status displays)."""
        return self._active_url or self._target_url()

    def send(self, snapshot: dict) -> None:
        with self._lock:
            self._latest = snapshot
            self._last_snapshot = snapshot
        self._wake.set()

    def close(self) -> None:
        self._stop.set()
        self._wake.set()
        self._thread.join(timeout=1.0)

    def _target_url(self) -> str:
        """Resolve where to send the face right now (provider wins)."""
        if self._url_provider is not None:
            try:
                provided = (self._url_provider() or "").strip()
            except Exception:
                provided = ""
            if provided:
                return provided
        return self._configured_url

    def _loop(self) -> None:
        while not self._stop.is_set():
            timeout = self.heartbeat if self.heartbeat > 0 else 0.5
            self._wake.wait(timeout=timeout)
            self._wake.clear()
            if self._stop.is_set():
                break
            wait = self.min_interval - (time.monotonic() - self._last_sent_at)
            if wait > 0:
                time.sleep(wait)
            url = self._target_url()
            if not url:
                self.status = "face mirror: waiting for a robot address"
                continue
            if url != self._active_url:
                # The body connected (or moved) to a different host: retarget
                # and push the current face immediately.
                self._active_url = url
                self._reachable = None
                with self._lock:
                    if self._latest is None:
                        self._latest = self._last_snapshot
            with self._lock:
                snapshot = self._latest
                self._latest = None
                # When idle (or unreachable), periodically re-send the last
                # state so a Pi screen that starts or reconnects after us
                # still syncs the face without waiting for a face change.
                if snapshot is None and self.heartbeat > 0:
                    if time.monotonic() - self._last_sent_at >= self.heartbeat:
                        snapshot = self._last_snapshot
            if snapshot is None:
                continue
            self._post(snapshot, url)

    def _post(self, snapshot: dict, url: str) -> None:
        data = json.dumps(snapshot).encode("utf-8")
        request = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout):
                pass
            self._last_sent_at = time.monotonic()
            self.status = f"face mirror: streaming to {url}"
            if self._reachable is not True:
                self._reachable = True
                print(f"Iris face mirror: robot Pi screen connected at {url}")
        except (urllib.error.URLError, OSError, ValueError) as exc:
            self._last_sent_at = time.monotonic()
            reason = exc.__class__.__name__
            self.status = f"face mirror: unreachable ({reason})"
            if self._reachable is not False:
                self._reachable = False
                print(
                    f"Iris face mirror: cannot reach {url} ({reason}). "
                    "Start it on the robot with 'iris-face-mirror --serve --fullscreen'; "
                    "I will keep retrying in the background."
                )


def mirror_url_from_base(base: str, *, port: int = DEFAULT_PORT, path: str = DEFAULT_PATH) -> str:
    """Derive a face-mirror URL from a Poppy REST base URL.

    ``http://poppy.local:8080`` -> ``http://poppy.local:8089/face``
    """
    base = (base or "").strip()
    if not base:
        return ""
    scheme = "http"
    rest = base
    if "://" in base:
        scheme, rest = base.split("://", 1)
    host = rest.split("/", 1)[0].split(":", 1)[0]
    if not host:
        return ""
    return f"{scheme}://{host}:{port}{path}"


def _apply_snapshot(face, snapshot: dict) -> None:
    from iris_desktop.types import EyeTarget

    emotion = snapshot.get("emotion")
    state = snapshot.get("state")
    viseme = snapshot.get("viseme")
    if emotion is not None:
        face.set_emotion(str(emotion))
    if state is not None:
        face.set_state(str(state))
    if viseme is not None:
        face.set_viseme(str(viseme))
    if "eye_x" in snapshot and "eye_y" in snapshot:
        try:
            face.set_eye_target(EyeTarget(float(snapshot["eye_x"]), float(snapshot["eye_y"])))
        except (TypeError, ValueError):
            pass


def _make_handler(face, path: str):
    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, *args, **kwargs):  # noqa: D401 - silence default logging
            return

        def _ok(self, body: bytes = b"ok") -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802 - http.server API
            if self.path.rstrip("/") in {"", "/health", path.rstrip("/")}:
                self._ok(b"iris-face-mirror")
            else:
                self.send_error(404)

        def do_POST(self):  # noqa: N802 - http.server API
            if self.path.rstrip("/") != path.rstrip("/"):
                self.send_error(404)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = 0
            raw = self.rfile.read(length) if length > 0 else b""
            try:
                snapshot = json.loads(raw.decode("utf-8")) if raw else {}
            except (ValueError, UnicodeDecodeError):
                self.send_error(400, "invalid json")
                return
            if isinstance(snapshot, dict):
                _apply_snapshot(face, snapshot)
            self._ok()

    return _Handler


def run_face_mirror_server(
    *,
    host: str = "0.0.0.0",
    port: int = DEFAULT_PORT,
    path: str = DEFAULT_PATH,
    width: int = 800,
    height: int = 480,
    fullscreen: bool = True,
    display: str = "",
    video_driver: str = "",
    hide_cursor: bool = True,
) -> int:
    """Render the Iris face on this machine and apply snapshots received over HTTP."""
    # Use the same face renderer as the desktop app (face v2 by default,
    # IRIS_FACE_V1=1 falls back to the classic face) so both screens match.
    if os.getenv("IRIS_FACE_V1", "").strip().lower() in {"1", "true", "yes", "on"}:
        from iris_desktop.face import FaceWindow
    else:
        from iris_desktop.face_v2 import FaceWindowV2 as FaceWindow

    face = FaceWindow(width, height, fullscreen, display, video_driver, hide_cursor)
    handler = _make_handler(face, path)
    server = ThreadingHTTPServer((host, port), handler)
    server_thread = threading.Thread(target=server.serve_forever, name="face-mirror-http", daemon=True)
    server_thread.start()
    print(f"Iris face mirror listening on http://{host}:{port}{path}")
    try:
        while True:
            if not face.step():
                break
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        face.close()
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Iris face mirror (robot Pi screen renderer).")
    parser.add_argument("--serve", action="store_true", help="Run the face renderer/HTTP server on this machine.")
    parser.add_argument("--host", default=os.getenv("IRIS_FACE_MIRROR_HOST", "0.0.0.0"))
    parser.add_argument("--port", type=int, default=int(os.getenv("IRIS_FACE_MIRROR_PORT", str(DEFAULT_PORT))))
    parser.add_argument("--path", default=os.getenv("IRIS_FACE_MIRROR_PATH", DEFAULT_PATH))
    parser.add_argument("--width", type=int, default=int(os.getenv("IRIS_FACE_WIDTH", "800")))
    parser.add_argument("--height", type=int, default=int(os.getenv("IRIS_FACE_HEIGHT", "480")))
    parser.add_argument("--fullscreen", action=argparse.BooleanOptionalAction, default=os.getenv("IRIS_FULLSCREEN", "1") != "0")
    parser.add_argument("--display", default=os.getenv("IRIS_FACE_DISPLAY", ""))
    parser.add_argument("--video-driver", default=os.getenv("IRIS_FACE_VIDEO_DRIVER", ""))
    parser.add_argument("--hide-cursor", action=argparse.BooleanOptionalAction, default=os.getenv("IRIS_HIDE_CURSOR", "1") != "0")
    args = parser.parse_args(argv)
    if not args.serve:
        parser.error("nothing to do: pass --serve to run the robot Pi face renderer")
    return run_face_mirror_server(
        host=args.host,
        port=args.port,
        path=args.path,
        width=args.width,
        height=args.height,
        fullscreen=args.fullscreen,
        display=args.display,
        video_driver=args.video_driver,
        hide_cursor=args.hide_cursor,
    )


if __name__ == "__main__":
    raise SystemExit(main())
