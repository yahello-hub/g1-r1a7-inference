#!/usr/bin/env python3
"""Local desktop viewer for the robot image-server stream.

The viewer is deliberately a separate process.  The desktop GUI event loop can
therefore never block the policy inference or the 30 Hz robot control loop.
Multiple ZMQ SUB clients may observe the image_server PUB stream, so this
process is read-only and can run beside ACT or OpenPI.
"""

from __future__ import annotations

import argparse
import logging
import os
import signal
import subprocess
import sys
from pathlib import Path


LOGGER = logging.getLogger("robot_camera_viewer")
DEFAULT_TITLE = "G1 Robot View - terminal controls the robot"


class CameraViewerProcess:
    """Lifecycle wrapper used by inference entry points."""

    def __init__(
        self,
        *,
        enabled: bool,
        server: str,
        port: int,
        title: str,
        max_width: int = 1600,
    ) -> None:
        self.enabled = bool(enabled)
        self.server = str(server)
        self.port = int(port)
        self.title = str(title)
        self.max_width = int(max_width)
        self._process: subprocess.Popen | None = None

    def start(self) -> None:
        if not self.enabled:
            return
        if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            LOGGER.warning(
                "Camera display requested, but DISPLAY/WAYLAND_DISPLAY is unset; "
                "continuing inference without a GUI window"
            )
            return
        command = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--server",
            self.server,
            "--port",
            str(self.port),
            "--title",
            self.title,
            "--max-width",
            str(self.max_width),
        ]
        try:
            self._process = subprocess.Popen(command, start_new_session=True)
            LOGGER.info(
                "Local robot camera viewer started: tcp://%s:%d (pid=%d)",
                self.server,
                self.port,
                self._process.pid,
            )
        except Exception as exc:
            LOGGER.warning("Cannot start local camera viewer: %s", exc)
            self._process = None

    def stop(self) -> None:
        process = self._process
        self._process = None
        if process is None or process.poll() is not None:
            return
        try:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=2.0)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            if process.poll() is None:
                process.kill()
                process.wait(timeout=1.0)

    def __enter__(self) -> "CameraViewerProcess":
        self.start()
        return self

    def __exit__(self, _exc_type, _exc, _traceback) -> None:
        self.stop()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Display the read-only G1 image-server stream in a local desktop window"
    )
    parser.add_argument("--server", default="192.168.123.164")
    parser.add_argument("--port", default=5555, type=int)
    parser.add_argument("--title", default=DEFAULT_TITLE)
    parser.add_argument("--max-width", default=1600, type=int)
    return parser.parse_args()


def _fit_width(image, max_width: int, cv2):
    if max_width <= 0 or image.shape[1] <= max_width:
        return image
    scale = max_width / float(image.shape[1])
    target = (max_width, max(1, int(round(image.shape[0] * scale))))
    return cv2.resize(image, target, interpolation=cv2.INTER_AREA)


def _horizontal_composite(image):
    """Normalize supported wire layouts to head(1280) | wrist(1280)."""
    height, width = image.shape[:2]
    if (height, width) == (480, 2560):
        return image
    if (height, width) == (960, 1280):
        import numpy as np

        return np.concatenate([image[:480], image[480:]], axis=1)
    return None


def main() -> None:
    args = _parse_args()
    if args.max_width < 320:
        raise SystemExit("--max-width must be at least 320")

    import cv2
    import numpy as np
    import tkinter as tk
    import time
    import zmq
    from PIL import Image, ImageTk

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    endpoint = f"tcp://{args.server}:{args.port}"
    context = zmq.Context()
    socket = context.socket(zmq.SUB)
    socket.setsockopt(zmq.SUBSCRIBE, b"")
    socket.setsockopt(zmq.RCVHWM, 1)
    socket.setsockopt(zmq.LINGER, 0)
    socket.connect(endpoint)

    running = True

    def stop(_signum=None, _frame=None):
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)

    try:
        root = tk.Tk()
        root.title(args.title)
        root.configure(background="#111111")
        image_label = tk.Label(root, background="#111111")
        image_label.pack(fill=tk.BOTH, expand=True)
        status_label = tk.Label(
            root,
            text=f"Waiting for {endpoint} | Q or Esc closes VIEW ONLY",
            anchor="w",
            foreground="#90ee90",
            background="#111111",
            padx=8,
            pady=5,
        )
        status_label.pack(fill=tk.X)
    except tk.TclError as exc:
        LOGGER.warning("Tk desktop GUI is unavailable; camera viewer stopped: %s", exc)
        socket.close(linger=0)
        context.term()
        return

    poller = zmq.Poller()
    poller.register(socket, zmq.POLLIN)
    frame_count = 0
    fps = 0.0
    fps_started = time.monotonic()
    last_valid = time.monotonic()
    warned_shape = None
    first_frame_logged = False
    LOGGER.info("Robot camera viewer connected to %s", endpoint)

    photo = None

    def close_viewer(_event=None):
        nonlocal running
        running = False
        try:
            root.destroy()
        except tk.TclError:
            pass

    root.protocol("WM_DELETE_WINDOW", close_viewer)
    root.bind("q", close_viewer)
    root.bind("Q", close_viewer)
    root.bind("<Escape>", close_viewer)

    def update_frame():
        nonlocal frame_count, fps, fps_started, last_valid, warned_shape, photo
        nonlocal first_frame_logged
        if not running:
            close_viewer()
            return
        try:
            events = dict(poller.poll(0))
            if socket in events:
                raw = socket.recv()
                # Drain queued frames and show only the freshest image.
                while socket.getsockopt(zmq.EVENTS) & zmq.POLLIN:
                    try:
                        raw = socket.recv(zmq.NOBLOCK)
                    except zmq.Again:
                        break
                decoded = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
                if decoded is not None:
                    frame = _horizontal_composite(decoded)
                    if frame is None:
                        shape = tuple(decoded.shape)
                        if shape != warned_shape:
                            LOGGER.warning(
                                "Unsupported image shape %s; expected 480x2560 or 960x1280",
                                shape,
                            )
                            warned_shape = shape
                    else:
                        last_valid = time.monotonic()
                        if not first_frame_logged:
                            LOGGER.info(
                                "First robot camera frame: transport=%s display-layout=%s",
                                tuple(decoded.shape),
                                tuple(frame.shape),
                            )
                            first_frame_logged = True
                        frame_count += 1
                        elapsed = last_valid - fps_started
                        if elapsed >= 1.0:
                            fps = frame_count / elapsed
                            frame_count = 0
                            fps_started = last_valid

                        split = frame.shape[1] // 2
                        cv2.line(frame, (split, 0), (split, frame.shape[0]), (0, 255, 255), 2)
                        cv2.putText(
                            frame,
                            "HEAD VIEW",
                            (18, 36),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.85,
                            (0, 255, 255),
                            2,
                            cv2.LINE_AA,
                        )
                        cv2.putText(
                            frame,
                            "WRIST VIEW",
                            (split + 18, 36),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.85,
                            (0, 255, 255),
                            2,
                            cv2.LINE_AA,
                        )
                        cv2.putText(
                            frame,
                            f"{fps:.1f} FPS",
                            (18, frame.shape[0] - 18),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.65,
                            (80, 255, 80),
                            2,
                            cv2.LINE_AA,
                        )
                        display = _fit_width(frame, args.max_width, cv2)
                        rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
                        photo = ImageTk.PhotoImage(Image.fromarray(rgb))
                        image_label.configure(image=photo)
                        status_label.configure(
                            text=(
                                f"{endpoint} | {display.shape[1]}x{display.shape[0]} | "
                                f"{fps:.1f} FPS | Q or Esc closes VIEW ONLY"
                            )
                        )

            if time.monotonic() - last_valid > 5.0:
                LOGGER.warning("Waiting for a valid image from %s", endpoint)
                status_label.configure(
                    text=f"Waiting for {endpoint} | Q or Esc closes VIEW ONLY"
                )
                last_valid = time.monotonic()
        except (tk.TclError, zmq.ZMQError):
            close_viewer()
            return
        root.after(15, update_frame)

    root.after(0, update_frame)
    try:
        root.mainloop()
    finally:
        socket.close(linger=0)
        context.term()


if __name__ == "__main__":
    main()
