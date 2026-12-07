"""Stream simulator camera frames, naming each clip from its measured outcome."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import uuid

from .compat import as_torch


class EpisodeVideo:
    def __init__(self, directory, *, seed, fps):
        self.directory = Path(directory).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.ffmpeg = shutil.which("ffmpeg")
        if self.ffmpeg is None:
            raise RuntimeError("Camera recording requires ffmpeg on PATH")
        self.seed, self.fps = seed, fps
        self.process = None
        self.pending = None
        self.frames = 0
        self.paths = []

    def append(self, camera):
        frame = as_torch(camera.data.output["rgb"])[0, ..., :3].cpu().numpy()
        if self.process is None:
            h, w = frame.shape[:2]
            self.pending = self.directory / f".{uuid.uuid4().hex}.pending.mp4"
            self.process = subprocess.Popen(
                [self.ffmpeg, "-nostdin", "-y", "-loglevel", "error", "-f", "rawvideo",
                 "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(self.fps), "-i", "-",
                 "-an", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", str(self.pending)],
                stdin=subprocess.PIPE,
            )
        self.process.stdin.write(frame.astype("uint8").tobytes())
        self.frames += 1

    def finish(self, episode, outcome):
        if self.process is None:
            return None
        self.process.stdin.close()
        status = self.process.wait()
        self.process = None
        if status != 0:
            raise RuntimeError(f"ffmpeg exited {status}: {self.pending}")
        path = self.directory / f"seed{self.seed}_episode{episode:03d}_{outcome}.mp4"
        if path.exists():
            path = path.with_name(f"{path.stem}_{uuid.uuid4().hex[:8]}{path.suffix}")
        self.pending.rename(path)
        entry = {"path": str(path), "outcome": outcome, "frames": self.frames,
                 "fps": self.fps, "camera": "demo_camera"}
        self.paths.append(entry)
        self.frames = 0
        return entry
