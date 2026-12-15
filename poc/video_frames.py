"""動画からフレームを直接読む（JPEG に書き出さない）。

3FPS で JPEG を保存すると 10分の動画で約160MB、10時間で約9GB になる。
読み取り（hud_read / 色の判定 / 画面上の敵・味方の量）は保存しなくてもできるので、
ffmpeg から画素をそのまま受け取って1枚ずつ処理する。

results/<動画名>/source.json に元の動画の場所とフレームレートを書いておき、
後から特定の時刻の画面が必要になったら grab() でその時刻だけ取り出す。
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Iterator

import numpy as np


def iter_video(video: Path, fps: float, width: int = 1280, height: int = 720) -> Iterator[tuple[float, np.ndarray]]:
    """(時刻[秒], BGR 画像) を1枚ずつ返す。全フレームをメモリに載せない。"""
    cmd = [
        "ffmpeg", "-loglevel", "error", "-i", str(video),
        "-vf", f"fps={fps},scale={width}:{height}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    size = width * height * 3
    i = 0
    try:
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            yield round(i / fps, 3), np.frombuffer(buf, np.uint8).reshape(height, width, 3)
            i += 1
    finally:
        proc.stdout.close()
        proc.wait()


def grab(video: Path, at_sec: float, width: int = 1280, height: int = 720) -> np.ndarray | None:
    """指定した時刻の1枚だけを取り出す。"""
    cmd = [
        "ffmpeg", "-loglevel", "error", "-ss", f"{at_sec:.3f}", "-i", str(video), "-frames:v", "1",
        "-vf", f"scale={width}:{height}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
    ]
    buf = subprocess.run(cmd, stdout=subprocess.PIPE, check=False).stdout
    if len(buf) < width * height * 3:
        return None
    return np.frombuffer(buf[: width * height * 3], np.uint8).reshape(height, width, 3)


def write_source(results_dir: Path, video: Path, fps: float) -> None:
    """動画の場所は results/<動画名>/ からの相対パスで書く（別の環境から同じフォルダを開いても辿れるように）。"""
    results_dir.mkdir(parents=True, exist_ok=True)
    try:
        where = Path(os.path.relpath(Path(video).resolve(), results_dir.resolve())).as_posix()
    except ValueError:  # Windows でドライブが違うとき
        where = str(Path(video).resolve())
    (results_dir / "source.json").write_text(
        json.dumps({"video": where, "fps": fps}, ensure_ascii=False, indent=1), encoding="utf-8"
    )


def read_source(results_dir: Path) -> dict | None:
    """source.json を読み、動画の場所を実際のパスにして返す。動画が見つからなければ None。"""
    path = results_dir / "source.json"
    if not path.exists():
        return None
    src = json.loads(path.read_text(encoding="utf-8"))
    video = Path(src["video"])
    if not video.is_absolute():
        video = results_dir / video
    if not video.exists():
        return None
    return {**src, "video": str(video)}


def frame_at(results_dir: Path, row: dict) -> np.ndarray | None:
    """hud/frames.jsonl の1行に対応する画面を返す。保存したフレームがあればそれを、なければ動画から取り出す。"""
    import cv2

    if row.get("file"):
        path = results_dir / "frames_3fps" / row["file"]
        if path.exists():
            return cv2.imread(str(path))
    src = read_source(results_dir)
    return grab(Path(src["video"]), row["at_sec"]) if src else None
