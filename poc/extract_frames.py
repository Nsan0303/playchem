"""0-2: フレーム抽出の方式を比べる。

2つの方式で代表フレームを JPEG で書き出し、枚数・容量・処理時間を計測する。

- interval: 一定間隔（--every 秒ごと）に1枚。FFmpeg で抽出する。
- scene:    画面が大きく変わったときに1枚。OpenCV で色ヒストグラムの差を見る。
            変化がなくても --max-gap 秒ごとには1枚残す。

結果は <出力先>/report.json に保存し、10時間あたりの枚数と容量の見積もりも出す。

使い方:
    python extract_frames.py VIDEO --method interval --every 2 --out results/frames_interval
    python extract_frames.py VIDEO --method scene --threshold 0.35 --out results/frames_scene
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2

TEN_HOURS_SEC = 10 * 60 * 60


def extract_interval(video: Path, out: Path, every: float, max_width: int, quality: int) -> list[dict]:
    """FFmpeg で every 秒ごとに1枚を書き出す。"""
    # FFmpeg の -q:v は 2（高画質）〜31（低画質）。0〜100 の quality から換算する。
    qscale = max(2, min(31, round(31 - quality * 0.29)))
    subprocess.run(
        [
            "ffmpeg", "-v", "error", "-y",
            "-i", str(video),
            "-vf", f"fps=1/{every},scale='min({max_width},iw)':-2",
            "-q:v", str(qscale),
            str(out / "frame_%06d.jpg"),
        ],
        check=True,
    )
    frames = sorted(out.glob("frame_*.jpg"))
    return [{"file": f.name, "at_sec": round(i * every, 3)} for i, f in enumerate(frames)]


def _signature(frame) -> "cv2.typing.MatLike":
    """縮小した画像の HSV ヒストグラム（場面の大まかな色合い）を返す。"""
    small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, [32, 32], [0, 180, 0, 256])
    cv2.normalize(hist, hist)
    return hist


def extract_scene(
    video: Path,
    out: Path,
    sample_every: float,
    threshold: float,
    max_gap: float,
    max_width: int,
    quality: int,
) -> list[dict]:
    """sample_every 秒ごとに画面を調べ、前に残したフレームから大きく変わったら書き出す。"""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"動画を開けません: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(fps * sample_every))

    kept: list[dict] = []
    last_sig = None
    last_kept_sec = -max_gap
    index = 0
    while True:
        # 調べないフレームは grab だけにして、デコード後の画像を取り出さない。
        if not cap.grab():
            break
        if index % step == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            at_sec = index / fps
            sig = _signature(frame)
            changed = last_sig is None or cv2.compareHist(last_sig, sig, cv2.HISTCMP_BHATTACHARYYA) >= threshold
            if changed or at_sec - last_kept_sec >= max_gap:
                h, w = frame.shape[:2]
                if w > max_width:
                    frame = cv2.resize(frame, (max_width, round(h * max_width / w)), interpolation=cv2.INTER_AREA)
                name = f"frame_{len(kept) + 1:06d}.jpg"
                cv2.imwrite(str(out / name), frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
                kept.append({"file": name, "at_sec": round(at_sec, 3), "reason": "scene" if changed else "gap"})
                last_sig = sig
                last_kept_sec = at_sec
        index += 1
    cap.release()
    return kept


def video_duration(video: Path) -> float:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(video)],
        capture_output=True, text=True, check=True,
    )
    return float(result.stdout.strip())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", type=Path)
    parser.add_argument("--method", choices=["interval", "scene"], required=True)
    parser.add_argument("--out", type=Path, required=True, help="フレームと report.json の出力先")
    parser.add_argument("--every", type=float, default=2.0, help="interval: 何秒ごとに1枚か")
    parser.add_argument("--sample-every", type=float, default=0.5, help="scene: 何秒ごとに画面を調べるか")
    parser.add_argument("--threshold", type=float, default=0.35, help="scene: 変化とみなす差（0〜1、大きいほど枚数が減る）")
    parser.add_argument("--max-gap", type=float, default=10.0, help="scene: 変化がなくても1枚残す間隔（秒）")
    parser.add_argument("--max-width", type=int, default=1280, help="書き出す画像の最大幅（px）")
    parser.add_argument("--quality", type=int, default=80, help="JPEG 品質（0〜100）")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.glob("frame_*.jpg")):
        print(f"出力先にすでにフレームがあります。空のフォルダを指定してください: {args.out}", file=sys.stderr)
        return 1

    duration = video_duration(args.video)
    started = time.perf_counter()
    if args.method == "interval":
        frames = extract_interval(args.video, args.out, args.every, args.max_width, args.quality)
        params = {"every": args.every}
    else:
        frames = extract_scene(
            args.video, args.out, args.sample_every, args.threshold, args.max_gap, args.max_width, args.quality
        )
        params = {"sample_every": args.sample_every, "threshold": args.threshold, "max_gap": args.max_gap}
    elapsed = time.perf_counter() - started

    total_bytes = sum((args.out / f["file"]).stat().st_size for f in frames)
    scale = TEN_HOURS_SEC / duration if duration else 0.0
    report = {
        "video": str(args.video),
        "method": args.method,
        "params": {**params, "max_width": args.max_width, "quality": args.quality},
        "video_duration_sec": round(duration, 1),
        "frame_count": len(frames),
        "total_bytes": total_bytes,
        "elapsed_sec": round(elapsed, 1),
        "realtime_ratio": round(duration / elapsed, 1) if elapsed else None,
        "estimate_per_10h": {
            "frame_count": round(len(frames) * scale),
            "total_gb": round(total_bytes * scale / 1e9, 2),
            "elapsed_min": round(elapsed * scale / 60, 1),
        },
        "frames": frames,
    }
    (args.out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = {k: v for k, v in report.items() if k != "frames"}
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
