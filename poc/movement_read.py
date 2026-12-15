"""第1層の補助: 録画の画面の動きから、プレイヤーが前に出ているか・下がっているかを推定する（AI は使わない）。

一人称の画面では、自分が前に進むと景色が外へ流れ、下がると内へ流れる。視点を回しただけでも景色は流れるので、
前後の画面で対応する点（特徴点）を追いかけ、カメラの「回転」と「移動の向き」を分けて計算する（基本行列 / Essential 行列）。

- 15FPS で読み、0.2秒離れた画面の組ごとに forward（+ 前進 / - 後退、カメラの向きに対する前後成分）と yaw（左右の回転）を出す
- window_sec ごとに区切り、区切りの最初に向いていた方向（多くは敵や目標のいる方向）を基準に、
  その方向へ近づいたか（advance）、離れたか（retreat）を判定する。振り返って走り去る動きも retreat になる
- HUD 読み取り（hud_read.py）の結果があれば、in_play の時間だけを使う

精度は本人の正解区間（--labels）で確かめる。1本目の結果は summary.json の label_check を参照。
結果は観測（observations）であり、指標スコアではない。

使い方:
    python movement_read.py "../test_video/2026-12-15 02-51-11.mp4" --hud results/hud_3fps --out results/movement
    python movement_read.py VIDEO --hud results/hud_3fps --out results/movement --labels labels/test_video_01_stance.json
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

W, H = 640, 360
# Overwatch の既定の水平視野角は 103 度
FOCAL = (W / 2) / np.tan(np.radians(103 / 2))
K = np.array([[FOCAL, 0, W / 2], [0, FOCAL, H / 2], [0, 0, 1]])


def track_mask() -> np.ndarray:
    """特徴点を探す範囲。上部の目標表示・キルログ、下部の HUD、右下の自分の武器を除く。"""
    m = np.zeros((H, W), np.uint8)
    m[60:280, :] = 255
    m[60:110, 480:] = 0
    m[180:, 330:] = 0
    return m


def read_frames(video: Path, fps: float, start: float | None, end: float | None):
    """ffmpeg で縮小したグレー画像を1枚ずつ返す（全フレームをメモリに載せない）。"""
    cmd = ["ffmpeg", "-loglevel", "error"]
    if start is not None:
        cmd += ["-ss", str(start)]
    cmd += ["-i", str(video)]
    if end is not None:
        cmd += ["-t", str(end - (start or 0))]
    cmd += ["-vf", f"fps={fps},scale={W}:{H}", "-f", "rawvideo", "-pix_fmt", "gray", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    size = W * H
    i = 0
    try:
        while True:
            buf = proc.stdout.read(size)
            if len(buf) < size:
                break
            yield (start or 0) + i / fps, np.frombuffer(buf, np.uint8).reshape(H, W)
            i += 1
    finally:
        proc.stdout.close()
        proc.wait()


def camera_motion(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> tuple[float, float] | None:
    """2枚の画面から (forward, yaw) を返す。動きが小さい・点が足りないときは None。

    forward: 移動の向きのうちカメラ前方の成分（-1〜1、+ が前進）。移動量そのものは分からない
    yaw: 左右の回転（ラジアン）
    """
    p0 = cv2.goodFeaturesToTrack(a, 300, 0.01, 8, mask=mask)
    if p0 is None or len(p0) < 30:
        return None
    p1, st, _ = cv2.calcOpticalFlowPyrLK(a, b, p0, None, winSize=(21, 21), maxLevel=3)
    ok = st.ravel() == 1
    p0, p1 = p0[ok].reshape(-1, 2), p1[ok].reshape(-1, 2)
    # ほとんど動いていなければ向きを決められない
    if len(p0) < 30 or np.median(np.linalg.norm(p1 - p0, axis=1)) < 1.0:
        return None
    try:
        E, inliers = cv2.findEssentialMat(p0, p1, K, method=cv2.USAC_FAST, prob=0.99, threshold=1.0)
    except cv2.error:
        return None
    if E is None or E.shape != (3, 3):
        return None
    n, R, t, _ = cv2.recoverPose(E, p0, p1, K, mask=inliers)
    if n < 20:
        return None
    return -float(t[2, 0]), float(np.arctan2(R[0, 2], R[2, 2]))


def classify(pairs: list[dict], threshold: float) -> tuple[str, float | None, int]:
    """区間内の動きを、区間の最初の向きを基準に advance / retreat / unclear に分ける。

    推定は1組ごとのぶれが大きく、何枚目から数え始めるかで結果が変わる。そこで間引き方（phase）を
    ずらした系列ごとに向きを積み上げて判定し、その平均をとる。
    """
    per_phase = []
    for phase in sorted({p.get("phase", 0) for p in pairs}):
        yaw, scores = 0.0, []
        for p in pairs:
            if p.get("phase", 0) != phase:
                continue
            yaw += p["yaw"]
            scores.append(p["forward"] * np.cos(yaw))
        if len(scores) >= 3:
            per_phase.append(float(np.mean(scores)))
    if not per_phase:
        return "unclear", None, len(pairs)
    score = float(np.mean(per_phase))
    label = "advance" if score > threshold else "retreat" if score < -threshold else "unclear"
    return label, round(score, 3), len(pairs)


def off_play_times(hud_dir: Path | None, min_sec: float = 1.5) -> list[tuple[float, float]]:
    """HUD が min_sec 以上続けて消えている・死亡中の時間（メニュー、キルカメラ、リスポーン待ちなど）。
    一瞬のちらつきまで除くと、死亡直前の動きが消えてしまうので短いものは残す。"""
    if hud_dir is None:
        return []
    rows = [json.loads(line) for line in (hud_dir / "frames.jsonl").read_text(encoding="utf-8").splitlines() if line]
    spans, cur = [], None
    for r in rows:
        if r["state"] != "in_play":
            cur = [r["at_sec"], r["at_sec"]] if cur is None else [cur[0], r["at_sec"]]
        else:
            if cur is not None and cur[1] - cur[0] >= min_sec:
                spans.append(tuple(cur))
            cur = None
    if cur is not None and cur[1] - cur[0] >= min_sec:
        spans.append(tuple(cur))
    return spans


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--hud", type=Path, help="hud_read.py の出力フォルダ（in_play の時間だけ使う）")
    parser.add_argument("--fps", type=float, default=15.0, help="読み込む枚数（毎秒）")
    parser.add_argument("--stride", type=int, default=3, help="何枚離れた画面どうしを比べるか。15FPS・3枚＝0.2秒間隔で、間引き方の違う3系列を平均する")
    parser.add_argument("--window-sec", type=float, default=3.0)
    parser.add_argument("--threshold", type=float, default=0.1)
    parser.add_argument("--start", type=float)
    parser.add_argument("--end", type=float)
    parser.add_argument("--labels", type=Path, help="本人の正解区間（JSON）。あれば区間ごとに判定して突き合わせる")
    args = parser.parse_args()

    mask = track_mask()
    off = off_play_times(args.hud)

    def playing(t: float) -> bool:
        return not any(a <= t <= b for a, b in off)

    started = time.perf_counter()
    pairs: list[dict] = []
    buf: list[tuple[float, np.ndarray]] = []
    first_t = last_t = None
    for i, (t, img) in enumerate(read_frames(args.video, args.fps, args.start, args.end)):
        buf.append((t, img))
        if len(buf) > args.stride:
            t0, a = buf.pop(0)
            if playing(t0) and playing(t):
                m = camera_motion(a, img, mask)
                if m is not None:
                    pairs.append({"at_sec": round(t, 2), "phase": i % args.stride, "forward": round(m[0], 3), "yaw": round(m[1], 4)})
        first_t = t if first_t is None else first_t
        last_t = t
    elapsed = time.perf_counter() - started

    windows = []
    if pairs:
        t0, t_end = pairs[0]["at_sec"], pairs[-1]["at_sec"]
        while t0 < t_end:
            w = [p for p in pairs if t0 <= p["at_sec"] < t0 + args.window_sec]
            label, score, n = classify(w, args.threshold)
            windows.append({"start": round(t0, 2), "end": round(t0 + args.window_sec, 2), "label": label, "score": score, "pairs": n})
            t0 += args.window_sec

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "motion.jsonl").open("w", encoding="utf-8") as f:
        for p in pairs:
            f.write(json.dumps(p) + "\n")
    (args.out / "windows.json").write_text(json.dumps(windows, ensure_ascii=False, indent=1), encoding="utf-8")

    judged = [w for w in windows if w["label"] != "unclear"]
    video_sec = (last_t - first_t) if first_t is not None else None
    summary = {
        "video": str(args.video),
        "fps": args.fps,
        "stride": args.stride,
        "window_sec": args.window_sec,
        "pairs": len(pairs),
        "windows": len(windows),
        "share": {k: round(sum(w["label"] == k for w in windows) / len(windows), 3) if windows else None for k in ("advance", "retreat", "unclear")},
        "retreat_given_judged": round(sum(w["label"] == "retreat" for w in judged) / len(judged), 3) if judged else None,
        "elapsed_sec": round(elapsed, 1),
        "data_source": "real",
        "note": "観測値。精度は本人ラベルで一部確認しただけなので、指標スコアには直接使わない",
    }
    if video_sec:
        summary["realtime_ratio"] = round(elapsed / video_sec, 3)

    if args.labels:
        # label_tool.py のファイルには前進・後退以外のラベルも入るので、前進・後退だけを使う
        segs = [s for s in json.loads(args.labels.read_text(encoding="utf-8"))["segments"]
                if s.get("category", "movement") == "movement" and s["label"] in ("advance", "retreat")]
        rows = []
        for s in segs:
            w = [p for p in pairs if s["start"] <= p["at_sec"] <= s["end"]]
            label, score, n = classify(w, args.threshold)
            rows.append({"start": s["start"], "end": s["end"], "truth": s["label"], "pred": label, "score": score, "pairs": n})
        summary["label_check"] = {
            "correct": sum(r["pred"] == r["truth"] for r in rows),
            "wrong": sum(r["pred"] not in ("unclear", r["truth"]) for r in rows),
            "unclear": sum(r["pred"] == "unclear" for r in rows),
            "segments": rows,
        }
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "label_check"}, ensure_ascii=False, indent=2))
    if args.labels:
        lc = summary["label_check"]
        print(f"正解区間: 正解 {lc['correct']} / 誤り {lc['wrong']} / 判定不能 {lc['unclear']}")
        for r in lc["segments"]:
            print(f"  {r['start']}-{r['end']} 正解={r['truth']} 判定={r['pred']} score={r['score']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
