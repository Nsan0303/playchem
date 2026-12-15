"""録画から味方・敵の色を自動で読み取る（ゲームの設定で色を変えている場合に対応するため）。

画面右上のスコア表示（味方の数字の横のマーク / 敵の数字の横のマーク）は、必ず味方色・敵色で描かれる。
戦闘中（in_play）のフレームから数十枚を選んでこの部分の色相を測り、中央値をとる。

結果は results/<動画名>/team_colors.json に保存し、画面上の敵・味方の量を数える処理（candidate_model.py）や
VLM への質問文（stance_observe.py）で使う。

使い方:
    python team_colors.py results/2026-12-15_02-51-11
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

# 1280x720 の画面での位置 (x0, y0, x1, y1)
SCORE_ALLY = (1150, 18, 1200, 42)
SCORE_ENEMY = (1215, 18, 1265, 42)

# 既定の設定（味方=青、敵=赤）。読み取れなかったときに使う
DEFAULT = {"ally_hue": 105, "enemy_hue": 0}


def color_name(hue: float) -> str:
    """OpenCV の色相（0〜180）を、質問文に使う日本語の色名にする。"""
    h = hue % 180
    if h < 9 or h >= 170:
        return "赤"
    if h < 20:
        return "オレンジ"
    if h < 36:
        return "黄色"
    if h < 81:
        return "緑"
    if h < 96:
        return "水色"
    if h < 126:
        return "青"
    if h < 141:
        return "紫"
    return "マゼンタ（ピンク紫）"


def hue_mask(hsv: np.ndarray, hue: float, width: int = 12, min_s: int = 150, min_v: int = 150) -> np.ndarray:
    """色相が hue ± width の、鮮やかな画素を True にする（赤のように 0 と 180 をまたぐ色にも対応）。"""
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1], hsv[..., 2]
    diff = np.abs(h - int(hue))
    diff = np.minimum(diff, 180 - diff)
    return (diff <= width) & (s > min_s) & (v > min_v)


def _median_hue(images: list, box: tuple[int, int, int, int]) -> tuple[float | None, int]:
    import cv2

    hues = []
    x0, y0, x1, y1 = box
    for img in images:
        if img is None or img.shape[:2] != (720, 1280):
            continue
        hsv = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2HSV).reshape(-1, 3)
        vivid = hsv[(hsv[:, 1] > 120) & (hsv[:, 2] > 150)]
        if len(vivid) > 20:
            # 赤は 0 と 180 をまたぐので、角度として平均する
            ang = vivid[:, 0].astype(float) * 2 * np.pi / 180
            hues.append((np.degrees(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) / 2) % 180)
    if len(hues) < 5:
        return None, len(hues)
    ang = np.array(hues) * 2 * np.pi / 180
    return float((np.degrees(np.arctan2(np.median(np.sin(ang)), np.median(np.cos(ang)))) / 2) % 180), len(hues)


def detect(results_dir: Path, samples: int = 40) -> dict:
    """results/<動画名>/ の hud/frames.jsonl と、frames_3fps/（なければ source.json の動画）から味方・敵の色を読み取り、保存して返す。"""
    out_path = results_dir / "team_colors.json"
    if out_path.exists():
        return json.loads(out_path.read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in (results_dir / "hud" / "frames.jsonl").read_text(encoding="utf-8").splitlines() if line]
    play = [r for r in rows if r["state"] == "in_play"]
    step = max(1, len(play) // samples)
    from video_frames import frame_at

    images = [frame_at(results_dir, r) for r in play[::step]]
    ally, n_ally = _median_hue(images, SCORE_ALLY)
    enemy, n_enemy = _median_hue(images, SCORE_ENEMY)
    detected = ally is not None and enemy is not None and min(abs(ally - enemy), 180 - abs(ally - enemy)) > 20
    result = {
        "ally_hue": round(ally, 1) if detected else DEFAULT["ally_hue"],
        "enemy_hue": round(enemy, 1) if detected else DEFAULT["enemy_hue"],
        "detected": detected,
        "samples": {"ally": n_ally, "enemy": n_enemy},
    }
    result["ally_color"] = color_name(result["ally_hue"])
    result["enemy_color"] = color_name(result["enemy_hue"])
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    return result


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    print(json.dumps(detect(Path(sys.argv[1])), ensure_ascii=False, indent=1))
