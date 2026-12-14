"""0-4: OW2 の画面表示（HUD）を OpenCV で読み取り、AI を使わずに分かる事実を取り出す。

extract_frames.py が書き出したフレーム（1280x720）を順に読み、次を判定する。

- hud:        HUD（体力バーとスキルアイコン）が出ているか。出ていなければメニュー・ロード・演出中
- hp_ratio:   体力バーの白いマスの割合（0〜1）。体力の数値そのものは読まない
- respawn:    「リスポーンまで」のオレンジ文字が出ているか（＝死亡中）
- killed:     画面中央の「〇〇に倒された」帯と、左下の顔アイコンがドクロになっているか（＝倒された直後）
- skills:     スキルアイコン4つの状態（ready / active / cooldown / locked / none）

さらに、連続するフレームを比べて出来事（events）を作る。

- skill_used: アイコンが ready/active から cooldown に変わった
- died:       死亡（respawn / killed / 体力0）を含む、HUD が消えた区間の始まり（ちらつきは除く）
- hp_drop:    体力が 0.3 以上減った

座標は 1280x720 の画面を前提にしている。画面設定（HUD の大きさ）が違うと合わない。

使い方:
    python hud_read.py results/frames_interval_2s --out results/hud_interval_2s
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

# (x0, y0, x1, y1)。1280x720 の画面での位置。
HP_BAR = (115, 622, 262, 640)
RESPAWN_TEXT = (985, 30, 1200, 72)
KILLED_BANNER = (590, 507, 690, 525)  # 「〇〇に倒された」の明るい灰色の帯（中央部分のみ）
PORTRAIT = (45, 595, 95, 665)  # 左下の顔アイコン。倒されると白いドクロになる
SKILL_ICONS = {
    "slot1_shift": (866, 604, 908, 646),
    "slot2_e": (921, 604, 963, 646),
    "slot3": (975, 604, 1017, 646),
    "slot4": (1029, 604, 1071, 646),
}


def crop(img: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x0, y0, x1, y1 = box
    return img[y0:y1, x0:x1]


def hsv_masks(region: np.ndarray) -> dict[str, float]:
    """領域内の色の割合を返す（白・黄・赤・暗）。"""
    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    total = h.size
    return {
        "white": float(((s < 60) & (v > 190)).sum()) / total,
        "yellow": float(((h >= 20) & (h <= 35) & (s > 120) & (v > 170)).sum()) / total,
        "red": float((((h <= 8) | (h >= 160)) & (s > 120) & (v > 120)).sum()) / total,
        "dark": float((v < 90).sum()) / total,
        "orange": float(((h >= 5) & (h <= 20) & (s > 150) & (v > 170)).sum()) / total,
    }


def skill_state(region: np.ndarray) -> str:
    m = hsv_masks(region)
    # クールダウン中のアイコンは上側が暗い灰色になり、数字が重なる
    if m["dark"] > 0.30 and (m["white"] + m["yellow"]) < 0.45:
        return "cooldown"
    if m["red"] > 0.35:
        return "locked"
    if m["yellow"] > 0.35:
        return "active"
    if m["white"] > 0.35:
        return "ready"
    return "none"


def read_frame(img: np.ndarray) -> dict:
    hp = hsv_masks(crop(img, HP_BAR))
    # オレンジの文字が暗い帯の上に出る。背景のオレンジ（炎や夕日）と区別するため両方を見る
    rt = hsv_masks(crop(img, RESPAWN_TEXT))
    respawn = rt["orange"] > 0.08 and rt["dark"] > 0.4
    # 中央の帯は他の通知（ラウンド開始など）でも出るので、ドクロと両方そろったときだけ倒されたとみなす
    killed = hsv_masks(crop(img, KILLED_BANNER))["white"] > 0.6 and hsv_masks(crop(img, PORTRAIT))["white"] > 0.2
    skills = {name: skill_state(crop(img, box)) for name, box in SKILL_ICONS.items()}
    icon_like = sum(state != "none" for state in skills.values())
    # 真っ暗な画面ではすべて cooldown に見えるので、使用可能なアイコンが1つ以上あることも条件にする
    usable = sum(state in ("ready", "active", "locked") for state in skills.values())
    hud = icon_like >= 3 and usable >= 1
    return {
        "hud": hud,
        "hp_ratio": round(hp["white"], 3) if hud else None,
        "respawn": respawn,
        "killed": killed,
        "skills": skills if hud else None,
    }


def to_state(row: dict) -> str:
    """フレーム単位の大まかな状態。AI の場面分類の代わりに使う。"""
    if row["killed"]:
        return "dead"
    # 体力が残っている HUD と一緒に出たオレンジは背景の誤検出とみなす
    # （キルカメラ中も相手の体力が映るが、前後の「倒された」表示で死亡区間として拾える）
    if row["respawn"] and not (row["hud"] and row["hp_ratio"] is not None and row["hp_ratio"] >= 0.1):
        return "dead"
    if not row["hud"]:
        return "no_hud"
    if row["hp_ratio"] is not None and row["hp_ratio"] < 0.02:
        return "dead"
    return "in_play"


def runs(rows: list[dict]) -> list[tuple[str, int, int]]:
    """state の連続区間を (state, 開始index, 終了index) で返す。"""
    out = []
    for i, r in enumerate(rows):
        if out and out[-1][0] == r["state"]:
            out[-1] = (r["state"], out[-1][1], i)
        else:
            out.append((r["state"], i, i))
    return out


def make_events(
    rows: list[dict],
    min_dead_sec: float = 1.0,
    min_block_sec: float = 4.0,
    flicker_sec: float = 1.5,
    merge_sec: float = 12.0,
    warmup_sec: float = 10.0,
    skill_gap_sec: float = 2.0,
    hp_window_sec: float = 2.0,
) -> list[dict]:
    """ちらつきでイベントを数えないよう、連続区間で判定する。しきい値は秒で持ち、抽出間隔（2秒ごと・3FPSなど）に合わせて枚数に直す。

    - died: in_play 以外が続く区間（キルカメラ中は HUD が消えたり相手の HUD が映ったりする）のうち、
      dead が min_dead_sec 以上ある区間、または dead を含み min_block_sec 以上続く区間の始まり。
      flicker_sec 未満の in_play は区間の一部とみなす。直前の死亡から merge_sec 以内なら同じ死亡とみなす
    - 試合開始前と、最後に in_play が warmup_sec 続いた後（試合終了画面）は数えない
    - skill_used: 前後とも in_play で、ready/active から cooldown に変わり次の枚でも cooldown のとき。同じスロットは skill_gap_sec 空ける
    - hp_drop: hp_window_sec 以内に体力が 0.3 以上減ったとき
    """
    events: list[dict] = []
    if len(rows) < 2:
        return events
    dt = (rows[-1]["at_sec"] - rows[0]["at_sec"]) / (len(rows) - 1)
    n = lambda sec: max(1, round(sec / dt))  # noqa: E731
    min_dead, min_block, flicker, warmup = max(2, n(min_dead_sec)), max(3, n(min_block_sec)), n(flicker_sec), n(warmup_sec)

    segments = runs(rows)
    long_play = [(a, b) for st, a, b in segments if st == "in_play" and b - a + 1 >= warmup]
    if not long_play:
        return events
    started_at, ended_at = long_play[0][0], long_play[-1][1]

    blocks: list[list[int]] = []
    open_block = False
    for st, a, b in segments:
        if a < started_at or a > ended_at:
            continue
        if st == "in_play" and b - a + 1 >= flicker:
            open_block = False
            continue
        if not open_block:
            blocks.append([])
            open_block = True
        blocks[-1].extend(range(a, b + 1))
    last_death = None
    for block in blocks:
        dead = [i for i in block if rows[i]["state"] == "dead"]
        if len(dead) < min_dead and not (dead and len(block) >= min_block):
            continue
        t = rows[block[0]]["at_sec"]
        if last_death is not None and t - last_death < merge_sec:
            continue
        events.append({"at_sec": t, "type": "died", "dead_frames": len(dead)})
        last_death = rows[dead[-1]]["at_sec"]

    last_skill: dict[str, float] = {}
    hp_win = n(hp_window_sec)
    last_hp_drop = None
    for i in range(max(started_at, 1), ended_at + 1):
        prev, cur = rows[i - 1], rows[i]
        if prev["state"] != "in_play" or cur["state"] != "in_play":
            continue
        t = cur["at_sec"]
        nxt = rows[i + 1] if i + 1 < len(rows) else None
        if prev["skills"] and cur["skills"]:
            for slot, state in cur["skills"].items():
                held = nxt is None or not nxt["skills"] or nxt["skills"].get(slot) == "cooldown"
                recent = slot in last_skill and t - last_skill[slot] < skill_gap_sec
                if state == "cooldown" and prev["skills"][slot] in ("ready", "active") and held and not recent:
                    events.append({"at_sec": t, "type": "skill_used", "slot": slot})
                    last_skill[slot] = t
        window = [r["hp_ratio"] for r in rows[max(0, i - hp_win):i] if r["state"] == "in_play" and r["hp_ratio"] is not None]
        if window and cur["hp_ratio"] is not None and max(window) - cur["hp_ratio"] >= 0.3:
            if last_hp_drop is None or t - last_hp_drop >= hp_window_sec:
                events.append({"at_sec": t, "type": "hp_drop", "from": max(window), "to": cur["hp_ratio"]})
                last_hp_drop = t
    return events


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("frames_dir", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    report = json.loads((args.frames_dir / "report.json").read_text(encoding="utf-8"))
    rows = []
    for frame in report["frames"]:
        img = cv2.imread(str(args.frames_dir / frame["file"]))
        if img is None or img.shape[:2] != (720, 1280):
            print(f"1280x720 ではないため飛ばします: {frame['file']}", file=sys.stderr)
            continue
        row = {"file": frame["file"], "at_sec": frame["at_sec"], **read_frame(img)}
        row["state"] = to_state(row)
        rows.append(row)

    events = make_events(rows)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "frames.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    (args.out / "events.json").write_text(json.dumps(events, ensure_ascii=False, indent=1), encoding="utf-8")

    counts: dict[str, int] = {}
    for e in events:
        key = e["type"] + (f":{e['slot']}" if "slot" in e else "")
        counts[key] = counts.get(key, 0) + 1
    states: dict[str, int] = {}
    for r in rows:
        states[r["state"]] = states.get(r["state"], 0) + 1
    summary = {"frames": len(rows), "states": states, "events": counts, "data_source": "real"}
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
