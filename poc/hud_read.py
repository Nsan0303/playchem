"""0-4: OW2 の画面表示（HUD）を OpenCV で読み取り、AI を使わずに分かる事実を取り出す。

extract_frames.py が書き出したフレーム（1280x720）を順に読み、次を判定する。

- hud:        HUD（体力バーとスキルアイコン）が出ているか。出ていなければメニュー・ロード・演出中
- hp_ratio:   体力バーの白いマスの割合（0〜1）。体力の数値そのものは読まない
- respawn:    「リスポーンまで」のオレンジ文字が出ているか（＝死亡中）
- killed:     画面中央の「〇〇に倒された」帯と、左下の顔アイコンがドクロになっているか（＝倒された直後）
- skills:     スキルアイコン4つの状態（ready / active / cooldown / locked / none）。HUD が出ているかの判定に使う
- end_screen: 試合終了の VICTORY / DEFEAT の画面なら、文字の色相（味方色・敵色と比べて勝敗を決める）。それ以外は null
- scoreboard: Tab のスコアボードが出ているか（数字の読み取りは scoreboard_read.py）
- skill_cd:   スキルアイコン4つが「使える・白（ready）/ 黄色く光っている（lit）/ クールダウン中（cooldown）/ どちらでもない（other）」か

さらに、連続するフレームを比べて出来事（events）を作る。

- skill_used: アイコンが「使える」からクールダウン表示（灰色の上に数字）に変わり、そのまま続いた。
              直前に同じ枠が光っていたときは after_lit_sec（光ってからの秒数）を付ける
- skill_lit:  アイコンが白から黄色に変わり、そのまま続いた（効果中・強化中など。意味はヒーローと枠による）
- died:       死亡（respawn / killed / 体力0）を含む、HUD が消えた区間の始まり（ちらつきは除く）
- hp_drop:    体力が 0.3 以上減った

座標は 1280x720 の画面を前提にしている。画面設定（HUD の大きさ）が違うと合わない。

使い方:
    python hud_read.py results/frames_interval_2s --out results/hud_interval_2s   # 切り出し済みのフレームから
    python hud_read.py "D:/playchem/test_video/xxx.mp4" --fps 3 --out results/xxx/hud   # 動画から直接（フレームを保存しない）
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
# クールダウン判定用。アイコンは画面の揺れやスロットごとの高さの違いで上下に10px ほど動くので、縦を広めに取る
SKILL_CD_X = {
    "slot1_shift": (873, 903),
    "slot2_e": (926, 958),
    "slot3": (975, 1009),
    "slot4": (1029, 1061),
}
SKILL_CD_Y = (598, 660)
# Tab のスコアボード: 白い見出し行（E A D DMG H MIT）と、味方・敵の行の左端の色帯
SCOREBOARD_HEADER = (185, 108, 785, 122)
SCOREBOARD_ALLY_STRIP = (180, 130, 196, 340)
SCOREBOARD_ENEMY_STRIP = (180, 400, 196, 610)
# 試合終了の VICTORY / DEFEAT: 黒い背景の中央に大きな色文字
END_TEXT = (420, 330, 860, 395)
END_DARK = (400, 50, 880, 250)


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


def skill_cd_state(region: np.ndarray) -> str:
    """クールダウン中のアイコンは、上側が灰色になり白い数字が重なる（下から黄色く戻っていく）。

    使える状態のアイコンは白の地に黒い絵。黄色の地は効果中や強化中（ドクトリンのEは使うと黄色になり、
    効果が切れるとクールダウンの数字が出る。本人の記憶と 8:41→9:05、9:51→10:10 で一致）。
    クールダウンは色の違いではなく「灰色の地が出たか」で見る。白・黄の地が大きく残っているときは、黒い絵の縁が灰色に
    見えているだけなのでクールダウンとみなさない（2本目の録画の目視確認で決めた値）。
    """
    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    grey = float(((s < 70) & (v > 80) & (v < 175)).mean())
    white = float(((s < 60) & (v >= 190)).mean())
    yellow = float(((h >= 20) & (h <= 35) & (s > 120) & (v > 170)).mean())
    if yellow >= 0.4:
        return "lit"
    if white >= 0.3:
        return "ready"
    if grey >= 0.12 and white < 0.3 and yellow < 0.4:
        return "cooldown"
    return "other"


def is_scoreboard(img: np.ndarray) -> bool:
    header = crop(img, SCOREBOARD_HEADER).min(axis=2)
    if header.mean() <= 170 or header.std() >= 40:
        return False
    # 色帯はチームの色（設定で変えられる）なので、色相は見ずに「鮮やかか」だけを見る
    for box in (SCOREBOARD_ALLY_STRIP, SCOREBOARD_ENEMY_STRIP):
        hsv = cv2.cvtColor(crop(img, box), cv2.COLOR_BGR2HSV)
        if ((hsv[..., 1] > 100) & (hsv[..., 2] > 120)).mean() < 0.5:
            return False
    return True


def end_screen_hue(img: np.ndarray) -> float | None:
    if float(cv2.cvtColor(crop(img, END_DARK), cv2.COLOR_BGR2HSV)[..., 2].mean()) > 15:
        return None
    hsv = cv2.cvtColor(crop(img, END_TEXT), cv2.COLOR_BGR2HSV)
    vivid = (hsv[..., 1] > 120) & (hsv[..., 2] > 150)
    if vivid.mean() < 0.15:
        return None
    return float(np.median(hsv[..., 0][vivid]))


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
        "scoreboard": is_scoreboard(img),
        "end_screen": end_screen_hue(img),
        "skill_cd": {
            name: skill_cd_state(img[SKILL_CD_Y[0]:SKILL_CD_Y[1], x0:x1]) for name, (x0, x1) in SKILL_CD_X.items()
        }
        if hud
        else None,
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
    skill_ready_sec: float = 0.6,
    skill_hold_sec: float = 1.3,
    hp_window_sec: float = 2.0,
) -> list[dict]:
    """ちらつきでイベントを数えないよう、連続区間で判定する。しきい値は秒で持ち、抽出間隔（2秒ごと・3FPSなど）に合わせて枚数に直す。

    - died: in_play 以外が続く区間（キルカメラ中は HUD が消えたり相手の HUD が映ったりする）のうち、
      dead が min_dead_sec 以上ある区間、または dead を2枚以上含み min_block_sec 以上続く区間の始まり。
      flicker_sec 未満の in_play は区間の一部とみなす。直前の死亡から merge_sec 以内なら同じ死亡とみなす
    - 試合開始前と、試合終了の VICTORY / DEFEAT 画面より後は数えない。終了画面が見つからなければ、
      最後に in_play が warmup_sec 続いた後を終了とみなす（終了直前に倒されると、この場合は数え落とす）
    - skill_used: skill_cd が skill_ready_sec の間 ready のあと cooldown に変わり、その後 skill_hold_sec の間に ready に戻らず
      半分以上が cooldown のとき（一瞬の光や暗転は数えない）。同じスロットは skill_gap_sec 空ける。
      録画2本（ドクトリン）で検出した83件をアイコンの連続画像で目視確認し、すべて実際の使用だった（誤検出0件）。
      見逃しはある（2本目で気づいたもの: 449秒・545秒・559秒付近。直後に画面が光ってアイコンが一瞬「使える」に見えたもの）。
      直前に同じ枠が光っていた（skill_lit）ときは after_lit_sec を付ける。ドクトリンのEのように、光った時が使用で
      数字が出た時は効果切れ、という枠がある（Shift のように光った後に使うと数字が出る枠もある）
    - skill_lit: skill_cd が ready（白）から lit（黄）に変わり、skill_hold_sec の間 3/4 以上が lit のとき。
      画面が光ったときは隣の枠も同時に黄色くなるので、同じ枚で別の枠も lit に変わったものは数えない。
      2本目で E の光った時刻が本人の記憶（8:41・9:51・10:35）と1秒以内で一致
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
    end_screens = [i for i, r in enumerate(rows) if r.get("end_screen") is not None and i > started_at]
    if end_screens:
        ended_at = end_screens[0] - 1
        events.append({"at_sec": rows[end_screens[0]]["at_sec"], "type": "match_end", "text_hue": rows[end_screens[0]]["end_screen"]})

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
        # dead が1枚だけの区間は、演出で体力バーが一瞬0に見えたもの（動画から直接読むと JPEG より出やすい）
        if len(dead) < min_dead and not (len(dead) >= 2 and len(block) >= min_block):
            continue
        t = rows[block[0]]["at_sec"]
        if last_death is not None and t - last_death < merge_sec:
            continue
        events.append({"at_sec": t, "type": "died", "dead_frames": len(dead)})
        last_death = rows[dead[-1]]["at_sec"]

    events.extend(skill_events(rows, started_at, ended_at, n(skill_ready_sec), n(skill_hold_sec), skill_gap_sec))
    hp_win = n(hp_window_sec)
    last_hp_drop = None
    for i in range(max(started_at, 1), ended_at + 1):
        prev, cur = rows[i - 1], rows[i]
        if prev["state"] != "in_play" or cur["state"] != "in_play":
            continue
        t = cur["at_sec"]
        window = [r["hp_ratio"] for r in rows[max(0, i - hp_win):i] if r["state"] == "in_play" and r["hp_ratio"] is not None]
        if window and cur["hp_ratio"] is not None and max(window) - cur["hp_ratio"] >= 0.3:
            if last_hp_drop is None or t - last_hp_drop >= hp_window_sec:
                events.append({"at_sec": t, "type": "hp_drop", "from": max(window), "to": cur["hp_ratio"]})
                last_hp_drop = t
    events.sort(key=lambda e: e["at_sec"])
    return events


def skill_events(rows: list[dict], start: int, end: int, ready_n: int, hold_n: int, gap_sec: float) -> list[dict]:
    events: list[dict] = []
    last: dict[str, float] = {}
    last_lit: dict[str, float] = {}
    lit_at: dict[str, float] = {}  # まだクールダウンが出ていない「光った」時刻
    cd = lambda i, slot: (rows[i].get("skill_cd") or {}).get(slot)  # noqa: E731
    for i in range(max(start, ready_n + 1), min(end, len(rows) - 1) + 1):
        cur = rows[i]
        if cur["state"] != "in_play" or not cur.get("skill_cd"):
            continue
        # キルカメラなどの数枚の途切れは許す
        if sum(rows[j]["state"] != "in_play" for j in range(i - ready_n, i + 1 + hold_n) if j < len(rows)) > 2:
            continue
        after = range(i + 1, min(i + 1 + hold_n, len(rows)))
        if len(after) < hold_n:
            continue
        t = cur["at_sec"]
        for slot, state in cur["skill_cd"].items():
            if state != "cooldown":
                continue
            # 直前は使える状態（切り替わりの途中の1枚は other になることがある）
            before = [cd(j, slot) for j in range(i - ready_n - 1, i)]
            if sum(b in ("ready", "lit") for b in before) < ready_n or "cooldown" in before:
                continue
            # クールダウンは数秒以上続くので、すぐに使える状態へ戻ったものは光や暗転による見間違い
            seen = [cd(j, slot) for j in after if cd(j, slot) is not None]
            if any(x in ("ready", "lit") for x in seen) or len(seen) < 2 or seen.count("cooldown") < 0.5 * len(seen):
                continue
            if slot in last and t - last[slot] < gap_sec:
                continue
            event = {"at_sec": t, "type": "skill_used", "slot": slot}
            if slot in lit_at and t - lit_at[slot] < 90:
                event["after_lit_sec"] = round(t - lit_at[slot], 2)
            events.append(event)
            last[slot] = t
            lit_at.pop(slot, None)
        for slot, state in cur["skill_cd"].items():
            if state != "lit":
                continue
            before = [cd(j, slot) for j in range(i - ready_n - 1, i)]
            if before.count("ready") < ready_n or "lit" in before:
                continue
            seen = [cd(j, slot) for j in after if cd(j, slot) is not None]
            if len(seen) < 2 or seen.count("lit") < 0.75 * len(seen):
                continue
            flash = any(
                other != slot and st == "lit" and cd(i - 1, other) != "lit" for other, st in cur["skill_cd"].items()
            )
            if flash or (slot in last_lit and t - last_lit[slot] < gap_sec):
                continue
            events.append({"at_sec": t, "type": "skill_lit", "slot": slot})
            last_lit[slot] = lit_at[slot] = t
    return events


def frames_of(source: Path, fps: float):
    """(ファイル名 or None, 時刻, 画像) を順に返す。"""
    if source.is_file():
        from video_frames import iter_video

        for at_sec, img in iter_video(source, fps):
            yield None, at_sec, img
        return
    report = json.loads((source / "report.json").read_text(encoding="utf-8"))
    for frame in report["frames"]:
        yield frame["file"], frame["at_sec"], cv2.imread(str(source / frame["file"]))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("source", type=Path, help="フレームのフォルダ（report.json あり）か、動画ファイル")
    parser.add_argument("--fps", type=float, default=3.0, help="動画から読むときの間隔（既定 3）")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    rows = []
    for file, at_sec, img in frames_of(args.source, args.fps):
        if img is None or img.shape[:2] != (720, 1280):
            print(f"1280x720 ではないため飛ばします: {file}", file=sys.stderr)
            continue
        row = {"file": file, "at_sec": at_sec, **read_frame(img)}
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
