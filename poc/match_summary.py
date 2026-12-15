"""1試合の録画から読み取った事実を、行動の観測値（observations）としてまとめる。

ここで出すのは「何回倒されたか」「回復量はチームの何割か」のような観測値だけで、
「勝利志向が高い」のような指標スコアは出さない（観測値と指標の対応はまだ仮説で、検証していないため）。

観測値ごとに、どれくらい確かめたかを reliability に書く。
- verified: 本人のラベルやスコアボードと突き合わせて合っていた
- partial:  一部だけ確かめた、または見逃しがあると分かっている
- unverified: 確かめていない（参考値）

入力（results/<動画名>/ にあるもの）:
    hud/frames.jsonl, hud/events.json（hud_read.py）、scoreboard.json（scoreboard_read.py、なくてもよい）、
    movement/windows.json（movement_read.py、なくてもよい）、team_colors.json（team_colors.py）

使い方:
    python match_summary.py results/2026-12-15_03-07-21            # results/<動画名>/match_summary.json を作る
    python match_summary.py results/2026-12-15_*                   # 複数まとめて、一覧を表示する
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

SLOT_NAMES = {"slot1_shift": "Shift", "slot2_e": "E", "slot3": "右クリック", "slot4": "右端"}


def hue_distance(a: float, b: float) -> float:
    d = abs(a - b) % 180
    return min(d, 180 - d)


def obs(value, unit: str, reliability: str, source: str, note: str | None = None) -> dict:
    o = {"value": value, "unit": unit, "reliability": reliability, "source": source}
    if note:
        o["note"] = note
    return o


def per10(count: float, minutes: float) -> float | None:
    return round(count / minutes * 10, 2) if minutes > 0 else None


def summarize(results_dir: Path) -> dict:
    rows = [json.loads(line) for line in (results_dir / "hud" / "frames.jsonl").read_text(encoding="utf-8").splitlines() if line]
    events = json.loads((results_dir / "hud" / "events.json").read_text(encoding="utf-8"))
    colors_path = results_dir / "team_colors.json"
    colors = json.loads(colors_path.read_text(encoding="utf-8")) if colors_path.exists() else None
    board_path = results_dir / "scoreboard.json"
    board = json.loads(board_path.read_text(encoding="utf-8")) if board_path.exists() else None
    win_path = results_dir / "movement" / "windows.json"
    windows = json.loads(win_path.read_text(encoding="utf-8")) if win_path.exists() else None

    end = next((e for e in events if e["type"] == "match_end"), None)
    end_sec = end["at_sec"] if end else rows[-1]["at_sec"]
    play = [r for r in rows if r["state"] == "in_play" and r["at_sec"] <= end_sec]
    dt = (rows[-1]["at_sec"] - rows[0]["at_sec"]) / max(1, len(rows) - 1)
    start_sec = play[0]["at_sec"] if play else 0.0
    match_min = (end_sec - start_sec) / 60
    alive_min = len(play) * dt / 60

    o: dict[str, dict] = {}
    o["match_minutes"] = obs(round(match_min, 2), "分", "partial", "hud_read",
                             "最初に操作できた時刻から試合終了画面まで。開始前の待ち時間は含まない")
    o["alive_ratio"] = obs(round(alive_min / match_min, 3) if match_min else None, "割合", "partial", "hud_read",
                           "操作できた時間の割合。倒されている時間・キルカメラ・スコアボード表示中は含まない")

    if end and colors:
        hue = end["text_hue"]
        result = "defeat" if hue_distance(hue, colors["enemy_hue"]) < hue_distance(hue, colors["ally_hue"]) else "victory"
        o["result"] = obs(result, "", "partial", "hud_read", "終了画面の文字の色が敵の色に近ければ負け。2本で確認")

    deaths = [e["at_sec"] for e in events if e["type"] == "died"]
    o["deaths"] = obs(len(deaths), "回", "verified", "hud_read", "2本ともスコアボードの D と一致")
    o["deaths_per_10min"] = obs(per10(len(deaths), match_min), "回/10分", "verified", "hud_read")
    lives = [b - a for a, b in zip([start_sec] + deaths, deaths + [end_sec])]
    o["mean_life_sec"] = obs(round(sum(lives) / len(lives), 1) if lives else None, "秒", "partial", "hud_read",
                             "倒されてから次に倒されるまで（リスポーン待ちを含む）の平均")
    early = [d for d in deaths if d - start_sec < 60]
    o["deaths_in_first_minute"] = obs(len(early), "回", "partial", "hud_read")

    for slot, name in SLOT_NAMES.items():
        used = [e for e in events if e["type"] == "skill_used" and e["slot"] == slot]
        lit = [e for e in events if e["type"] == "skill_lit" and e["slot"] == slot]
        if used or lit:
            o[f"skill_{slot}_cooldowns_per_min"] = obs(
                round(len(used) / alive_min, 2) if alive_min else None, "回/分（生存中）", "partial", "hud_read",
                f"{name} の枠にクールダウンの数字が出た回数。誤検出は目視で0件、見逃しは少しある",
            )
            if lit:
                o[f"skill_{slot}_lit_per_min"] = obs(
                    round(len(lit) / alive_min, 2) if alive_min else None, "回/分（生存中）", "partial", "hud_read",
                    f"{name} の枠が黄色に光った（効果中になった）回数",
                )

    hp_drops = [e for e in events if e["type"] == "hp_drop"]
    o["big_hp_drops_per_10min"] = obs(per10(len(hp_drops), match_min), "回/10分", "unverified", "hud_read",
                                      "2秒以内に体力が3割以上減った回数")

    final = board.get("final") if board else None
    if final:
        own, ally = final["own"], final["ally_total"]
        mins = max(match_min, 1e-6)
        o["scoreboard_at_sec"] = obs(final["at_sec"], "秒", "verified", "scoreboard_read",
                                     "最後に Tab を押した時点の値。終了直前に押していないと試合全体の値より小さい")
        for f, key in (("E", "elims"), ("A", "assists"), ("D", "deaths_scoreboard"), ("DMG", "damage"), ("H", "healing"), ("MIT", "mitigated")):
            o[f"{key}_per_10min"] = obs(per10(own[f], mins) if own[f] is not None else None, "/10分", "verified", "scoreboard_read")
        for f, key in (("DMG", "damage_share"), ("H", "healing_share"), ("A", "assist_share"), ("E", "elim_share")):
            if own[f] is not None and ally[f]:
                o[key] = obs(round(own[f] / ally[f], 3), "チーム内の割合", "verified", "scoreboard_read")
        if own["D"] is not None:
            o["deaths_check"] = obs(own["D"] == sum(d <= final["at_sec"] for d in deaths), "", "verified", "scoreboard_read",
                                    "スコアボードの D と HUD で数えた死亡数が一致したか")

    if windows:
        judged = [w for w in windows if w["label"] in ("advance", "retreat")]
        if judged:
            o["retreat_share"] = obs(round(sum(w["label"] == "retreat" for w in judged) / len(judged), 3), "割合", "unverified",
                                     "movement_read", "画面の動きから推定した後退の割合。本人ラベルとの一致は12区間中5で、指標には使わない")

    return {"video_results": results_dir.name, "observations": o, "data_source": "real"}


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 1
    summaries = []
    for arg in sys.argv[1:]:
        d = Path(arg)
        if not (d / "hud" / "events.json").exists():
            continue
        s = summarize(d)
        (d / "match_summary.json").write_text(json.dumps(s, ensure_ascii=False, indent=1), encoding="utf-8")
        summaries.append(s)
    keys = list(dict.fromkeys(k for s in summaries for k in s["observations"]))
    print("観測値".ljust(36) + "".join(s["video_results"][-8:].rjust(12) for s in summaries) + "  確かさ")
    for k in keys:
        vals = [s["observations"].get(k, {}).get("value") for s in summaries]
        rel = next(s["observations"][k]["reliability"] for s in summaries if k in s["observations"])
        print(k.ljust(36) + "".join(str(v).rjust(12) for v in vals) + f"  {rel}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
