"""Tab のスコアボードから、自分の E（キル）/ A（アシスト）/ D（デス）/ DMG（与ダメ）/ H（回復）/ MIT（軽減）を読む。

hud_read.py が「スコアボードが出ている」とした時刻を使い、その場面だけを動画から 1920x1080 で取り出して数字を読む
（1280x720 では数字が高さ8px ほどしかなく、6 と 8 などを読み違える）。

数字の読み方:
- 白い文字だけを取り出し（白は R・G・B のどれも明るい。黄色や紫の地は どれかが暗い）、1文字ずつに分ける
- 録画2本のスコアボードで作った見本（scoreboard_digits.json）と形を比べ、近い3つの多数決で数字を決める
- 同じ場面の複数の画面（最大3枚）で読み、欄ごとに多数決をとる
- 録画2本で片方を見本にもう片方を読む検証では、60欄中58欄が正しかった

自分の行は、味方の行のうち背景がいちばん明るい行（自分の行は明るく強調される）。
他のプレイヤーの名前は読まず、保存もしない。数字は自分の行とチーム合計だけを保存する。

hud_read の死亡の数（died）と、スコアボードの D を比べて、死亡の見落としを確かめられる。

使い方:
    python scoreboard_read.py read "D:/playchem/test_video/xxx.mp4" --hud results/xxx/hud --out results/xxx/scoreboard.json
    python scoreboard_read.py build   # labels/scoreboard_truth.json（正解の数字）から見本を作り直す
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from video_frames import grab

HERE = Path(__file__).resolve().parent
DIGITS_PATH = HERE / "scoreboard_digits.json"
TRUTH_PATH = HERE / "labels" / "scoreboard_truth.json"

SCALE = 1.5  # 1280x720 の座標 → 1920x1080
FIELDS = ["E", "A", "D", "DMG", "H", "MIT"]
COLS = [(int(a * SCALE), int(b * SCALE)) for a, b in [(475, 507), (509, 541), (542, 574), (578, 648), (640, 708), (703, 767)]]
ALLY_ROWS = [int(y * SCALE) for y in (147, 191, 235, 279, 323)]
ENEMY_ROWS = [int(y * SCALE) for y in (418, 462, 506, 550, 594)]
HALF = 18  # 行の中心から上下の幅（1920x1080）
NUM_X = (705, 1155)  # 数字の欄全体の横幅
GLYPH = (12, 16)


def glyphs_of_row(img: np.ndarray, y: int) -> list[list[np.ndarray]]:
    """1行の6欄それぞれについて、1文字ずつの形（12x16、0〜1）を返す。"""
    band = img[y - HALF:y + HALF, NUM_X[0]:NUM_X[1]].min(axis=2)
    th, _ = cv2.threshold(band, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    cells = []
    for a, b in COLS:
        mask = (img[y - HALF:y + HALF, a:b].min(axis=2) > th).astype(np.uint8)
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        # 高さの低いもの（3桁区切りのカンマ）は除く
        comps = sorted((stats[i] for i in range(1, n) if stats[i][3] >= 9), key=lambda s: s[0])
        out = []
        for x, yy, w, h, _area in comps:
            k = max(1, round(w / 10.5)) if w > 15 else 1  # 斜体で隣の数字とつながったものは等分する
            for j in range(k):
                xs, xe = x + j * w // k, x + (j + 1) * w // k
                g = mask[yy:yy + h, xs:xe].astype(np.float32)
                out.append(cv2.resize(g, GLYPH, interpolation=cv2.INTER_LINEAR))
        cells.append(out)
    return cells


def load_digits() -> list[tuple[str, np.ndarray]]:
    data = json.loads(DIGITS_PATH.read_text(encoding="utf-8"))
    return [(d, np.array(g, dtype=np.float32)) for d, shapes in data.items() for g in shapes]


def classify(samples: list[tuple[str, np.ndarray]], g: np.ndarray, k: int = 3) -> str:
    near = sorted(samples, key=lambda s: float(np.abs(s[1] - g).sum()))[:k]
    return Counter(d for d, _ in near).most_common(1)[0][0]


def read_value(samples, glyphs: list[np.ndarray]) -> int | None:
    if not glyphs:
        return None
    return int("".join(classify(samples, g) for g in glyphs))


def own_row(img: np.ndarray) -> int:
    """味方の行のうち、背景がいちばん明るい行（自分の行）の番号。"""
    bright = [float(np.median(cv2.cvtColor(img[y - HALF:y + HALF, NUM_X[0]:NUM_X[1]], cv2.COLOR_BGR2HSV)[..., 2]))
              for y in ALLY_ROWS]
    return int(np.argmax(bright))


MAX_DIGITS = {"E": 2, "A": 2, "D": 2, "DMG": 5, "H": 5, "MIT": 5}


def plausible(row: list) -> bool:
    """1行の数字としてありうるか（表示が切り替わる途中の画面では、欄が空になったり桁が増えたりする）。"""
    return all(v is not None and len(str(v)) <= MAX_DIGITS[f] for f, v in zip(FIELDS, row))


def read_board(img: np.ndarray, samples) -> dict:
    rows = [[read_value(samples, cell) for cell in glyphs_of_row(img, y)] for y in ALLY_ROWS + ENEMY_ROWS]
    return {"own_row": own_row(img), "rows": rows, "ok": sum(plausible(r) for r in rows) >= 9}


def vote(values: list):
    vals = [v for v in values if v is not None]
    return Counter(vals).most_common(1)[0][0] if vals else None


def scoreboard_runs(hud_rows: list[dict], gap_sec: float = 1.0) -> list[list[float]]:
    runs: list[list[float]] = []
    for r in hud_rows:
        if not r.get("scoreboard"):
            continue
        if runs and r["at_sec"] - runs[-1][-1] <= gap_sec:
            runs[-1].append(r["at_sec"])
        else:
            runs.append([r["at_sec"]])
    return runs


def read_video(video: Path, hud_dir: Path, per_run: int = 3) -> dict:
    samples = load_digits()
    hud_rows = [json.loads(line) for line in (hud_dir / "frames.jsonl").read_text(encoding="utf-8").splitlines() if line]
    if not any("scoreboard" in r for r in hud_rows):
        raise SystemExit("hud/frames.jsonl にスコアボードの判定がありません。hud_read.py を実行し直してください")
    events = json.loads((hud_dir / "events.json").read_text(encoding="utf-8"))
    deaths = [e["at_sec"] for e in events if e["type"] == "died"]
    boards = []
    skipped = 0
    for run in scoreboard_runs(hud_rows):
        # 出始め・消え際の画面は半透明で読めないので、3枚以上続いた場面の内側だけを読む
        inner = run[1:-1]
        if not inner:
            skipped += 1
            continue
        picks = [inner[round(i * (len(inner) - 1) / max(1, per_run - 1))] for i in range(min(per_run, len(inner)))]
        reads = []
        for t in dict.fromkeys(picks):
            img = grab(video, t, 1920, 1080)
            if img is not None:
                board = read_board(img, samples)
                if board["ok"] and plausible(board["rows"][board["own_row"]]):
                    reads.append(board)
        if not reads:
            skipped += 1
            continue
        own_idx = vote([r["own_row"] for r in reads])
        rows = [[vote([r["rows"][i][j] for r in reads]) for j in range(len(FIELDS))] for i in range(10)]
        agree = sum(
            all(r["rows"][i][j] == rows[i][j] for r in reads) for i in range(10) for j in range(len(FIELDS))
        )

        def total(sub):
            return {f: sum(v[j] or 0 for v in sub) for j, f in enumerate(FIELDS)}

        at = run[0]
        boards.append({
            "at_sec": at,
            "frames_read": len(reads),
            "own": dict(zip(FIELDS, rows[own_idx])),
            "ally_total": total(rows[:5]),
            "enemy_total": total(rows[5:]),
            "cells_agreed": f"{agree}/60",  # 読んだ画面どうしで一致した欄の数
            "hud_deaths_before": sum(d <= at for d in deaths),
        })
    # 同じ試合の中で数字は減らないので、前より小さい値は読み違いの印として残す
    for prev, cur in zip(boards, boards[1:]):
        cur["decreased"] = [f for f in FIELDS if None not in (prev["own"][f], cur["own"][f]) and cur["own"][f] < prev["own"][f]]
    result = {"video": video.name, "boards": boards, "skipped_runs": skipped, "data_source": "real"}
    end = [e for e in events if e["type"] == "match_end"]
    # 試合終了画面の直前のスコアボードを最終結果とする（試合後の画面にはスコアボードが出ない）
    before_end = [b for b in boards if not end or b["at_sec"] <= end[0]["at_sec"]]
    result["final"] = before_end[-1] if before_end else None
    result["hud_deaths_total"] = len(deaths)
    return result


def build() -> None:
    """正解の数字（labels/scoreboard_truth.json）と動画から、数字の見本を作る。"""
    truth = json.loads(TRUTH_PATH.read_text(encoding="utf-8"))
    shapes: dict[str, list] = {str(d): [] for d in range(10)}
    for item in truth["boards"]:
        img = grab(HERE / item["video"], item["at_sec"], 1920, 1080)
        if img is None:
            print(f"動画が読めません: {item['video']}", file=sys.stderr)
            continue
        for y, values in zip(ALLY_ROWS + ENEMY_ROWS, item["rows"]):
            for cell, value in zip(glyphs_of_row(img, y), values):
                text = str(value)
                if len(cell) != len(text):
                    print(f"  文字の分け方が合わない欄を飛ばします: {item['at_sec']}秒 {text}", file=sys.stderr)
                    continue
                for ch, g in zip(text, cell):
                    shapes[ch].append(np.round(g, 2).tolist())
    DIGITS_PATH.write_text(json.dumps(shapes), encoding="utf-8")
    print({d: len(v) for d, v in shapes.items()})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("read")
    r.add_argument("video", type=Path)
    r.add_argument("--hud", type=Path, required=True)
    r.add_argument("--out", type=Path, required=True)
    sub.add_parser("build")
    args = parser.parse_args()
    if args.cmd == "build":
        build()
        return 0
    result = read_video(args.video, args.hud)
    args.out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    for b in result["boards"]:
        print(f"{b['at_sec']:7.1f}秒  自分 {b['own']}  HUDで数えた死亡 {b['hud_deaths_before']}  一致 {b['cells_agreed']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
