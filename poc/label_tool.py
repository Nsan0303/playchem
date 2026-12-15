"""正解データ作成ツール。録画を見ながら、自動で出した候補に ○/× を付けたり、手動で区間を切り出してラベルを付けたりする。

2つの使い方がある。

1) prepare: 候補を作る（HUD 読み取りと前進・後退の推定をまとめて実行する）
    python label_tool.py prepare "../test_video/2026-12-15 02-51-11.mp4"
   → results/<動画名>/ に hud・movement・scene.jsonl ができる（10分の動画で数分）
   フレームは保存せず動画から直接読む。JPEG も残したいとき（VLM の stance_observe.py に使うなど）は --keep-frames

2) serve: ブラウザでラベル付け画面を開く（PC の中だけで動き、外部には何も送らない）
    python label_tool.py serve "../test_video/2026-12-15 02-51-11.mp4"
   → http://127.0.0.1:8765 が開く。ラベルは labels/<動画名>.json に自動保存される
   prepare をしていなくても、手動のラベル付けと切り抜きはできる

3) stats: これまでのラベルの数と、候補の採用率を表示する
    python label_tool.py stats

4) 候補の学習: ラベルが増えたら candidate_model.py で学習と検証をする。以後の serve は学習済みモデルで候補を選ぶ
    python candidate_model.py train

ラベルの種類（CATEGORIES）は下で定義している。増やしたいときはここに足す。
切り抜き（クリップ）は results/<動画名>/clips/ に mp4 で保存する。元動画と同じく PC の外には出さない。
"""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import re
import subprocess
import sys
import threading
import time
import webbrowser
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent

# category: (表示名, [(label, 表示名), ...], 説明)
CATEGORIES = {
    "movement": ("前進・後退", [("advance", "前進"), ("retreat", "後退"), ("hold", "その場で維持")],
                 "敵や目標に対して近づいたか離れたか。1区間2〜5秒・1つの動きだけ"),
    "position": ("立ち位置", [("front", "味方より前"), ("with_team", "味方と同じ"), ("back", "味方より後ろ"), ("alone", "孤立")],
                 "その瞬間に味方と比べてどこにいたか"),
    "target": ("行動の相手", [("heal_ally", "味方を回復・強化"), ("attack_enemy", "敵を攻撃"), ("both", "両方"), ("none", "どちらもしていない")],
               "照準やスキルを誰に向けていたか"),
    "skill": ("スキル使用", [("shift", "Shift"), ("e", "E"), ("right_click", "右クリック"), ("ult", "ULT（Q）"), ("other", "その他")],
              "スキルを使った瞬間（回数の答え合わせ用）"),
    "death": ("デスの状況", [("isolated", "孤立していた"), ("overextended", "前に出すぎた"), ("focused", "集中攻撃された"),
                           ("dive", "ダイブされた"), ("trade", "相打ち・役割を果たした"), ("other", "その他")],
              "倒されたときの状況"),
    "decision": ("判断", [("protect_ally", "味方を守る・助けに行く"), ("follow_tank", "タンクに合わせる"), ("take_objective", "目標を取りに行く"),
                        ("disengage", "戦闘を避ける"), ("regroup", "味方と合流する"), ("other", "その他")],
                 "その行動をとった理由（指標の手がかり）"),
}

TRIGGERS = [
    ("", "（なし）"), ("ally_low_hp", "味方が瀕死"), ("ally_died", "味方がデス"), ("ally_aggressive", "味方が強気に出た"),
    ("enemy_dive", "敵が詰めてきた"), ("isolated_under_fire", "孤立して攻撃された"), ("self_low_hp", "自分の体力が少ない"),
    ("objective", "目標・エリア"), ("enemy_ult", "敵のULT"), ("other", "その他"),
]

HUD_EVENT_CATEGORY = {
    "died": ("death", "other"),
    "skill_used": ("skill", "other"),
    "skill_lit": ("skill", "other"),
    "hp_drop": ("movement", ""),
}
SLOT_LABEL = {"slot1_shift": "shift", "slot2_e": "e", "slot3": "right_click", "slot4": "other"}


def stem_of(video: Path) -> str:
    return re.sub(r"[^\w\-]+", "_", video.stem).strip("_")


# ---------------------------------------------------------------- prepare


def prepare(video: Path, out: Path, fps: float, keep_frames: bool = False) -> None:
    from video_frames import write_source

    frames = out / "frames_3fps"
    hud = out / "hud"
    movement = out / "movement"
    write_source(out, video, fps)
    started = time.perf_counter()
    if keep_frames and not (frames / "report.json").exists():
        print("0/4 フレームを JPEG で保存しています（--keep-frames）…")
        frames.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-i", str(video), "-vf", f"fps={fps},scale=1280:720", "-q:v", "4",
             str(frames / "frame_%06d.jpg")],
            check=True,
        )
        files = sorted(p.name for p in frames.glob("frame_*.jpg"))
        report = {"video": str(video), "method": "fps", "params": {"fps": fps},
                  "frames": [{"file": f, "at_sec": round(i / fps, 3)} for i, f in enumerate(files)]}
        (frames / "report.json").write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    use_frames = (frames / "report.json").exists()
    print("1/4 HUD を読み取っています" + ("（保存済みのフレームから）" if use_frames else "（動画から直接）") + "…")
    subprocess.run(
        [sys.executable, str(HERE / "hud_read.py"), str(frames if use_frames else video), "--fps", str(fps), "--out", str(hud)],
        check=True,
    )
    print("2/4 前進・後退を推定しています（動画の長さの数割の時間がかかります）…")
    subprocess.run([sys.executable, str(HERE / "movement_read.py"), str(video), "--hud", str(hud), "--out", str(movement)], check=True)
    print("3/4 味方・敵の色を読み取っています…")
    from candidate_model import scene_features
    from team_colors import detect

    colors = detect(out)
    print(f"    味方={colors['ally_color']}、敵={colors['enemy_color']}" + ("" if colors["detected"] else "（読み取れず既定の色を使用）"))
    print("4/4 画面上の味方・敵の量を数えています…")
    scene_features(frames, out / "scene.jsonl")
    print(f"完了（{time.perf_counter() - started:.0f}秒）。次は: python label_tool.py serve \"{video}\"")


# ---------------------------------------------------------------- candidates


def model_candidates(results_dir: Path) -> list[dict] | None:
    """学習済みモデル（candidate_model.py train で作る）があれば、それで前進・後退の候補を出す。"""
    model_path = HERE / "results" / "model" / "candidate_model.json"
    needed = [results_dir / "hud" / "frames.jsonl", results_dir / "movement" / "motion.jsonl", results_dir / "scene.jsonl"]
    if not model_path.exists() or not all(p.exists() for p in needed):
        return None
    import numpy as np

    from candidate_model import build_windows, predict

    model = json.loads(model_path.read_text(encoding="utf-8"))
    windows = [w for w in build_windows(results_dir) if w["has_motion"] and w["features"]["play_ratio"] >= 0.5]
    if not windows:
        return []
    probs = predict(model, np.array([[w["features"][k] for k in model["features"]] for w in windows], dtype=float))
    cands: list[dict] = []
    for w, p in zip(windows, probs):
        if p < model["cutoff"]:
            continue
        label = "advance" if w["features"]["score"] > 0 else "retreat"
        last = cands[-1] if cands else None
        if last and last["label"] == label and abs(last["end"] - w["start"]) < 0.01:
            last["end"] = w["end"]
            last["score"] = round(max(last["score"], float(p)), 3)
        else:
            cands.append({"kind": "movement", "category": "movement", "label": label, "start": w["start"], "end": w["end"],
                          "score": round(float(p), 3)})
    return cands


def load_candidates(hud_dir: Path | None, movement_dir: Path | None, retreat_thr: float, advance_thr: float,
                    results_dir: Path | None = None) -> list[dict]:
    cands: list[dict] = []
    learned = model_candidates(results_dir) if results_dir else None
    if learned is not None:
        cands.extend(learned)
    elif movement_dir and (movement_dir / "windows.json").exists():
        windows = json.loads((movement_dir / "windows.json").read_text(encoding="utf-8"))
        cur = None
        for w in windows + [None]:
            label = None
            if w and w["score"] is not None:
                label = "retreat" if w["score"] < -retreat_thr else "advance" if w["score"] > advance_thr else None
            if cur and (label != cur["label"] or w is None or w["start"] > cur["end"] + 0.01):
                cands.append(cur)
                cur = None
            if label:
                if cur is None:
                    cur = {"kind": "movement", "category": "movement", "label": label, "start": w["start"], "end": w["end"],
                           "score": w["score"]}
                else:
                    cur["end"] = w["end"]
                    cur["score"] = round((cur["score"] + w["score"]) / 2, 3)
    if hud_dir and (hud_dir / "events.json").exists():
        for e in json.loads((hud_dir / "events.json").read_text(encoding="utf-8")):
            if e["type"] in ("hp_drop", "match_end"):
                continue  # 被弾はラベルとしてほとんど使われなかったので候補には出さない（候補を絞る特徴量としてだけ使う）
            cat, label = HUD_EVENT_CATEGORY.get(e["type"], ("other", ""))
            if e["type"] in ("skill_used", "skill_lit"):
                label = SLOT_LABEL.get(e.get("slot", ""), "other")
            t = e["at_sec"]
            start, end = (t - 3, t + 1) if e["type"] in ("died", "hp_drop") else (t - 0.5, t + 0.5)
            cands.append({"kind": e["type"], "category": cat, "label": label, "start": round(max(0, start), 2),
                          "end": round(end, 2), "score": None, "detail": e.get("slot")})
    for c in cands:
        c["id"] = f"{c['kind']}-{c['label'] or 'x'}-{c['start']:.2f}"
    cands.sort(key=lambda c: c["start"])
    return cands


# ---------------------------------------------------------------- labels file


def load_labels(path: Path, video: Path) -> dict:
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
    else:
        data = {"video": video.name, "labeled_by": "player (本人)", "segments": []}
    data.setdefault("schema", 2)
    data.setdefault("candidate_reviews", {})
    for i, s in enumerate(data["segments"]):
        # 旧形式（前進・後退だけのファイル）との互換
        s.setdefault("category", "movement")
        s.setdefault("id", f"seg-{i + 1:04d}")
        s.setdefault("source", "manual")
    data["segments"] = merge_duplicates(data["segments"])
    return data


def merge_duplicates(segments: list[dict]) -> list[dict]:
    """同じ区間・同じラベルの重複を1つにまとめる。きっかけと理由は空でないものを残し、理由が複数あればつなげる。"""
    merged: dict[tuple, dict] = {}
    for s in segments:
        key = (round(s["start"], 2), round(s["end"], 2), s["category"], s["label"])
        if key not in merged:
            merged[key] = dict(s)
            continue
        m = merged[key]
        for field in ("trigger", "candidate_id", "clip"):
            if not m.get(field) and s.get(field):
                m[field] = s[field]
        if s.get("candidate_id"):
            m["source"] = "candidate"
        reasons = [r for r in (m.get("reason"), s.get("reason")) if r]
        if reasons:
            m["reason"] = " / ".join(dict.fromkeys(" / ".join(reasons).split(" / ")))
    return list(merged.values())


def save_labels(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    data["updated_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, path)


# ---------------------------------------------------------------- server


class App:
    def __init__(self, video: Path, labels_path: Path, clips_dir: Path, candidates: list[dict]):
        self.video = video
        self.labels_path = labels_path
        self.clips_dir = clips_dir
        self.candidates = candidates
        self.lock = threading.Lock()
        self.labels = load_labels(labels_path, video)


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # 動画の分割読み込みでログが埋まるので出さない
            pass

        def send_json(self, obj, status=HTTPStatus.OK):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                body = PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/api/state":
                with app.lock:
                    self.send_json({
                        "video": app.video.name,
                        "categories": {k: {"name": v[0], "labels": v[1], "help": v[2]} for k, v in CATEGORIES.items()},
                        "triggers": TRIGGERS,
                        "candidates": app.candidates,
                        "labels": app.labels,
                        "labels_path": str(app.labels_path),
                    })
            elif self.path.startswith("/video"):
                self.send_video()
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

        def send_video(self):
            # ブラウザで早送り・巻き戻しできるよう、Range（部分読み込み）に対応する
            size = app.video.stat().st_size
            ctype = mimetypes.guess_type(app.video.name)[0] or "video/mp4"
            rng = self.headers.get("Range")
            start, end = 0, size - 1
            if rng:
                m = re.match(r"bytes=(\d*)-(\d*)", rng)
                if m:
                    if m.group(1):
                        start = int(m.group(1))
                        if m.group(2):
                            end = min(int(m.group(2)), size - 1)
                    elif m.group(2):
                        start = max(0, size - int(m.group(2)))
                self.send_response(HTTPStatus.PARTIAL_CONTENT)
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            else:
                self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", ctype)
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            self.end_headers()
            try:
                with app.video.open("rb") as f:
                    f.seek(start)
                    left = end - start + 1
                    while left > 0:
                        chunk = f.read(min(1 << 20, left))
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        left -= len(chunk)
            except ConnectionError:
                pass  # 再生位置を変えるとブラウザが途中で切る（Windows では ConnectionAbortedError になる）

        def read_body(self):
            n = int(self.headers.get("Content-Length", "0"))
            return json.loads(self.rfile.read(n).decode("utf-8") or "{}")

        def do_POST(self):
            if self.path == "/api/labels":
                data = self.read_body()
                with app.lock:
                    app.labels["segments"] = data.get("segments", [])
                    app.labels["candidate_reviews"] = data.get("candidate_reviews", {})
                    save_labels(app.labels_path, app.labels)
                self.send_json({"ok": True, "saved_at": app.labels["updated_at"]})
            elif self.path == "/api/clip":
                d = self.read_body()
                start, end = float(d["start"]), float(d["end"])
                if end <= start:
                    self.send_json({"ok": False, "error": "終わりが始まりより前です"}, HTTPStatus.BAD_REQUEST)
                    return
                name = re.sub(r"[^\w\-]+", "_", d.get("name") or "clip")
                app.clips_dir.mkdir(parents=True, exist_ok=True)
                out = app.clips_dir / f"{name}_{start:08.2f}-{end:08.2f}.mp4"
                # 区間の端を正確に切るため再エンコードする（短い区間なので数秒で終わる）
                r = subprocess.run(
                    ["ffmpeg", "-v", "error", "-y", "-ss", f"{start:.3f}", "-i", str(app.video), "-t", f"{end - start:.3f}",
                     "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-c:a", "aac", str(out)],
                    capture_output=True, text=True,
                )
                if r.returncode != 0:
                    self.send_json({"ok": False, "error": r.stderr[-500:]}, HTTPStatus.INTERNAL_SERVER_ERROR)
                else:
                    self.send_json({"ok": True, "path": str(out)})
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

    return Handler


class QuietServer(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        # ブラウザが動画の読み込みを途中でやめたときの切断はエラーではないので表示しない
        if isinstance(sys.exc_info()[1], ConnectionError):
            return
        super().handle_error(request, client_address)


def serve(args) -> None:
    video = args.video.resolve()
    stem = stem_of(video)
    results = HERE / "results" / stem
    hud = args.hud or (results / "hud")
    movement = args.movement or (results / "movement")
    labels_path = args.labels or (HERE / "labels" / f"{stem}.json")
    cands = load_candidates(hud if hud.exists() else None, movement if movement.exists() else None,
                            args.retreat_threshold, args.advance_threshold, results_dir=results)
    learned = any(c["kind"] == "movement" for c in cands) and (HERE / "results" / "model" / "candidate_model.json").exists()
    print("前進・後退の候補: " + ("学習済みモデルで選んでいます（数字は○になりそうな確率）" if learned else "ルール（動きのスコアのしきい値）で選んでいます"))
    app = App(video, labels_path, results / "clips", cands)
    server = QuietServer(("127.0.0.1", args.port), make_handler(app))
    url = f"http://127.0.0.1:{args.port}/"
    print(f"候補 {len(cands)} 件。ラベルの保存先: {labels_path}")
    print(f"{url} を開いています（終了は Ctrl+C）")
    if not args.no_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


def stats(paths: list[Path]) -> None:
    """ラベルの集計と、自動の候補がどれだけ採用されたか（候補の当たり率）を表示する。"""
    total: dict[str, int] = {}
    reviewed: dict[str, list[int]] = {}
    for path in paths:
        if "segments" not in json.loads(path.read_text(encoding="utf-8")):
            continue  # 場面ラベルなど別形式のファイル
        data = load_labels(path, Path(path.stem))
        segs = data["segments"]
        print(f"{path.name}: {len(segs)} 区間")
        for s in segs:
            k = f"{s['category']}:{s['label']}"
            total[k] = total.get(k, 0) + 1
        for cid, r in data["candidate_reviews"].items():
            kind = cid.rsplit("-", 1)[0]
            acc = reviewed.setdefault(kind, [0, 0])
            acc[0 if r["status"] == "accepted" else 1] += 1
    print("\nラベルの数:")
    for k, n in sorted(total.items(), key=lambda x: -x[1]):
        print(f"  {k:28s} {n}")
    print("\n候補の採用率（○ / 確認した数）:")
    for k, (a, r) in sorted(reviewed.items()):
        print(f"  {k:28s} {a}/{a + r} ({a / (a + r):.0%})")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare", help="候補を作る")
    p.add_argument("video", type=Path)
    p.add_argument("--fps", type=float, default=3.0)
    p.add_argument("--keep-frames", action="store_true", help="フレームを JPEG でも保存する（10分で約160MB）")
    s = sub.add_parser("serve", help="ラベル付け画面を開く")
    s.add_argument("video", type=Path)
    s.add_argument("--hud", type=Path, help="hud_read.py の出力（既定: results/<動画名>/hud）")
    s.add_argument("--movement", type=Path, help="movement_read.py の出力（既定: results/<動画名>/movement）")
    s.add_argument("--labels", type=Path, help="ラベルの保存先（既定: labels/<動画名>.json）")
    s.add_argument("--retreat-threshold", type=float, default=0.05)
    s.add_argument("--advance-threshold", type=float, default=0.1)
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--no-browser", action="store_true")
    st = sub.add_parser("stats", help="ラベルの数と候補の採用率を表示する")
    st.add_argument("labels", type=Path, nargs="*", help="ラベルファイル（省略時は labels/*.json すべて）")
    args = parser.parse_args()
    if args.cmd == "stats":
        stats(args.labels or sorted((HERE / "labels").glob("*.json")))
        return 0
    if not args.video.exists():
        print(f"動画が見つかりません: {args.video}", file=sys.stderr)
        return 1
    if args.cmd == "prepare":
        prepare(args.video, HERE / "results" / stem_of(args.video), args.fps, args.keep_frames)
    else:
        serve(args)
    return 0


PAGE = r"""<!doctype html>
<html lang="ja"><head><meta charset="utf-8"><title>正解データ作成</title>
<style>
:root{--bg:#16181d;--panel:#1f232b;--line:#333a46;--text:#e6e8ec;--muted:#9aa3b2;--acc:#f5c542;--ret:#4ea3ff;--adv:#ff6b6b;--ok:#4cc38a;--ng:#777}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:14px/1.5 system-ui,"Segoe UI","Yu Gothic UI",sans-serif}
#wrap{display:grid;grid-template-columns:minmax(0,1fr) 420px;gap:12px;padding:12px;height:100vh}
#left{display:flex;flex-direction:column;gap:8px;min-width:0}
video{width:100%;max-height:62vh;background:#000;border-radius:6px}
#bar{position:relative;height:34px;background:var(--panel);border-radius:6px;cursor:pointer;overflow:hidden}
#bar .m{position:absolute;top:0;height:50%}#bar .s{position:absolute;bottom:0;height:50%;opacity:.85}
#bar .ph{position:absolute;top:0;bottom:0;width:2px;background:#fff}#bar .io{position:absolute;top:0;bottom:0;background:rgba(245,197,66,.25)}
.row{display:flex;gap:8px;align-items:center;flex-wrap:wrap}
button{background:#2b313c;color:var(--text);border:1px solid var(--line);border-radius:5px;padding:5px 10px;cursor:pointer;font:inherit}
button:hover{border-color:var(--acc)}button.on{background:var(--acc);color:#111;border-color:var(--acc)}
select,input[type=text]{background:#2b313c;color:var(--text);border:1px solid var(--line);border-radius:5px;padding:5px;font:inherit}
input[type=text]{flex:1;min-width:200px}
#form{background:var(--panel);border-radius:6px;padding:10px;display:flex;flex-direction:column;gap:8px}
#time{font-variant-numeric:tabular-nums;font-size:16px}
.muted{color:var(--muted);font-size:12px}
#right{display:flex;flex-direction:column;min-height:0;background:var(--panel);border-radius:6px}
#tabs{display:flex;border-bottom:1px solid var(--line)}#tabs button{flex:1;border:0;border-radius:0;background:none}#tabs button.on{color:var(--acc);border-bottom:2px solid var(--acc)}
#filters{padding:6px 8px;border-bottom:1px solid var(--line)}
#list{overflow:auto;flex:1}
.item{padding:6px 10px;border-bottom:1px solid var(--line);cursor:pointer;display:flex;gap:8px;align-items:center}
.item:hover{background:#262b34}.item.cur{outline:1px solid var(--acc);outline-offset:-1px}
.item .t{font-variant-numeric:tabular-nums;width:110px}.item .l{flex:1}
.item.accepted{opacity:.55}.item.rejected{opacity:.35;text-decoration:line-through}
.tag{font-size:12px;padding:1px 6px;border-radius:10px;background:#333a46}
#status{font-size:12px;color:var(--muted)}
kbd{background:#2b313c;border:1px solid var(--line);border-radius:3px;padding:0 4px;font-size:11px}
</style></head><body>
<div id="wrap">
 <div id="left">
  <video id="v" src="/video" controls preload="auto"></video>
  <div id="bar"></div>
  <div class="row"><span id="time">0:00.0</span>
   <button id="bIn" title="[ キー">開始 [ </button><span id="inT">-</span>
   <button id="bOut" title="] キー">終了 ]</button><span id="outT">-</span>
   <button id="bPlaySel" title="P キー">区間を再生 P</button>
   <span class="muted">速度</span><select id="rate"><option>0.5</option><option>0.75</option><option selected>1</option><option>1.5</option><option>2</option></select>
  </div>
  <div id="form">
   <div class="row" id="cats"></div>
   <div class="row" id="labs"></div>
   <div class="muted" id="catHelp"></div>
   <div class="row"><span class="muted">きっかけ</span><select id="trig"></select>
    <input type="text" id="reason" placeholder="そのときの考え・理由（任意）"></div>
   <div class="row"><button id="bAdd" class="on">保存 Enter</button><button id="bCancel">取り消し Esc</button>
    <label><input type="checkbox" id="clip"> 切り抜きも保存</label><span id="editing" class="muted"></span></div>
  </div>
  <div class="muted">
   <kbd>Space</kbd>再生/停止 <kbd>←</kbd><kbd>→</kbd>1秒 <kbd>Shift</kbd>+矢印 5秒 <kbd>,</kbd><kbd>.</kbd>1コマ
   <kbd>[</kbd><kbd>]</kbd>開始/終了 <kbd>1</kbd>〜<kbd>6</kbd>ラベル <kbd>Enter</kbd>保存
   ／候補: <kbd>J</kbd><kbd>K</kbd>次/前 <kbd>Y</kbd>○（フォームに読み込み）<kbd>N</kbd>×
  </div>
  <div id="status"></div>
 </div>
 <div id="right">
  <div id="tabs"><button data-t="cand" class="on">候補</button><button data-t="seg">ラベル済み</button></div>
  <div id="filters" class="row"></div>
  <div id="list"></div>
 </div>
</div>
<script>
const $=s=>document.querySelector(s), v=$('#v');
let S=null, tab='cand', filt='movement', cat='movement', lab=null, inT=null, outT=null, editId=null, candId=null, curIdx=-1;
const fmt=t=>{if(t==null||isNaN(t))return'-';const m=Math.floor(t/60),s=(t%60);return m+':'+(s<10?'0':'')+s.toFixed(1)};
const labName=(c,l)=>{const C=S.categories[c];if(!C)return l;const x=C.labels.find(a=>a[0]==l);return x?x[1]:(l||'未選択')};
async function load(){S=await (await fetch('/api/state')).json();
 document.title='正解データ作成 - '+S.video;
 $('#trig').innerHTML=S.triggers.map(([k,n])=>`<option value="${k}">${n}</option>`).join('');
 $('#cats').innerHTML=Object.entries(S.categories).map(([k,c])=>`<button data-c="${k}">${c.name}</button>`).join('');
 $('#cats').onclick=e=>{if(e.target.dataset.c)setCat(e.target.dataset.c)};
 setCat('movement');renderFilters();render();status('ラベルの保存先: '+S.labels_path)}
function setCat(c,l=null){cat=c;lab=l;document.querySelectorAll('#cats button').forEach(b=>b.classList.toggle('on',b.dataset.c==c));
 const C=S.categories[c];$('#catHelp').textContent=C.help;
 $('#labs').innerHTML=C.labels.map(([k,n],i)=>`<button data-l="${k}">${i+1}. ${n}</button>`).join('');
 $('#labs').onclick=e=>{const b=e.target.closest('button');if(b)setLab(b.dataset.l)};setLab(l)}
function setLab(l){lab=l;document.querySelectorAll('#labs button').forEach(b=>b.classList.toggle('on',b.dataset.l==l))}
function setIn(t){inT=+t.toFixed(2);$('#inT').textContent=fmt(inT);drawBar()}
function setOut(t){outT=+t.toFixed(2);$('#outT').textContent=fmt(outT);drawBar()}
function status(m){$('#status').textContent=m}
function cands(){return S.candidates.filter(c=>filt=='all'||c.category==filt||(filt=='retreat'&&c.label=='retreat'))}
function renderFilters(){const kinds=[['movement','前進・後退'],['retreat','後退のみ'],['death','デス'],['skill','スキル'],['all','すべて']];
 $('#filters').innerHTML=tab=='cand'?kinds.map(([k,n])=>`<button data-f="${k}" class="${k==filt?'on':''}">${n}</button>`).join('')+`<span class="muted" id="cnt"></span>`:`<span class="muted">${S.labels.segments.length} 件</span>`;
 $('#filters').onclick=e=>{if(e.target.dataset.f){filt=e.target.dataset.f;curIdx=-1;renderFilters();render()}}}
function render(){const R=S.labels.candidate_reviews;let h='';
 if(tab=='cand'){const cs=cands();const done=cs.filter(c=>R[c.id]).length;const cnt=$('#cnt');if(cnt)cnt.textContent=`確認 ${done}/${cs.length}`;
  h=cs.map((c,i)=>{const st=R[c.id]?.status||'';return `<div class="item ${st} ${i==curIdx?'cur':''}" data-i="${i}"><span class="t">${fmt(c.start)}〜${fmt(c.end)}</span>
   <span class="l">${S.categories[c.category]?.name||c.kind}：${labName(c.category,c.label)}${c.kind==='skill_lit'?'（枠が黄色に光った）':c.kind==='skill_used'?'（数字が出た）':''}${c.score!=null?` <span class="muted">(${c.score})</span>`:''}</span>
   <span class="tag">${st=='accepted'?'○':st=='rejected'?'×':'未'}</span>
   <button data-a="y">○</button><button data-a="n">×</button></div>`}).join('')}
 else{h=[...S.labels.segments].sort((a,b)=>a.start-b.start).map(s=>`<div class="item" data-id="${s.id}"><span class="t">${fmt(s.start)}〜${fmt(s.end)}</span>
   <span class="l">${S.categories[s.category]?.name||s.category}：${labName(s.category,s.label)}${s.reason?`<div class="muted">${esc(s.reason)}</div>`:''}</span>
   ${s.clip?'<span class="tag">切抜</span>':''}<button data-a="e">編集</button><button data-a="d">削除</button></div>`).join('')}
 $('#list').innerHTML=h||'<div class="item muted">ありません（prepare を実行すると候補が出ます）</div>';drawBar()}
const esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
$('#list').onclick=e=>{const it=e.target.closest('.item');if(!it)return;const a=e.target.dataset.a;
 if(tab=='cand'){const i=+it.dataset.i;curIdx=i;const c=cands()[i];if(a=='y')acceptCand(c);else if(a=='n')rejectCand(c);else playRange(c.start-1,c.end+1);render()}
 else{const s=S.labels.segments.find(x=>x.id==it.dataset.id);if(a=='d'){if(confirm('削除しますか？')){S.labels.segments=S.labels.segments.filter(x=>x!==s);
   if(s.candidate_id)delete S.labels.candidate_reviews[s.candidate_id];save();render()}}else if(a=='e')editSeg(s);else playRange(s.start,s.end)}};
document.querySelectorAll('#tabs button').forEach(b=>b.onclick=()=>{tab=b.dataset.t;document.querySelectorAll('#tabs button').forEach(x=>x.classList.toggle('on',x==b));renderFilters();render()});
let stopAt=null;function playRange(a,b){v.currentTime=Math.max(0,a);stopAt=b;v.play()}
v.ontimeupdate=()=>{$('#time').textContent=fmt(v.currentTime)+' / '+fmt(v.duration);if(stopAt!=null&&v.currentTime>=stopAt){v.pause();stopAt=null}drawPh()};
function acceptCand(c){candId=c.id;editId=null;setIn(c.start);setOut(c.end);setCat(c.category,c.label||null);$('#trig').value='';$('#reason').value='';
 $('#editing').textContent='候補を読み込みました。区間とラベルを確かめて保存してください';playRange(c.start-1,c.end+1)}
function rejectCand(c){S.labels.candidate_reviews[c.id]={status:'rejected',at:new Date().toISOString()};save();nextCand()}
function editSeg(s){editId=s.id;candId=s.candidate_id||null;setIn(s.start);setOut(s.end);setCat(s.category,s.label);$('#trig').value=s.trigger||'';$('#reason').value=s.reason||'';
 $('#editing').textContent='編集中: '+fmt(s.start);playRange(s.start,s.end)}
function cancel(){editId=null;candId=null;$('#editing').textContent='';$('#reason').value='';$('#trig').value=''}
function clearRange(){inT=null;outT=null;$('#inT').textContent='-';$('#outT').textContent='-';setLab(null);drawBar()}
async function add(){if(inT==null||outT==null||outT<=inT){status('開始と終了を設定してください（[ と ] キー）');return}
 if(!lab){status('ラベルを選んでください（1〜6 キー）');return}
 const seg={id:editId||('seg-'+Date.now()),start:inT,end:outT,category:cat,label:lab,trigger:$('#trig').value||undefined,reason:$('#reason').value||undefined,
  source:candId?'candidate':'manual',candidate_id:candId||undefined};
 const old=S.labels.segments.find(x=>x.id==editId);if(old&&old.clip)seg.clip=old.clip;
 if($('#clip').checked){status('切り抜き中…');const r=await (await fetch('/api/clip',{method:'POST',body:JSON.stringify({start:inT,end:outT,name:cat+'_'+lab})})).json();
  if(r.ok)seg.clip=r.path;else{status('切り抜き失敗: '+r.error);return}}
 const dup=S.labels.segments.find(x=>x.id!=seg.id&&x.start==seg.start&&x.end==seg.end&&x.category==seg.category&&x.label==seg.label);
 if(dup&&!confirm('同じ区間・同じラベルがすでにあります。追加しますか？'))return;
 S.labels.segments=S.labels.segments.filter(x=>x.id!=seg.id);S.labels.segments.push(seg);
 if(candId)S.labels.candidate_reviews[candId]={status:'accepted',at:new Date().toISOString()};
 const wasCand=!!candId;cancel();clearRange();await save();render();if(wasCand&&tab=='cand')nextCand()}
async function save(){const r=await (await fetch('/api/labels',{method:'POST',body:JSON.stringify({segments:S.labels.segments,candidate_reviews:S.labels.candidate_reviews})})).json();
 status(r.ok?'保存しました '+new Date().toLocaleTimeString():'保存に失敗しました')}
function nextCand(d=1){const cs=cands();if(!cs.length)return;curIdx=Math.min(cs.length-1,Math.max(0,curIdx+d));const c=cs[curIdx];playRange(c.start-1,c.end+1);render();
 const el=document.querySelector(`.item[data-i="${curIdx}"]`);el&&el.scrollIntoView({block:'nearest'})}
function drawBar(){const d=v.duration;if(!d||!S)return;const R=S.labels.candidate_reviews;let h='';
 for(const c of S.candidates)if(c.category=='movement'&&c.label){h+=`<div class="m" style="left:${c.start/d*100}%;width:${Math.max(.15,(c.end-c.start)/d*100)}%;background:${c.label=='retreat'?'var(--ret)':'var(--adv)'};opacity:${R[c.id]?.status=='rejected'?.2:.6}"></div>`}
 for(const s of S.labels.segments)h+=`<div class="s" style="left:${s.start/d*100}%;width:${Math.max(.15,(s.end-s.start)/d*100)}%;background:${s.label=='retreat'?'var(--ret)':s.label=='advance'?'var(--adv)':'var(--ok)'}"></div>`;
 if(inT!=null&&outT!=null&&outT>inT)h+=`<div class="io" style="left:${inT/d*100}%;width:${(outT-inT)/d*100}%"></div>`;
 $('#bar').innerHTML=h+'<div class="ph" id="ph"></div>';drawPh()}
function drawPh(){const p=$('#ph');if(p&&v.duration)p.style.left=(v.currentTime/v.duration*100)+'%'}
v.onloadedmetadata=drawBar;
$('#bar').onclick=e=>{const r=e.currentTarget.getBoundingClientRect();v.currentTime=(e.clientX-r.left)/r.width*v.duration};
$('#bIn').onclick=()=>setIn(v.currentTime);$('#bOut').onclick=()=>setOut(v.currentTime);$('#bPlaySel').onclick=()=>inT!=null&&outT!=null&&playRange(inT,outT);
$('#bAdd').onclick=add;$('#bCancel').onclick=cancel;$('#rate').onchange=e=>v.playbackRate=+e.target.value;
document.addEventListener('keydown',e=>{if(e.target.tagName=='INPUT'&&e.target.type=='text'){if(e.key=='Enter'){e.preventDefault();add()}else if(e.key=='Escape')e.target.blur();return}
 if(e.target.tagName=='SELECT')return;const k=e.key;
 if(k==' '){e.preventDefault();v.paused?v.play():v.pause()}
 else if(k=='ArrowLeft'||k=='ArrowRight'){e.preventDefault();v.currentTime+=(k=='ArrowLeft'?-1:1)*(e.shiftKey?5:1)}
 else if(k==','||k=='.'){v.pause();v.currentTime+=(k==','?-1:1)/30}
 else if(k=='['){setIn(v.currentTime)}else if(k==']'){setOut(v.currentTime)}
 else if(k=='p'||k=='P'){inT!=null&&outT!=null&&playRange(inT,outT)}
 else if(/^[1-9]$/.test(k)){const L=S.categories[cat].labels[+k-1];L&&setLab(L[0])}
 else if(k=='Enter'){e.preventDefault();add()}else if(k=='Escape'){cancel()}
 else if(k=='j'||k=='J'){nextCand(1)}else if(k=='k'||k=='K'){nextCand(-1)}
 else if((k=='y'||k=='Y')&&tab=='cand'){const c=cands()[curIdx];c&&acceptCand(c)}
 else if((k=='n'||k=='N')&&tab=='cand'){const c=cands()[curIdx];c&&rejectCand(c)}});
load();
</script></body></html>
"""

if __name__ == "__main__":
    sys.exit(main())
