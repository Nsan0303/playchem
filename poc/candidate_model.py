"""前進・後退の候補を、本人のラベルから学習して絞り込む。学習と検証を毎回同時に行う。

考え方:
- 動画を3秒ごとの区間（window）に分け、区間ごとに特徴量を作る
  （動きの向きと大きさ、視点の回転、体力の減り方、デス直前か、スキル使用、画面上の敵・味方の色の量など。色は録画ごとに自動判定）
- 本人が前進・後退のラベルを付けた区間を「候補に出すべき」（1）、
  候補を確認した動画で、ラベルが付いていない区間を「出さなくてよい」（0）として、ロジスティック回帰で学習する
- 向き（前進か後退か）は動きの推定（movement_read.py）の符号をそのまま使い、正解率だけ別に測る

検証:
- 学習に使っていないデータで測る。動画が3本以上あれば「1本を除いて学習し、除いた1本で測る」を全動画で繰り返す。
  それより少なければ、動画を2分ごとのブロックに分けて同じことをする
- 比べる相手は今のルール（動きのスコアのしきい値だけで候補を出す）。同じ数の候補を出したときに、何件が本人の○と重なるかを見る

使い方:
    python candidate_model.py train            # labels/*.json を全部使って検証し、モデルを保存する
    python candidate_model.py train --report results/model/report.json

必要なもの（動画ごと、label_tool.py prepare で作られる）:
    results/<動画名>/hud/frames.jsonl, hud/events.json, movement/motion.jsonl, scene.jsonl（なければ frames_3fps/ か source.json の動画から作る）
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODEL_PATH = HERE / "results" / "model" / "candidate_model.json"
WINDOW_SEC = 3.0

FEATURES = [
    "score", "abs_score", "forward_mean_abs", "forward_std", "yaw_abs", "pairs",
    "hp_min", "hp_drop", "dies_soon", "skills", "enemy_px", "enemy_change", "ally_px", "play_ratio",
]


def stem_of(name: str) -> str:
    return re.sub(r"[^\w\-]+", "_", Path(name).stem).strip("_")


# ---------------------------------------------------------------- 特徴量


def scene_features(frames_dir: Path, cache: Path) -> dict[float, dict]:
    """source.json の動画（なければ 3FPS で保存したフレーム）から、画面上の敵・味方の色の量を数える。
    色は録画ごとに自動で読み取る（team_colors.py）。結果はキャッシュし、色が変わっていれば数え直す。"""
    from team_colors import detect, hue_mask
    from video_frames import read_source

    colors = detect(frames_dir.parent)
    meta = {"ally_hue": colors["ally_hue"], "enemy_hue": colors["enemy_hue"], "from_video": read_source(frames_dir.parent) is not None}
    if cache.exists():
        lines = [json.loads(line) for line in cache.read_text(encoding="utf-8").splitlines() if line]
        if lines and lines[0].get("meta") == meta:
            return {r["t"]: r for r in lines[1:]}
    import cv2

    from video_frames import iter_video

    # 動画があれば動画から直接読む（JPEG は圧縮で色がにじみ、量が1〜2割変わるので、全動画で読み方をそろえる）
    src = read_source(frames_dir.parent)
    if src is not None:
        source = iter_video(Path(src["video"]), src["fps"], 640, 360)
        shrink = False
    elif (frames_dir / "report.json").exists():
        report = json.loads((frames_dir / "report.json").read_text(encoding="utf-8"))
        source = ((fr["at_sec"], cv2.imread(str(frames_dir / fr["file"]))) for fr in report["frames"])
        shrink = True
    else:
        raise FileNotFoundError(f"source.json の動画も {frames_dir} も見つかりません")
    out = []
    for at_sec, img in source:
        if img is None:
            continue
        if shrink:
            img = cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        enemy = hue_mask(hsv, colors["enemy_hue"])
        ally = hue_mask(hsv, colors["ally_hue"], min_v=180)
        for m in (enemy, ally):  # 目標表示・HUD・キルログを除く
            m[:55, :] = False
            m[280:, :] = False
            m[:100, 480:] = False
        out.append({"t": at_sec, "enemy_px": int(enemy.sum()), "ally_px": int(ally.sum())})
    cache.write_text(json.dumps({"meta": meta}) + "\n" + "".join(json.dumps(r) + "\n" for r in out), encoding="utf-8")
    return {r["t"]: r for r in out}


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def build_windows(results_dir: Path) -> list[dict]:
    """1本の動画について、3秒ごとの区間と特徴量を作る。"""
    from movement_read import classify

    hud_rows = load_jsonl(results_dir / "hud" / "frames.jsonl")
    events = json.loads((results_dir / "hud" / "events.json").read_text(encoding="utf-8"))
    motion = load_jsonl(results_dir / "movement" / "motion.jsonl")
    scene = scene_features(results_dir / "frames_3fps", results_dir / "scene.jsonl")
    if not motion:
        return []
    deaths = [e["at_sec"] for e in events if e["type"] == "died"]
    skills = [e["at_sec"] for e in events if e["type"] == "skill_used"]
    end = max(r["at_sec"] for r in hud_rows)
    windows = []
    t = 0.0
    mi = 0
    while t < end:
        w_end = t + WINDOW_SEC
        while mi < len(motion) and motion[mi]["at_sec"] < t:
            mi += 1
        pairs = []
        j = mi
        while j < len(motion) and motion[j]["at_sec"] < w_end:
            pairs.append(motion[j])
            j += 1
        hud = [r for r in hud_rows if t - 2 <= r["at_sec"] < w_end]
        inside = [r for r in hud if r["at_sec"] >= t]
        play = [r for r in inside if r["state"] == "in_play"]
        hp = [r["hp_ratio"] for r in hud if r["state"] == "in_play" and r["hp_ratio"] is not None]
        sc = [scene[r["at_sec"]] for r in inside if r["at_sec"] in scene]
        _, score, _ = classify(pairs, 0.0)
        fw = [p["forward"] for p in pairs]
        f = {
            "score": score or 0.0,
            "abs_score": abs(score or 0.0),
            "forward_mean_abs": float(np.mean(np.abs(fw))) if fw else 0.0,
            "forward_std": float(np.std(fw)) if fw else 0.0,
            "yaw_abs": float(np.sum(np.abs([p["yaw"] for p in pairs]))) if pairs else 0.0,
            "pairs": len(pairs),
            "hp_min": min(hp) if hp else 1.0,
            "hp_drop": (max(hp) - min(hp)) if hp else 0.0,
            "dies_soon": float(any(t <= d <= w_end + 5 for d in deaths)),
            "skills": sum(t <= s < w_end for s in skills),
            "enemy_px": float(np.mean([x["enemy_px"] for x in sc])) / 1000 if sc else 0.0,
            "enemy_change": (sc[-1]["enemy_px"] - sc[0]["enemy_px"]) / 1000 if len(sc) > 1 else 0.0,
            "ally_px": float(np.mean([x["ally_px"] for x in sc])) / 1000 if sc else 0.0,
            "play_ratio": len(play) / len(inside) if inside else 0.0,
        }
        windows.append({"start": round(t, 2), "end": round(w_end, 2), "features": f, "has_motion": score is not None})
        t = w_end
    return windows


# ---------------------------------------------------------------- 学習データ


def overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def dataset(labels_dir: Path) -> list[dict]:
    """ラベルファイルごとに区間を作り、正解（候補に出すべきか・向き）を付ける。"""
    rows = []
    for path in sorted(labels_dir.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if "segments" not in data or "video" not in data:
            continue
        results_dir = HERE / "results" / stem_of(data["video"])
        if not (results_dir / "movement" / "motion.jsonl").exists():
            print(f"飛ばします（prepare 未実行）: {path.name}", file=sys.stderr)
            continue
        segs = [s for s in data["segments"] if s.get("category", "movement") == "movement" and s["label"] in ("advance", "retreat")]
        # 候補を確認した動画では、ラベルのない区間を「出さなくてよい」とみなせる
        reviewed = bool(data.get("candidate_reviews"))
        for w in build_windows(results_dir):
            if w["features"]["play_ratio"] < 0.5:
                continue
            hit = [s for s in segs if overlap(w["start"], w["end"], s["start"], s["end"]) >= 1.0]
            if hit:
                y, direction = 1, hit[0]["label"]
            elif reviewed:
                y, direction = 0, None
            else:
                continue  # 確認していない動画のラベルなし区間は、正解が分からないので使わない
            rows.append({"video": stem_of(data["video"]), "reviewed": reviewed, "start": w["start"], "end": w["end"],
                         "features": w["features"], "y": y, "direction": direction})
    return rows


# ---------------------------------------------------------------- モデル（ロジスティック回帰、numpy のみ）


def fit(X: np.ndarray, y: np.ndarray, l2: float = 1.0, steps: int = 3000, lr: float = 0.1) -> dict:
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    w = np.zeros(Z.shape[1])
    b = 0.0
    # 正例が少ないので重みを釣り合わせる
    pos = max(1, int(y.sum()))
    cw = np.where(y == 1, len(y) / (2 * pos), len(y) / (2 * max(1, len(y) - pos)))
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(Z @ w + b)))
        g = (p - y) * cw
        w -= lr * (Z.T @ g / len(y) + l2 * w / len(y))
        b -= lr * g.mean()
    return {"mu": mu.tolist(), "sd": sd.tolist(), "w": w.tolist(), "b": float(b), "features": FEATURES}


def predict(model: dict, X: np.ndarray) -> np.ndarray:
    Z = (X - np.array(model["mu"])) / np.array(model["sd"])
    return 1 / (1 + np.exp(-(Z @ np.array(model["w"]) + model["b"])))


def matrix(rows: list[dict]) -> np.ndarray:
    return np.array([[r["features"][k] for k in FEATURES] for r in rows], dtype=float)


def rule_score(r: dict) -> float:
    """今のルール: 後退は score < -0.05、前進は score > 0.1 で候補に出す。"""
    s = r["features"]["score"]
    return 1.0 if (s < -0.05 or s > 0.1) else 0.0


def evaluate(rows: list[dict]) -> dict:
    """学習に使っていないデータでの予測を集め、今のルールと比べる。"""
    videos = sorted({r["video"] for r in rows if r["reviewed"]})
    if len(videos) >= 3:
        groups = {i: r["video"] for i, r in enumerate(rows)}
        how = "動画ごと（1本を除いて学習し、除いた1本で検証）"
    else:
        groups = {i: f"{r['video']}#{int(r['start'] // 120)}" for i, r in enumerate(rows)}
        how = "2分ごとのブロック（1ブロックを除いて学習し、除いたブロックで検証）。動画が3本以上になると動画ごとに切り替わる"
    probs = np.full(len(rows), np.nan)
    for g in sorted(set(groups.values())):
        test = [i for i in range(len(rows)) if groups[i] == g]
        train = [i for i in range(len(rows)) if groups[i] != g]
        ytr = np.array([rows[i]["y"] for i in train])
        if ytr.sum() == 0 or ytr.sum() == len(ytr):
            continue
        model = fit(matrix([rows[i] for i in train]), ytr)
        probs[test] = predict(model, matrix([rows[i] for i in test]))
    ok = ~np.isnan(probs)
    y = np.array([r["y"] for r in rows])[ok]
    p = probs[ok]
    rule = np.array([rule_score(r) for r in rows])[ok]
    n_rule = int(rule.sum())
    # 今のルールと同じ数の候補を出したら、何件当たるか
    top = np.argsort(-p)[:n_rule]
    res = {
        "how": how,
        "windows": int(ok.sum()),
        "positives": int(y.sum()),
        "rule": {"shown": n_rule, "hit": int((rule * y).sum()),
                 "precision": round(float((rule * y).sum() / max(1, n_rule)), 3),
                 "recall": round(float((rule * y).sum() / max(1, y.sum())), 3)},
        "model_same_count": {"shown": n_rule, "hit": int(y[top].sum()),
                             "precision": round(float(y[top].sum() / max(1, n_rule)), 3),
                             "recall": round(float(y[top].sum() / max(1, y.sum())), 3)},
    }
    # 本人の○の8割を拾うのに必要な候補の数
    order = np.argsort(-p)
    cum = np.cumsum(y[order])
    need = int(np.searchsorted(cum, 0.8 * y.sum()) + 1) if y.sum() else None
    res["model_recall80"] = {"shown": need, "precision": round(float(0.8 * y.sum() / need), 3) if need else None,
                             "cutoff": round(float(p[order][need - 1]), 3) if need else None}
    # 向きの正解率（動きのスコアの符号）
    d = [r for r in rows if r["y"] == 1 and r["features"]["score"] != 0]
    res["direction_accuracy"] = {
        "n": len(d),
        "correct": sum((r["features"]["score"] > 0) == (r["direction"] == "advance") for r in d),
    }
    return res


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="検証してからモデルを保存する")
    t.add_argument("--labels", type=Path, default=HERE / "labels")
    t.add_argument("--report", type=Path, default=HERE / "results" / "model" / "report.json")
    args = parser.parse_args()

    rows = dataset(args.labels)
    if not rows or sum(r["y"] for r in rows) < 5:
        print("学習に使えるラベルが足りません（前進・後退のラベルを付けた区間が5つ以上必要）", file=sys.stderr)
        return 1
    print(f"区間 {len(rows)}（うち候補に出すべき {sum(r['y'] for r in rows)}）、動画 {len({r['video'] for r in rows})} 本")
    report = evaluate(rows)

    # すべてのデータで学習し直して保存する。候補を出すしきい値は検証で決めた値（○の8割を拾う）
    reviewed = [r for r in rows if r["reviewed"] or r["y"] == 1]
    model = fit(matrix(reviewed), np.array([r["y"] for r in reviewed]))
    model["cutoff"] = report["model_recall80"]["cutoff"] or 0.5
    model["window_sec"] = WINDOW_SEC
    model["trained_on"] = sorted({r["video"] for r in rows})
    model["weights_by_feature"] = {k: round(w, 3) for k, w in zip(FEATURES, model["w"])}
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.write_text(json.dumps(model, ensure_ascii=False, indent=1), encoding="utf-8")
    report["model_path"] = str(MODEL_PATH)
    report["weights_by_feature"] = model["weights_by_feature"]
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    r, m, m80 = report["rule"], report["model_same_count"], report["model_recall80"]
    print(f"検証の分け方: {report['how']}")
    print(f"今のルール      : 候補 {r['shown']} 件 → ○と重なる {r['hit']} 件（当たり率 {r['precision']:.0%}、○の {r['recall']:.0%} を拾う）")
    print(f"学習モデル(同数): 候補 {m['shown']} 件 → ○と重なる {m['hit']} 件（当たり率 {m['precision']:.0%}、○の {m['recall']:.0%} を拾う）")
    if m80["shown"]:
        print(f"学習モデル(○の8割を拾う設定): 候補 {m80['shown']} 件、当たり率 {m80['precision']:.0%}、しきい値 {m80['cutoff']}")
    da = report["direction_accuracy"]
    print(f"向き（前進/後退）の正解率: {da['correct']}/{da['n']}")
    print(f"モデルを保存しました: {MODEL_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
