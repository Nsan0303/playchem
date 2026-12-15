"""第2層: HUD 読み取り（hud_read.py）の結果を手がかりに、要所の画面だけを視覚モデルに見せて
「前に出ているか・引いているか・味方を支えているか」を観測する。

- 全フレームではなく、in_play の時間から一定間隔で選んだ時点と、出来事（体力の大幅減少・死亡・スキル使用）の
  少し前の時点だけを選ぶ（10時間でも数千回に収まる）
- 1回の質問には「その1秒前」と「その時点」の2枚を渡し、動き（前進・後退）を比べさせる
- 決まった選択肢で答えさせ、根拠と確からしさも返させる。判断できないときは unknown

出力:
- observations.jsonl: 時点ごとの観測（data_source: real）
- summary.json: 観測の割合と、そこから計算した「試しの傾向値」。人の確認前なので指標スコアとしては扱わない

使い方（Ollama が動いている PC で）:
    python stance_observe.py results/frames_3fps results/hud_3fps --model qwen3-vl:8b-instruct --out results/stance_3fps
    python stance_observe.py results/frames_3fps results/hud_3fps --dry-run --out results/stance_3fps   # 選ぶ時点だけ確認
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import time
import urllib.request
from pathlib import Path

PROMPT = """2枚の画像は Overwatch のプレイ録画から切り出した連続する画面です（1枚目が約1秒前、2枚目が今）。
録画しているプレイヤーはサポートロールの「{hero}」です。一人称視点なので、画面の手前にいるのがプレイヤー自身です。
この録画の色分け: 味方の名前・体力バー・輪郭は{ally_color}、敵は{enemy_color}です。敵か味方かは名前ではなく、この色で判断してください。
画面に見えていることだけを根拠に答えてください。見えないこと・判断できないことは推測せず "unknown" にしてください。

- position: プレイヤーの位置
  - front: 見えている味方より前にいて、敵に近い（味方が後ろにいる、または敵が目の前）
  - with_team: 味方と同じくらいの位置（味方が横や少し前にいる）
  - back: 味方より後ろにいる（味方が画面の奥＝前方にいて、敵は遠い）
  - alone: 近くに味方も敵も見えない（移動中など）
- movement: 1枚目から2枚目への動き
  - advancing: 敵や目標に近づいている / holding: ほぼ同じ場所 / retreating: 敵から離れている・物陰に下がっている
- target: プレイヤーが照準や行動を向けている相手
  - ally: 味方を回復・強化している / enemy: 敵を攻撃している / both / none
- allies_visible / enemies_visible: 2枚目に見える味方・敵の人数（数えられなければ null）
- evidence: 判定の根拠を日本語で1文
- confidence: この判定全体の確からしさ（0〜1）"""

SCHEMA = {
    "type": "object",
    "properties": {
        "position": {"type": "string", "enum": ["front", "with_team", "back", "alone", "unknown"]},
        "movement": {"type": "string", "enum": ["advancing", "holding", "retreating", "unknown"]},
        "target": {"type": "string", "enum": ["ally", "enemy", "both", "none", "unknown"]},
        "allies_visible": {"type": ["integer", "null"]},
        "enemies_visible": {"type": ["integer", "null"]},
        "evidence": {"type": "string"},
        "confidence": {"type": "number"},
    },
    "required": ["position", "movement", "target", "allies_visible", "enemies_visible", "evidence", "confidence"],
}


def pick_moments(rows: list[dict], events: list[dict], every_sec: float, before_sec: float, limit: int) -> list[dict]:
    """質問する時点を選ぶ。in_play が前後とも続いている時点だけ使う。"""
    times = [r["at_sec"] for r in rows]
    dt = (times[-1] - times[0]) / (len(times) - 1)
    back = max(1, round(1.0 / dt))  # 「約1秒前」の枚数

    def nearest(t: float) -> int:
        return min(range(len(times)), key=lambda i: abs(times[i] - t))

    def usable(i: int) -> bool:
        return i - back >= 0 and rows[i]["state"] == "in_play" and rows[i - back]["state"] == "in_play"

    picked: dict[int, str] = {}
    for e in events:
        if e["type"] in ("hp_drop", "died", "skill_used"):
            i = nearest(e["at_sec"] - before_sec)
            # 死亡の直前などで in_play でなければ、少しさかのぼって探す
            for j in range(i, max(-1, i - round(3.0 / dt)), -1):
                if usable(j):
                    picked.setdefault(j, f"before_{e['type']}")
                    break
    last = None
    for i, r in enumerate(rows):
        if usable(i) and (last is None or r["at_sec"] - last >= every_sec):
            picked.setdefault(i, "interval")
            last = r["at_sec"]
    order = sorted(picked)
    if limit and len(order) > limit:
        # 死亡・体力の大幅減少の前を優先し、次に定期の時点、最後にスキル使用の前で埋める
        rank = {"before_died": 0, "before_hp_drop": 1, "interval": 2, "before_skill_used": 3}
        order = sorted(sorted(order, key=lambda i: rank[picked[i]])[:limit])
    return [{"index": i, "prev_index": i - back, "reason": picked[i], "at_sec": rows[i]["at_sec"]} for i in order]


def ask(host: str, model: str, prompt: str, images: list[Path], timeout: float, num_ctx: int) -> tuple[dict, float]:
    body = {
        "model": model,
        "prompt": prompt,
        "images": [base64.b64encode(p.read_bytes()).decode("ascii") for p in images],
        "format": SCHEMA,
        "stream": False,
        "think": False,
        "keep_alive": "10m",
        "options": {"temperature": 0, "num_ctx": num_ctx},
    }
    req = urllib.request.Request(
        f"{host}/api/generate", data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"}
    )
    started = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as res:
        payload = json.loads(res.read().decode("utf-8"))
    return json.loads(payload["response"]), time.perf_counter() - started


def share(obs: list[dict], key: str, values: tuple[str, ...]) -> dict[str, float]:
    known = [o[key] for o in obs if o[key] != "unknown"]
    return {v: round(known.count(v) / len(known), 3) if known else None for v in values}


def summarize(obs: list[dict], hud_summary: dict, duration_min: float) -> dict:
    pos = share(obs, "position", ("front", "with_team", "back", "alone"))
    mov = share(obs, "movement", ("advancing", "holding", "retreating"))
    tgt = share(obs, "target", ("ally", "enemy", "both", "none"))
    deaths = hud_summary.get("events", {}).get("died", 0)

    def val(d: dict, *keys: str) -> float | None:
        xs = [d[k] for k in keys]
        return None if any(x is None for x in xs) else round(sum(xs), 3)

    return {
        "observations": len(obs),
        "position_share": pos,
        "movement_share": mov,
        "target_share": tgt,
        "deaths_per_10min": round(deaths / duration_min * 10, 2) if duration_min else None,
        # 試しの傾向値（0〜1）。重みは仮置きで、人の評価と比べて決め直す
        "trial_tendencies": {
            "aggressive": val(pos, "front") if mov["advancing"] is None else round(((pos["front"] or 0) + (mov["advancing"] or 0)) / 2, 3),
            "cautious": None if mov["retreating"] is None else round(((pos["back"] or 0) + (mov["retreating"] or 0)) / 2, 3),
            "team_support": val(tgt, "ally", "both"),
            "team_proximity": val(pos, "with_team", "back"),
        },
        "note": "試しの値。判定精度は未確認のため、指標スコア（metric_scores）には入れない",
        "data_source": "real",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("frames_dir", type=Path, help="フレームのフォルダ（report.json あり）")
    parser.add_argument("hud_dir", type=Path, help="hud_read.py の出力フォルダ")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default="qwen3-vl:8b-instruct")
    parser.add_argument("--host", default="http://127.0.0.1:11434")
    parser.add_argument("--hero", default="ドクトリン")
    parser.add_argument("--every-sec", type=float, default=10.0, help="定期的に質問する間隔（秒）")
    parser.add_argument("--before-sec", type=float, default=1.0, help="出来事の何秒前を見るか")
    parser.add_argument("--limit", type=int, default=60, help="質問する最大回数（0 で無制限）")
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--num-ctx", type=int, default=8192)
    parser.add_argument("--dry-run", action="store_true", help="選んだ時点だけ書き出し、モデルには聞かない")
    args = parser.parse_args()

    rows = [json.loads(line) for line in (args.hud_dir / "frames.jsonl").read_text(encoding="utf-8").splitlines() if line]
    events = json.loads((args.hud_dir / "events.json").read_text(encoding="utf-8"))
    hud_summary = json.loads((args.hud_dir / "summary.json").read_text(encoding="utf-8"))
    moments = pick_moments(rows, events, args.every_sec, args.before_sec, args.limit)
    args.out.mkdir(parents=True, exist_ok=True)

    reasons: dict[str, int] = {}
    for m in moments:
        reasons[m["reason"]] = reasons.get(m["reason"], 0) + 1
    print(f"質問する時点: {len(moments)} 件 {reasons}")
    if args.dry_run:
        (args.out / "moments.json").write_text(json.dumps(moments, ensure_ascii=False, indent=1), encoding="utf-8")
        return 0

    ally_color, enemy_color = "青", "赤"  # ゲームの既定の色
    try:
        from team_colors import detect

        colors = detect(args.hud_dir.parent)  # results/<動画名>/hud の親
        ally_color, enemy_color = colors["ally_color"], colors["enemy_color"]
    except (FileNotFoundError, KeyError) as exc:
        print(f"味方・敵の色を読み取れなかったため既定の色で質問します: {exc!r}", file=sys.stderr)
    prompt = PROMPT.format(hero=args.hero, ally_color=ally_color, enemy_color=enemy_color)
    results, timed = [], []
    with (args.out / "observations.jsonl").open("w", encoding="utf-8") as f:
        for n, m in enumerate(moments, start=1):
            images = [args.frames_dir / rows[m["prev_index"]]["file"], args.frames_dir / rows[m["index"]]["file"]]
            row = {**m, "files": [p.name for p in images], "model": args.model}
            try:
                obs, sec = ask(args.host, args.model, prompt, images, args.timeout, args.num_ctx)
                row.update({"data_source": "real", "elapsed_sec": round(sec, 2), "observation": obs})
                results.append(obs)
                if n > 1:  # 1回目はモデルの読み込みを含む
                    timed.append(sec)
            except Exception as exc:  # 1件の失敗で全体を止めない
                row["error"] = repr(exc)
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{n}/{len(moments)}] {m['at_sec']}s {m['reason']} {row.get('elapsed_sec', 'ERR')}s {row.get('observation', row.get('error'))}")

    duration_min = (rows[-1]["at_sec"] - rows[0]["at_sec"]) / 60
    summary = summarize(results, hud_summary, duration_min)
    summary.update(
        {
            "model": args.model,
            "errors": len(moments) - len(results),
            "avg_sec_per_question": round(sum(timed) / len(timed), 2) if timed else None,
        }
    )
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
