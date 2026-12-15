"""0-4: ローカル視覚モデル（Ollama）で、抽出済みフレームの場面と行動を判定できるか試す。

extract_frames.py が書き出したフォルダ（report.json とフレーム画像）を読み、
数枚おきにフレームを Ollama へ送って、決まった形式（JSON）の観測を返させる。
速度（1枚あたりの秒数）と、返ってきた観測を observations.jsonl に保存する。

ここでの判定はまだ「試し」であり、精度は人手で確認するまで分からない。
結果を指標スコアとして扱わないこと。

使い方:
    ollama pull qwen3-vl:8b
    python vlm_observe.py results/frames_interval_2s --model qwen3-vl:8b --every 5 --limit 40 --out results/vlm_qwen3vl8b
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import time
import urllib.request
from pathlib import Path

PROMPT = """これは Overwatch 2 のプレイ録画から切り出した1枚の画面です。録画しているプレイヤーはサポートロールです。
画面に見えていることだけを根拠に、次の項目を判定してください。見えないこと・判断できないことは推測せず "unknown" や null にしてください。
- scene: 画面の状況
- player_action: 録画しているプレイヤー自身がしている行動
- allies_visible / enemies_visible: 画面内に見える味方・敵の人数（数えられなければ null）
- self_low_health: 画面左下の自分の体力が少ないか（読めなければ null）
- evidence: 判定の根拠を日本語で1文
- confidence: この判定全体の確からしさ（0〜1）"""

SCHEMA = {
    "type": "object",
    "properties": {
        "scene": {
            "type": "string",
            "enum": ["combat", "moving", "waiting_or_spawn", "dead", "scoreboard_or_menu", "round_transition", "unknown"],
        },
        "player_action": {
            "type": "string",
            "enum": ["healing_ally", "attacking_enemy", "using_ability", "retreating", "positioning", "none", "unknown"],
        },
        "allies_visible": {"type": ["integer", "null"]},
        "enemies_visible": {"type": ["integer", "null"]},
        "self_low_health": {"type": ["boolean", "null"]},
        "evidence": {"type": "string"},
        "confidence": {"type": "number"},
    },
    "required": ["scene", "player_action", "allies_visible", "enemies_visible", "self_low_health", "evidence", "confidence"],
}


def ask(host: str, model: str, image: Path, timeout: float, num_ctx: int) -> tuple[dict, float]:
    body = {
        "model": model,
        "prompt": PROMPT,
        "images": [base64.b64encode(image.read_bytes()).decode("ascii")],
        "format": SCHEMA,
        "stream": False,
        # 思考を切れるモデル向け（qwen3-vl:8b の既定タグには効かないことを確認済み）
        "think": False,
        "keep_alive": "10m",
        "options": {"temperature": 0, "num_ctx": num_ctx},
    }
    req = urllib.request.Request(
        f"{host}/api/generate",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    started = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as res:
        payload = json.loads(res.read().decode("utf-8"))
    elapsed = time.perf_counter() - started
    return json.loads(payload["response"]), elapsed


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("frames_dir", type=Path, help="extract_frames.py の出力フォルダ")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default="qwen3-vl:8b")
    parser.add_argument("--host", default="http://127.0.0.1:11434")
    parser.add_argument("--every", type=int, default=5, help="何枚おきに判定するか")
    parser.add_argument("--limit", type=int, default=40, help="判定する最大枚数")
    parser.add_argument("--timeout", type=float, default=300.0)
    # qwen3-vl:8b は思考を止められず数千トークン使うため、4096 だと回答前に打ち切られる
    parser.add_argument("--num-ctx", type=int, default=8192)
    args = parser.parse_args()

    report = json.loads((args.frames_dir / "report.json").read_text(encoding="utf-8"))
    frames = report["frames"][:: args.every][: args.limit]
    args.out.mkdir(parents=True, exist_ok=True)

    results = []
    with (args.out / "observations.jsonl").open("w", encoding="utf-8") as f:
        for i, frame in enumerate(frames, start=1):
            try:
                obs, sec = ask(args.host, args.model, args.frames_dir / frame["file"], args.timeout, args.num_ctx)
                row = {**frame, "model": args.model, "data_source": "real", "elapsed_sec": round(sec, 2), "observation": obs}
            except Exception as exc:  # 1枚の失敗で全体を止めない
                row = {**frame, "model": args.model, "error": repr(exc)}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            results.append(row)
            print(f"[{i}/{len(frames)}] {frame['file']} {row.get('elapsed_sec', 'ERR')}s {row.get('observation', row.get('error'))}")

    ok = [r for r in results if "observation" in r]
    # 1枚目はモデルの読み込み時間を含むので、速度の平均からは外す
    timed = [r["elapsed_sec"] for r in ok[1:]] or [r["elapsed_sec"] for r in ok]
    summary = {
        "frames_dir": str(args.frames_dir),
        "model": args.model,
        "judged": len(ok),
        "errors": len(results) - len(ok),
        "first_call_sec": ok[0]["elapsed_sec"] if ok else None,
        "avg_sec_per_frame": round(sum(timed) / len(timed), 2) if timed else None,
    }
    if summary["avg_sec_per_frame"]:
        # 10時間を2秒間隔で切り出すと18,000枚
        summary["estimate_hours_for_18000_frames"] = round(summary["avg_sec_per_frame"] * 18000 / 3600, 1)
    (args.out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
