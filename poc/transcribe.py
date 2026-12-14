"""0-3: 本人マイクの音声トラックを Whisper（faster-whisper）で文字起こしし、速度と精度を測る。

- 本人マイクのトラックだけを取り出して使う。ほかのトラック（ゲーム音、通話相手の声）は読まない。
- 正解の書き起こし（--reference）を渡すと、文字誤り率（CER）を計算する。

使い方:
    python transcribe.py VIDEO --mic-track 1 --model large-v3 --out results/asr_large-v3
    python transcribe.py VIDEO --mic-track 1 --model small --reference ref.txt --out results/asr_small

--mic-track は probe.py が表示する audio_index。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from faster_whisper import WhisperModel

TEN_HOURS_SEC = 10 * 60 * 60


def extract_mic_audio(video: Path, mic_track: int, wav: Path, start: float | None, duration: float | None) -> None:
    """指定した音声トラックだけを 16kHz モノラル WAV に書き出す。"""
    cmd = ["ffmpeg", "-v", "error", "-y"]
    if start is not None:
        cmd += ["-ss", str(start)]
    cmd += ["-i", str(video)]
    if duration is not None:
        cmd += ["-t", str(duration)]
    cmd += ["-map", f"0:a:{mic_track}", "-ac", "1", "-ar", "16000", str(wav)]
    subprocess.run(cmd, check=True)


def wav_duration(wav: Path) -> float:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(wav)],
        capture_output=True, text=True, check=True,
    )
    return float(result.stdout.strip())


def char_error_rate(hypothesis: str, reference: str) -> float:
    """空白を除いた文字単位の編集距離 ÷ 正解の文字数。"""
    hyp = "".join(hypothesis.split())
    ref = "".join(reference.split())
    if not ref:
        return 0.0 if not hyp else 1.0
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, start=1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, start=1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1] / len(ref)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", type=Path)
    parser.add_argument("--mic-track", type=int, required=True, help="本人マイクの audio_index（probe.py で確認）")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default="large-v3", help="tiny / base / small / medium / large-v3 / large-v3-turbo など")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--compute-type", default=None, help="省略時は cuda: int8_float16、cpu: int8")
    parser.add_argument("--start", type=float, default=None, help="この秒数から処理する（部分検証用）")
    parser.add_argument("--duration", type=float, default=None, help="この秒数だけ処理する（部分検証用）")
    parser.add_argument("--initial-prompt", default=None, help="ヒーロー名などの用語を並べて精度を上げる試し用")
    parser.add_argument("--reference", type=Path, default=None, help="同じ区間の正解書き起こし（UTF-8 テキスト）")
    parser.add_argument("--keep-audio", action="store_true", help="取り出した mic.wav を残す（既定では処理後に削除）")
    args = parser.parse_args()

    compute_type = args.compute_type or ("int8_float16" if args.device == "cuda" else "int8")
    args.out.mkdir(parents=True, exist_ok=True)
    wav = args.out / "mic.wav"

    extract_mic_audio(args.video, args.mic_track, wav, args.start, args.duration)
    audio_sec = wav_duration(wav)

    load_started = time.perf_counter()
    model = WhisperModel(args.model, device=args.device, compute_type=compute_type)
    load_sec = time.perf_counter() - load_started

    started = time.perf_counter()
    segments_iter, info = model.transcribe(
        str(wav),
        language="ja",
        vad_filter=True,  # 無音区間を飛ばす。本人が話していない時間が長いため
        initial_prompt=args.initial_prompt,
    )
    segments = [
        {"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip(), "avg_logprob": round(s.avg_logprob, 3)}
        for s in segments_iter
    ]
    elapsed = time.perf_counter() - started

    text = "\n".join(s["text"] for s in segments)
    (args.out / "transcript.txt").write_text(text, encoding="utf-8")

    speech_sec = sum(s["end"] - s["start"] for s in segments)
    scale = TEN_HOURS_SEC / audio_sec if audio_sec else 0.0
    report = {
        "video": str(args.video),
        "mic_track": args.mic_track,
        "model": args.model,
        "device": args.device,
        "compute_type": compute_type,
        "initial_prompt": args.initial_prompt,
        "audio_sec": round(audio_sec, 1),
        "speech_sec": round(speech_sec, 1),
        "segment_count": len(segments),
        "model_load_sec": round(load_sec, 1),
        "elapsed_sec": round(elapsed, 1),
        "realtime_ratio": round(audio_sec / elapsed, 1) if elapsed else None,
        "estimate_per_10h_min": round(elapsed * scale / 60, 1),
        "cer": None,
        "segments": segments,
    }
    if args.reference:
        report["cer"] = round(char_error_rate(text, args.reference.read_text(encoding="utf-8")), 4)

    (args.out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "segments"}, ensure_ascii=False, indent=2))

    if not args.keep_audio:
        wav.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
