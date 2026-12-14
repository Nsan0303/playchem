"""0-1: 録画ファイルの中身（長さ・映像・音声トラック）を確認する。

本人のマイクが別の音声トラックに入っているかを、分析の前に確かめるためのスクリプト。

使い方:
    python probe.py "D:\\recordings\\ow2_qp_01.mkv"
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


def probe(path: Path) -> dict:
    """ffprobe でファイルの形式とストリーム情報を取得する。"""
    result = subprocess.run(
        [
            "ffprobe",
            "-v", "error",
            "-print_format", "json",
            "-show_format",
            "-show_streams",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(result.stdout)


def summarize(info: dict) -> dict:
    streams = info.get("streams", [])
    video = [s for s in streams if s.get("codec_type") == "video"]
    audio = [s for s in streams if s.get("codec_type") == "audio"]
    return {
        "duration_sec": float(info.get("format", {}).get("duration", 0.0)),
        "size_bytes": int(info.get("format", {}).get("size", 0)),
        "video": [
            {
                "index": s["index"],
                "codec": s.get("codec_name"),
                "width": s.get("width"),
                "height": s.get("height"),
                "fps": s.get("avg_frame_rate"),
            }
            for s in video
        ],
        "audio": [
            {
                # -map 0:a:<audio_index> で指定するときの番号
                "audio_index": i,
                "codec": s.get("codec_name"),
                "channels": s.get("channels"),
                "sample_rate": s.get("sample_rate"),
                "title": s.get("tags", {}).get("title"),
            }
            for i, s in enumerate(audio)
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("video", type=Path)
    args = parser.parse_args()

    summary = summarize(probe(args.video))
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    if len(summary["audio"]) < 2:
        print(
            "\n注意: 音声トラックが1本以下です。本人マイクが別トラックになっていないため、"
            "このファイルは音声分析に使えません（設計書 1.6）。",
            file=sys.stderr,
        )
    else:
        print(
            "\n音声トラックが複数あります。どれが本人マイクかを確認し、"
            "transcribe.py の --mic-track に audio_index を指定してください。",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
