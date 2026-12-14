"""0-4: vlm_observe.py の場面判定（scene）を正解ラベルと突き合わせ、正解率と混同を出す。

使い方:
    python eval_scene.py results/vlm_qwen3vl8b_instruct/observations.jsonl labels/test_video_01_scene.json
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("observations", type=Path)
    parser.add_argument("labels", type=Path)
    args = parser.parse_args()

    truth = {x["file"]: x["scene"] for x in json.loads(args.labels.read_text(encoding="utf-8"))["labels"]}
    pairs = []
    for line in args.observations.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row["file"] in truth:
            pred = row.get("observation", {}).get("scene", "error")
            pairs.append((truth[row["file"]], pred))

    correct = sum(t == p for t, p in pairs)
    print(f"正解率: {correct}/{len(pairs)} = {correct / len(pairs):.1%}" if pairs else "突き合わせられる行がありません")
    print("\n正解ラベル別（正解数/件数）:")
    for label, n in Counter(t for t, _ in pairs).most_common():
        ok = sum(1 for t, p in pairs if t == label and p == label)
        print(f"  {label}: {ok}/{n}")
    print("\n予測ラベル別（正解数/予測した件数）:")
    for label, n in Counter(p for _, p in pairs).most_common():
        ok = sum(1 for t, p in pairs if p == label and t == label)
        print(f"  {label}: {ok}/{n}")
    print("\n取り違え（正解 → 予測）:")
    for (t, p), n in Counter((t, p) for t, p in pairs if t != p).most_common():
        print(f"  {t} → {p}: {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
