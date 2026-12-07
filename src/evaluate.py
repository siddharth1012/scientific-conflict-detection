"""Compare LLM JSON outputs in outputs/ against gold labels in gold/."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
GOLD_DIR = ROOT / "gold"
OUTPUTS_DIR = ROOT / "outputs"
STRATEGIES = ("zero_shot", "few_shot", "structured_comparison")


def count_sentences(text: str) -> int:
    return len([s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()])


def main() -> None:
    golds = {
        d["pair_id"]: d
        for d in (json.loads(p.read_text(encoding="utf-8")) for p in sorted(GOLD_DIR.glob("*.json")))
    }

    print("| Pair ID | Strategy | Gold Type | Predicted Type | Type Match | Sentences |")
    print("| :--- | :--- | :--- | :--- | :---: | :---: |")

    for pair_id, gold in golds.items():
        short_id = pair_id.split("-")[-1]
        for strategy in STRATEGIES:
            pred_path = OUTPUTS_DIR / f"{short_id}_{strategy}.json"
            if not pred_path.exists():
                continue
            pred = json.loads(pred_path.read_text(encoding="utf-8"))
            type_ok = "Yes" if pred["conflict_type"] == gold["conflict_type"] else "No"
            sents = count_sentences(pred["explanation"])
            print(
                f"| `{pair_id}` | `{strategy}` | `{gold['conflict_type']}` | "
                f"`{pred['conflict_type']}` | {type_ok} | {sents} |"
            )


if __name__ == "__main__":
    main()
