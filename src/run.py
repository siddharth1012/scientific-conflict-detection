"""Run prompting strategies on all three scientific paper pairs and save JSON outputs."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parent.parent
PAIRS_PATH = ROOT / "data" / "pairs.json"
PROMPTS_DIR = ROOT / "prompts"
OUTPUTS_DIR = ROOT / "outputs"

STRATEGIES = ("zero_shot", "few_shot", "structured_comparison")
ALLOWED_CONFLICT_TYPES = {
    "contradictory_results",
    "methodological_disagreement",
    "replication_failure",
    "definition_scope_mismatch",
    "effect_size_disagreement",
    "outdated_information",
}

SYSTEM_PROMPT = (
    "You are a scientific literature analyst. Follow the user instructions "
    "precisely and output only a single valid JSON object with keys "
    '"conflicting_claim", "conflict_type", and "explanation".'
)


def render_prompt(template_text: str, pair: dict[str, Any]) -> str:
    pa, pb = pair["paper_a"], pair["paper_b"]
    return template_text.format(
        paper_a_title=pa["title"],
        paper_a_authors=pa["authors"],
        paper_a_year=pa["year"],
        paper_a_abstract=pa["abstract"],
        paper_b_title=pb["title"],
        paper_b_authors=pb["authors"],
        paper_b_year=pb["year"],
        paper_b_abstract=pb["abstract"],
    )


def parse_json_output(raw_text: str) -> dict[str, str]:
    cleaned = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start != -1 and end > start:
            cleaned = cleaned[start : end + 1]

    parsed = json.loads(cleaned)
    for key in ("conflicting_claim", "conflict_type", "explanation"):
        if key not in parsed or not isinstance(parsed[key], str):
            raise ValueError(f"Missing or invalid '{key}' in model response: {parsed}")
    if parsed["conflict_type"].strip() not in ALLOWED_CONFLICT_TYPES:
        raise ValueError(f"Invalid conflict_type: {parsed['conflict_type']}")

    return {
        "conflicting_claim": parsed["conflicting_claim"].strip(),
        "conflict_type": parsed["conflict_type"].strip(),
        "explanation": parsed["explanation"].strip(),
    }


def build_client() -> tuple[OpenAI, str]:
    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("Set OPENAI_API_KEY (or GEMINI_API_KEY) in .env before running.")
    base_url = os.getenv("OPENAI_BASE_URL")
    if not base_url and os.getenv("GEMINI_API_KEY") and not os.getenv("OPENAI_API_KEY"):
        base_url = "https://generativelanguage.googleapis.com/v1beta/openai/"
    default_model = "gemini-2.5-flash-lite" if os.getenv("GEMINI_API_KEY") else "gpt-4o-mini"
    model = os.getenv("LLM_MODEL", default_model)
    return OpenAI(api_key=api_key, base_url=base_url), model


def main() -> None:
    load_dotenv(ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=None, help="Override LLM_MODEL from .env.")
    parser.add_argument("--dry-run", action="store_true", help="Verify prompt rendering without API calls.")
    args = parser.parse_args()

    pairs = json.loads(PAIRS_PATH.read_text(encoding="utf-8"))
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        for pair in pairs:
            for strategy in STRATEGIES:
                tpl = (PROMPTS_DIR / f"{strategy}.txt").read_text(encoding="utf-8")
                _ = render_prompt(tpl, pair)
        print(f"Dry run OK: rendered {len(pairs) * len(STRATEGIES)} prompts.")
        return

    client, env_model = build_client()
    model = args.model or env_model

    for pair in pairs:
        pair_id = pair["pair_id"]
        for strategy in STRATEGIES:
            tpl = (PROMPTS_DIR / f"{strategy}.txt").read_text(encoding="utf-8")
            prompt = render_prompt(tpl, pair)
            resp = client.chat.completions.create(
                model=model,
                temperature=0.0,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": prompt},
                ],
            )
            parsed = parse_json_output(resp.choices[0].message.content or "")
            short_id = pair_id.split("-")[-1]
            out_path = OUTPUTS_DIR / f"{short_id}_{strategy}.json"
            out_path.write_text(json.dumps(parsed, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(f"[saved] {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
