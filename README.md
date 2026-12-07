# Assignment 1: Detecting Scientific Conflicts with Prompting

Repository for **Engineering with Generative AI (WS 2026/27)** — *Assignment 1: Detecting Scientific Conflicts with Prompting*. This repository and its three paper pairs are shared across Assignments 1–3.

## Paper Pairs

1. **`saraswat-pair1` (`replication_failure`):** He et al. (2017), *Neural Collaborative Filtering* ([arXiv:1708.05031](https://arxiv.org/abs/1708.05031)) vs. Rendle et al. (2020), *Neural Collaborative Filtering vs. Matrix Factorization Revisited* ([arXiv:2005.09683](https://arxiv.org/abs/2005.09683))
2. **`saraswat-pair2` (`methodological_disagreement`):** Jain & Wallace (2019), *Attention is not Explanation* ([arXiv:1902.10186](https://arxiv.org/abs/1902.10186)) vs. Wiegreffe & Pinter (2019), *Attention is not not Explanation* ([arXiv:1908.04626](https://arxiv.org/abs/1908.04626))
3. **`saraswat-pair3` (`contradictory_results`):** Kosinski (2023), *Theory of Mind May Have Spontaneously Emerged in Large Language Models* ([arXiv:2302.02083v1](https://arxiv.org/abs/2302.02083v1)) vs. Ullman (2023), *Large Language Models Fail on Trivial Alterations to Theory-of-Mind Tasks* ([arXiv:2302.08399](https://arxiv.org/abs/2302.08399))

## Repository Layout

- `gold/` — Three PDF-verified reference gold-label JSON files (`pair{1,2,3}_gold.json`).
- `data/pairs.json` — Bibliographic metadata and arXiv abstracts for all three paper pairs.
- `prompts/` — Three prompting strategies (`zero_shot.txt`, `few_shot.txt`, `structured_comparison.txt`).
- `src/run.py` — Executes all prompting strategies on all three pairs and writes JSON outputs.
- `src/evaluate.py` — Compares `outputs/pair*.json` against `gold/*_gold.json`.
- `outputs/` — Reproduced JSON model outputs (`pair{1,2,3}_{strategy}.json`).
- `report/report.pdf` — Two-page submission report.

## How to Run and Reproduce Outputs

1. **Install dependencies** (Python 3.10+):
   ```powershell
   pip install -r requirements.txt
   ```
2. **Configure API key**:
   Copy `.env.example` to `.env` and set `GEMINI_API_KEY` (or `OPENAI_API_KEY`, `OPENAI_BASE_URL`, and `LLM_MODEL` for any OpenAI-compatible endpoint).
3. **Generate JSON outputs** (3 pairs × 3 strategies = 9 JSON files in `outputs/`):
   ```powershell
   python src/run.py
   ```
4. **Print the evaluation comparison table**:
   ```powershell
   python src/evaluate.py
   ```
