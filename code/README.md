# Campaign Planning Agent

The submitted 500-case run used deterministic Python retrieval, calculations, and allocation. A separate optional Codex vision run inspected supplied creative assets; it did not choose the scored allocations. No LLM was used for the scored campaign planning. Python applies all budgets, eligibility, guardrails, dated limits, scope caps, and capacity checks.

## Run

Core planner and evaluator use Python 3.10+ and the standard library. The optional creative inspection also requires Pillow, `imageio-ffmpeg`, and an authenticated `codex` CLI.

From the repository root, reproduce the deterministic output and checks with:

```powershell
python code/main.py
python code/evaluation/main.py
python -m unittest discover -s code/tests -v
```

The core planner and evaluator use Python 3.10+ and the standard library. `python code/main.py --reasoning codex` enables optional campaign-batched LLM selection and will produce a different run; it is not needed to reproduce the submitted CSV. Optional creative inspection uses Pillow, `imageio-ffmpeg`, and an authenticated Codex CLI. It has already been run for this workspace; rerunning it incurs model usage.

`CODEX_REASONING_MODEL` selects the optional planning model; the default is `gpt-6.3-astra`. The CLI authenticates using the local Codex session, so no API key is read or written by this project. Per-call billing is not available through this CLI.

Campaign reasoning runs in up to three concurrent Codex calls by default when explicitly enabled. Set `CODEX_REASONING_WORKERS` to an integer from 1 to 4 to change concurrency. Completed campaign responses are checkpointed by prompt and schema hash and reused on retry; the checkpoint is removed after a complete successful run.

## Components

- `main.py` reads scored requests, briefs, SQLite performance/limit records, and constructs candidate evidence. Its arithmetic applies only cutoff-valid reports. It supports completed comparison summaries and explicit proposed-test requests.
- `tools.py` exposes read-only brief, scope, performance, creative, assignment, and video-segment retrieval.
- `agent/media_inspection.py` inspects every local JPG/PNG/JPEG and MP4. `imageio-ffmpeg` decodes video; three source frames near 8%, 50%, and 90% are assembled into timestamp-labeled storyboards. The Codex vision model reviews labeled contact sheets; asset coverage, response schema, media types, and video timestamps are checked. Results and references are stored in `evaluation/creative_analysis.json`.
- `agent/hybrid.py` sends campaign-batched request/evidence packets to Codex with bounded concurrency and resumable checkpoints. The model selects an ordered subset of Python-approved candidate keys. `agent/constraints.py` and Python allocation code enforce nonnegative cent-rounded amounts, request budgets, candidate caps, and combined scope caps.
- `evaluation/main.py` checks exact schema and request-row integrity, budget reconciliation, eligible campaign ads/scopes, scope and dated caps, capacity, objective alignment, confirmed guardrail compliance, citations, and worked samples.
- `evaluation/llm_judge.py` can optionally run a qualitative review across six evidence-grounded dimensions. No judge run is included in the submitted results.
- `tests/` includes dataset-integrity checks and adversarial checks for click-volume distraction, guardrail failures, incomplete metrics, tiny samples, missing eligibility, conflicts, caps, and leaving unsupported budget unspent.
- `evaluation/scored_agent_traces.jsonl` records the 500 deterministic requests and generated plans. LLM traces are included only for model runs that were actually completed.

## Verified limits

The submitted allocation run is deterministic and made no LLM reasoning calls. The separate creative report records inspection of 60 images and 28 videos, with three sampled frames per video, using six calls to `gpt-6.1-terra`; the usage report records its token counts. This sampled visual review does not establish that any feature caused a performance outcome. The evaluator checks structural and constraint consistency, not whether historical results will predict future performance.
