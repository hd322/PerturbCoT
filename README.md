# PerturbCoT
## Final Project, CS521: Trustworthy AI Systems, Fall2026, UIUC

**Deciding when to verify math answers with answer-preserving perturbations and chain-of-thought checks.**

PerturbCoT asks a small language model to solve a math word problem once, then probes it with up to four rewrites of the same problem that keep the correct answer unchanged. After each probe it updates a transparent risk score built from answer disagreement, rule-based checks on the visible chain of thought (CoT), and answer-extraction confidence. A high score triggers verification (re-solving the original question and voting); two agreeing rewrites let it accept the first answer early.

This repository contains the full pipeline for a 50-problem GSM8K pilot with Qwen2.5-Math-1.5B, plus extension experiments that swap in LLM-as-a-judge and process-reward-model (PRM) monitors, compare solver sizes, and use a PRM to select the final answer.

All metrics use the v2 answer extractor. 

## Pipeline

```text
GSM8K test set
  └─ 1. perturbcot_data_prep      sample 50 problems, split 10 dev / 40 test
      └─ 2. perturbcot_variants   build 4 answer-preserving variants per problem
          └─ 3. perturbcot_model_run      generate: original x5 (r0–r4), each variant x1  → 450 outputs
              └─ 4. answer_extraction_v2  extract answers + confidence; queue unclear cases for blind review
                  └─ 5. perturbcot_monitors   answer-consistency monitor + rule-based CoT monitor
                      └─ 6. perturbcot_adaptive   stage-wise risk score, sequential policy, offline replay,
                                                   threshold selection on dev, evaluation on test
```

The four variants are: **irrelevant information** (one added sentence), **entity rename**, **paraphrase** of the final question, and **format change** (conditions as a bullet list). They are built from fixed rules and per-problem tables, not by a language model, so the gold answer cannot change.

Gold answers are kept out of every runtime file. They are read only by the offline evaluation scripts.

## Repository layout

| Path | What it contains |
|---|---|
| `perturbcot_data_prep/` | Deterministic sampling of 50 GSM8K test problems and the dev/test split. `data/runtime/` has no gold answers; `data/offline_eval/gold.jsonl` does. |
| `perturbcot_variants/` | Variant construction (`variant_specs.py`, `prepare_variants.py`), validation report, and review log. |
| `perturbcot_model_run/` | Generation script `run_qwen.py`, its config, and `evaluate_outputs.py` for solver accuracy. |
| `perturbcot_qwen25_math_15b_results/` | The 450 saved generations of Qwen2.5-Math-1.5B (`merged-results/generations.jsonl`) with token counts and latency. |
| `answer_extraction_v2.py`, `extract_answers_v2.py`, `apply_extraction_reviews_v2.py` | Answer extractor v2, the extraction script, and the script that merges blind-review decisions. |
| `perturbcot_answer_extraction_v2/` | Extraction results, the blind-review sheet, and provisional evaluations. |
| `perturbcot_monitors/` | `monitor_answer.py` (answer consistency), `monitor_cot.py` (rule-based CoT checks), `evaluate_monitors.py`. |
| `perturbcot_adaptive/` | `adaptive_core.py` (risk score and stop rules), `build_risk_traces.py`, `evaluate_adaptive.py` (policies, verification, costs). |
| `PertubCoT_extension_experiments.zip` | Extension experiments: LLM judges, PRM monitor, Qwen2.5-0.5B/1.5B-Instruct solvers, PRM answer selection. See below. |
| `experiment_scope.md`, `UPDATE.md` | Research questions, scope, and the project log. |

Each module folder has its own `README.md` (in Chinese) with more detail.

## Requirements

- Python 3.10+ (tested with 3.13). Data preparation, variant construction, answer extraction, monitors, and all evaluation scripts use only the standard library.
- Generation, judge, and PRM scripts need a GPU with `torch` and `transformers` (tested with torch 2.6 and transformers 5.7). The PRM's remote code needs `transformers==4.51.3`, so it runs in a separate environment.
- Model weights are loaded with `local_files_only=True`. Download them first (for example with `huggingface-cli download Qwen/Qwen2.5-Math-1.5B`) and set `model_path` in each config file to your local snapshot.

## Quick start: re-run the analysis from saved outputs (no GPU)

All 450 generations and their extracted answers are already in the repository, so the evaluation can be reproduced on a laptop. Run these from the repository root; outputs go to `results/`.

```bash
GEN=perturbcot_qwen25_math_15b_results/merged-results/generations.jsonl
EXT=perturbcot_answer_extraction_v2/extractions_v2.jsonl
GOLD=perturbcot_data_prep/data/offline_eval/gold.jsonl

# 1. (Optional) re-extract answers into results/ instead of overwriting the
#    committed files, which include the blind-review sheet
python3 extract_answers_v2.py --generations $GEN --output results/extractions_v2.jsonl \
  --review-csv results/blind_review_v2.csv --summary results/extraction_summary_v2.json

# 2. Solver accuracy
python3 perturbcot_model_run/evaluate_outputs.py --generations $GEN --gold $GOLD \
  --extractions $EXT --output-dir results/offline_evaluation

# 3. Monitors
python3 perturbcot_monitors/monitor_cot.py --generations $GEN --extractions $EXT \
  --output-dir results/monitors/runtime
python3 perturbcot_monitors/evaluate_monitors.py \
  --monitor-results results/monitors/runtime/monitor_results.jsonl \
  --gold $GOLD --generations $GEN --extractions $EXT \
  --output-dir results/monitors/offline_evaluation

# 4. Adaptive verification: build stage-wise features, then replay all policies
python3 perturbcot_adaptive/build_risk_traces.py --generations $GEN --extractions $EXT \
  --output-dir results/adaptive_features --allow-provisional
python3 perturbcot_adaptive/evaluate_adaptive.py \
  --features results/adaptive_features/risk_features.jsonl \
  --order-features results/adaptive_features/order_sensitivity_features.jsonl \
  --generations $GEN --extractions $EXT --gold $GOLD \
  --output-dir results/adaptive_evaluation --allow-provisional
```

`results/adaptive_evaluation/summary.md` then lists every policy's test accuracy and token cost, and `metrics.json` holds the full numbers (bootstrap intervals, order sensitivity, threshold selection).

`--allow-provisional` lets the scripts run while blind reviews are pending. Once the review sheet is filled in, merge it and switch to reviewed extractions:

```bash
python3 apply_extraction_reviews_v2.py --extractions $EXT \
  --reviews perturbcot_answer_extraction_v2/blind_review_v2.csv \
  --output perturbcot_answer_extraction_v2/resolved_extractions_v2.jsonl \
  --summary perturbcot_answer_extraction_v2/review_summary_v2.json
# then pass --extractions .../resolved_extractions_v2.jsonl --require-reviewed
```

## Full pipeline from scratch (GPU for step 3)

```bash
# 1. Sample problems and split dev/test (uses the pinned GSM8K copy in perturbcot_data_prep/source)
python3 perturbcot_data_prep/prepare_dataset.py

# 2. Build and validate the four variants per problem
python3 perturbcot_variants/prepare_variants.py

# 3. Generate 450 outputs; edit model_path in the config first.
#    Reads perturbcot_model_run/input/{originals,variants}.jsonl by default;
#    pass --originals / --variants to use newly built files from step 2.
python3 perturbcot_model_run/run_qwen.py --config perturbcot_model_run/config.json \
  --output-dir results/run-results
#    Smoke test: add --limit 2.  Shards: --start N --limit M, then concatenate the files.

# 4–6. Continue with the quick-start commands, using GEN=results/run-results/generations.jsonl
```

`run_qwen.py` appends one record per generation (prompt, raw output, input/output tokens, latency, truncation) and can resume after an interruption.

## Extension experiments

`PertubCoT_extension_experiments.zip` adds four experiments on top of the pilot. Unpack it into the repository root; it keeps the same relative paths and updates seven existing files (listed in its README and in `modified_original_files.patch`). The updated files reproduce the original results exactly.

```bash
unzip PertubCoT_extension_experiments.zip
cp -r PertubCoT_extension_experiments/. .
```

| Folder | Experiment |
|---|---|
| `perturbcot_llm_judge/` | Replaces the rule-based CoT monitor with an LLM judge (Qwen2.5-7B-Instruct or 1.5B-Instruct) that compares the original and each variant CoT and must cite evidence. |
| `perturbcot_prm/` | Replaces it with Qwen2.5-Math-PRM-7B, which scores every step of the original CoT; `prm_select.py` also uses the PRM to pick the final answer instead of majority voting. |
| `perturbcot_model_run/config_qwen25_{05b,15b}_instruct.json` | Solver-size comparison: Qwen2.5-0.5B-Instruct vs. 1.5B-Instruct under the same prompt and seeds. |
| `experiment_comparison/` | Summary tables from `compare_experiments.py`. |

Typical commands (set `PY` to your main environment and `PRM_PY` to the PRM environment):

```bash
# New solver + the original rule-based pipeline
$PY perturbcot_model_run/run_qwen.py --config perturbcot_model_run/config_qwen25_05b_instruct.json \
  --output-dir perturbcot_qwen25_05b_instruct_results/run-results
PY=$PY bash perturbcot_model_run/run_rule_pipeline.sh perturbcot_qwen25_05b_instruct_results

# LLM judge as the CoT monitor
OUT=perturbcot_llm_judge/results_qwen15math_outputs/judge_qwen25_7b_instruct
$PY perturbcot_llm_judge/run_judge.py --config perturbcot_llm_judge/config_qwen25_7b_instruct.json \
  --generations $GEN --output-dir $OUT
PY=$PY bash perturbcot_llm_judge/run_pipeline.sh $OUT $GEN $EXT

# PRM as the CoT monitor
OUT=perturbcot_prm/results_qwen15math_outputs/prm_qwen25_math_7b
$PRM_PY perturbcot_prm/run_prm.py --config perturbcot_prm/config_qwen25_math_prm_7b.json \
  --generations $GEN --output-dir $OUT
PY=$PY bash perturbcot_prm/run_pipeline.sh $OUT $GEN $EXT

# Summary tables
python3 compare_experiments.py
```

The extension README in the zip lists every command, including PRM answer selection and the re-sampling control.

## Main results (40 test problems)

| Policy (Qwen2.5-Math-1.5B) | Correct | Extra tokens per problem |
|---|---|---|
| No verification | 23 / 40 | 0 |
| Always verify (five-sample vote) | 30 / 40 | 1,425 |
| PerturbCoT, sequential, rule-based CoT (main) | 30 / 40 | 1,453 |
| PerturbCoT with a 7B judge or PRM as the CoT monitor | 30 / 40 | 2,148–3,679 |
| PRM gate, then PRM selects among re-samples (no perturbations) | 34 / 40 | 1,450 |

- Answer disagreement across variants catches every initial error on all three solvers tested.
- No CoT monitor (rule-based, LLM judge, or PRM) finds an error that answer disagreement misses.
- Sequential probing uses 1.7 variants on average and costs about a third less than probing all four, but not less than always verifying.
- A smaller solver (0.5B) generates as many tokens as the 1.5B model while being far less accurate.
- The PRM is the most precise CoT reader, and its value shows in selecting the answer rather than in detecting errors.

## Limitations

The study is a small, exploratory pilot: 50 problems, a test split that was inspected during development, extraction reviews still pending, and token costs that are not normalized by model size. Results should not be read as a confirmed benchmark.
