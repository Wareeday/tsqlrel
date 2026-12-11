# tsqlrel — Perturbation-aware reliability of small open-weight Text-to-SQL models

A reproducible research pipeline that asks: **when a user's question is perturbed (typos, synonyms, paraphrase,
word swaps, ...), do cheap, gold-free reliability signals still tell correct SQL from incorrect SQL, and does a
confidence model calibrated on clean questions stay calibrated?** It separates a change in the *base rate*
(accuracy drops) from a change in *discrimination* (signals rank right vs. wrong worse).

> **Status.** The code is tested on synthetic data with a fake model (24 automated tests). It has **not** been run
> on real Spider with a real LLM by its authors. No real results exist until you run it. Everything synthetic is
> labelled `SYNTHETIC`. The Hugging Face backend, the Dr.Spider layout and the test-suite wrapper are unverified on
> real inputs; `docs/GUIDE.md` lists the checks.

## Pipeline

```
Spider dev ──► perturb (7 families) ──► prompts (gold-free) ──► LLM (greedy + N samples) ──► generations
                    │                                                                          │
                    └──► labels.jsonl (gold SQL lives ONLY here)                                │
                                                  gold-free signals + execution-match label ◄───┘
                                                                  │
                      database-disjoint calibrators (clean_fit / mixed_loo / family_fit)
                                                                  │
        tables: per-family · paired delta vs clean · decomposition · transfer · ablation · baselines · efficiency
        plots : accuracy/AUROC · reliability · risk-coverage · delta-AUROC     + manifest.json (hashes, versions)
```

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"            # analysis only (laptop)
pip install -e ".[llm,extra]"      # + generation (GPU machine: Kaggle/Colab)
python scripts/run_tests.py        # or: pytest -q      (expect 24/24 passed)
tsqlrel synthetic --out runs/synthetic     # full toy run, ~15 s, outputs marked SYNTHETIC
```

## Real experiment (summary; details in `docs/GUIDE.md`)

```bash
tsqlrel check-data --spider-dir data/spider                       # 1034 questions, 20 databases
tsqlrel prepare       --config configs/spider_dev_qwen7b.yaml     # prompts + labels
tsqlrel audit         --config configs/spider_dev_qwen7b.yaml     # 100 pairs each for word_swap, synonym -> label by hand
tsqlrel selftest      --model Qwen/Qwen2.5-Coder-7B-Instruct      # on GPU
tsqlrel generate      --config configs/spider_dev_qwen7b.yaml     # on GPU, resumable
tsqlrel build-table   --config configs/spider_dev_qwen7b.yaml
tsqlrel analyze       --config configs/spider_dev_qwen7b.yaml
tsqlrel latex --results runs/spider_dev_qwen7b/results_<tag> --out paper/tables
```

## Design decisions that protect validity

| Decision | Why |
|---|---|
| Gold SQL only in `labels.jsonl`; prompts asserted gold-free; `compute_signals` has no gold argument | no leakage into generation or signals |
| Signals are gold-free (execution, error type, agreement, shape, grounding, log-prob) | deployable at inference time |
| Protocols use `GroupKFold` over `db_id` | test databases never seen when fitting (a unit test proves it) |
| Cluster bootstrap over databases; paired resampling for clean-vs-perturbed | rows within a database are not independent |
| Selective accuracy handles tied scores pro-rata | constant score ⇒ base accuracy at every coverage |
| Unchanged perturbations dropped; word_swap/synonym need a manual meaning audit | perturbations can change meaning |
| Unjudged examples (gold fails to execute) counted and excluded explicitly | no silent label noise |
| `label_exec` is lenient single-database execution match | optional test-suite label is provided but must be verified |

## Known limitations

* Execution match on one database over-accepts; two queries agreeing on a result do not prove correctness.
* Perturbations are rule-based, not human paraphrases; Spider/Dr.Spider may be contaminated in LLM pre-training.
* Spider dev has 20 databases: intervals are wide. Add more databases before drawing strong conclusions.
* The EM base-rate correction assumes P(features | correct) is unchanged — perturbations may violate this (the
  synthetic run already shows it can fail). Check the label-shift literature before claiming it as a contribution.
* Novelty is **not** established by this repository; do a dated literature search (see guide).

## Layout

```
src/tsqlrel/  data · prompts · perturb · executor · generate · signals · metrics · calibrate · pipeline
              analysis · latex · testsuite (optional) · synthetic · cli
tests/        24 tests · configs/ · docs/ (GUIDE, MODELS) · notebooks/kaggle_generate.py · scripts/run_tests.py
```

## Licence and AI-assistance disclosure
Code: MIT. Datasets and models have their own licences (`docs/MODELS.md`). If this code was developed with AI
assistance, disclose it as your target venue and institution require.
