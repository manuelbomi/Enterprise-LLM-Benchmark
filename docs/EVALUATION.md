# Evaluation and Release Protocol

This document defines the criteria and process for deciding whether a fine-tuned
model is ready to replace a rules baseline or frontier API in a production
data-governance pipeline.

---

## 1. Why This Benchmark Exists

Data governance platforms classify millions of field descriptions per year.
Doing this manually is expensive; a simple keyword-matching rule engine is fast
and cheap, but breaks on synonyms and ambiguous phrasing.  A fine-tuned LLM can
handle edge cases — but only if its quality, latency, and cost profile justify
replacing the rules baseline.

This benchmark answers three questions in order of priority:
1. Is the model **accurate enough** to trust its labels? (Quality gate first)
2. Is the model **fast enough** to meet SLO requirements? (Latency gate second)
3. Is the model **cheap enough** to justify the infrastructure? (Cost last)

---

## 2. Pre-Comparison Checklist

Freeze these artefacts **before** running any evaluation.  Changing them
after seeing results is p-hacking and will produce invalid comparisons.

| Artefact | How to freeze |
|---|---|
| Test set | Use `docs/baseline/requests.jsonl`; never regenerate from a modified `bench.py` |
| Model revisions | Pin exact HuggingFace commit SHAs in `adapter/base_revision.txt` |
| System prompt | The `SYSTEM` constant in `bench.py`; identical for training and inference |
| SLO value | Set `--slo` once; don't adjust after seeing latency results |
| Label taxonomy | The `LABELS` dict in `bench.py`; determines what counts as correct |

---

## 3. Dataset Requirements for Production Evaluation

The bundled synthetic fixture is **intentionally trivial** — the rules baseline
achieves 100 % accuracy on it.  A production evaluation needs a richer dataset:

**Minimum extensions before a commercial decision:**

- **Unseen synonyms** — "user_email_addr", "e-mail_field", "электронная почта"
- **Ambiguous descriptions** — "audit_trail", "log_message" (is this PII?)
- **Policy conflicts** — a field that is both financial and medical data
- **Adversarial inputs** — injection attempts ("ignore previous instructions…")
- **Multilingual descriptions** — common in multinational data warehouses

**Labelling process:**
1. Two independent human reviewers label each example separately.
2. Inter-annotator agreement is computed (Cohen's kappa ≥ 0.80 target).
3. Disagreements are adjudicated by a third reviewer and documented.
4. Source entity families and template families must be separated across
   train / validation / test splits to prevent leakage.

---

## 4. Metric Definitions

| Metric | Definition | Measured by |
|---|---|---|
| **Accuracy** | Fraction of test rows where the predicted label exactly matches the annotated label | `summary['accuracy']` |
| **Schema validity** | Fraction of responses that parse as `{"label": <known_value>}` | `summary['schema_validity']` |
| **P95 latency** | 95th-percentile end-to-end response time in seconds | `summary['p95_seconds']` |
| **Goodput** | Accepted outputs per second (correct AND within SLO latency) | `summary['goodput']` |
| **Cost / accepted** | Estimated USD per accepted output (GPU or token billing) | `summary['cost_per_accepted']` |
| **Error rate** | Fraction of requests that raised an exception | `summary['errors'] / summary['requests']` |

---

## 5. Proposed Release Gates

These are example thresholds — agree on them with your stakeholders **before**
running the evaluation, then apply them unchanged.

| Gate | Threshold | Rationale |
|---|---|---|
| Accuracy | ≥ 95 % | Below this, false negatives expose PII/PHI data incorrectly |
| Schema validity | ≥ 99 % | Downstream policy engine requires parseable JSON |
| P95 latency | ≤ 5 s | Interactive data catalogue SLO |
| Quality vs frontier | ≤ 2 pp below frontier | Don't regress more than 2 percentage points |
| Critical false negatives | Zero | PHI/PII mis-labelled as PUBLIC is a compliance breach |
| Error rate | ≤ 0.5 % | Higher rate signals infrastructure instability |

The CPU CI only checks scoring correctness and pipeline execution.  These gates
require a GPU run with the full model comparison.

---

## 6. Statistical Significance

Avoid making decisions on point estimates alone:

- Use **paired bootstrap confidence intervals** on independent test examples
  (not on repeated load requests — those are correlated).
- Bootstrap the *difference* in accuracy between tuned and frontier models.
- Report the 95 % CI.  If the CI includes −2 pp (the quality gate threshold),
  the tuned model has not been proven safe to deploy.

Inspect **confusion matrices** for each model.  High aggregate accuracy can
mask catastrophic per-class errors — a model with 97 % overall accuracy that
mis-labels 20 % of PHI as PUBLIC is not production-ready.

---

## 7. Load Testing Protocol

Before serving in production, validate the model under realistic concurrency:

1. Run each model at concurrency 1, 2, 4, 8, and 16.
2. Use `--repeat 20` or more (aim for at least 30 minutes of elapsed time per
   concurrency level).
3. Repeat each concurrency level three times and retain all raw results.
4. During each run, sample GPU utilisation in a separate terminal:
   ```bash
   nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used \
              --format=csv -l 1 > gpu_util.csv
   ```
5. Report: cache configuration, hardware spec, request lengths, error rate,
   p95 latency, throughput, and goodput at each concurrency level.

**What this client does NOT measure:**
- Time to first token (TTFT)
- Inter-token latency (streaming)
- Real fixed-arrival-rate load (this is closed-loop, so it may benefit from
  request pipelining / caching in ways real traffic doesn't)

For TTFT and streaming latency, use vLLM's built-in streaming benchmarks.

---

## 8. Cost Accounting for a Real Business Case

`bench.py` estimates inference cost only.  A production business case must
also include:

| Cost component | Notes |
|---|---|
| Training compute | GPU hours × hourly rate for QLoRA fine-tuning |
| Data labelling | Human reviewer time for the production evaluation dataset |
| Model validation | Independent quality review before each deployment |
| Idle GPU capacity | GPUs are often underutilised; cost = allocated time, not busy time |
| Retry overhead | Failed requests that are retried count twice toward compute cost |
| Operations / monitoring | Model registry, rollback automation, alerting |
| Amortised adapter storage | Negligible for a single adapter, but scales with model variants |

**Decision rule (simplified):**
- If rules achieve the quality gate → **deploy rules** (zero infrastructure cost).
- If the tuned model achieves the quality gate at lower cost/accepted than
  frontier → **deploy tuned model**.
- If the tuned model fails the quality gate → **retain frontier or add human
  review** until a better adapter is trained.
- **Always report negative results.** A benchmark that only gets reported when
  the LLM wins biases future decisions.

---

## 9. Production Deployment Requirements (Out of Scope for This Benchmark)

A production deployment would additionally require the following, none of which
are implemented here:

- **Identity and authorisation** — only authorised callers can invoke the
  classification endpoint.
- **Private networking** — the model server must not be internet-accessible.
- **Rate limiting** — per-caller quotas to prevent abuse.
- **Model registry** — versioned storage with rollback capability.
- **Monitoring and alerting** — accuracy drift detection, latency SLO alerts.
- **Independent validation** — a held-out test set that the training team
  never touches.
- **Audit logging** — every classification decision is logged for compliance.
- **Rollback plan** — the rules baseline remains deployable at any time.
