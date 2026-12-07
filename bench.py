"""
bench.py — Enterprise LLM Benchmark: Data Generation and Evaluation Runner

OVERVIEW
--------
This module drives the entire benchmark pipeline. It has two responsibilities:

  1. GENERATE — builds a synthetic dataset of data-field descriptions, each
     labelled with a data-governance category (PII, CONFIDENTIAL, etc.).

  2. RUN — evaluates one or more classification strategies against that dataset
     and writes a structured summary of quality, latency and cost metrics.

CLASSIFICATION TASK
-------------------
An enterprise data catalogue often contains thousands of field descriptions like
"Column storing email for user record 42".  A human or model must classify each
field into the correct governance category so that downstream access-control,
audit and masking policies apply automatically.

This benchmark exercises that exact task with four interchangeable strategies:

  rules     — keyword lookup; fast, interpretable, zero infrastructure cost
  api       — calls any OpenAI-compatible chat endpoint (local or remote)
              • base    : unmodified open-weight model (e.g. Qwen 2.5-1.5B)
              • tuned   : the same model after QLoRA fine-tuning (see train.py)
              • frontier: a hosted provider like OpenAI GPT-4o-mini

USAGE
-----
  python bench.py generate                        # create data/
  python bench.py run                             # rules baseline
  python bench.py run --mode api --model tuned …  # LLM comparison

No customer data is used; no network calls are made unless --mode api is
explicitly requested.
"""

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
import random
import time
import urllib.request
from pathlib import Path

# ---------------------------------------------------------------------------
# DATA SCHEMA
# ---------------------------------------------------------------------------

# Each key is a distinctive word that appears in a field description; the value
# is the governance label a correct classifier must return.
#
# This vocabulary is intentionally small so the rules baseline gets 100%.
# The benchmark is designed to show that rules win on this vocabulary and that
# a production dataset needs far richer, ambiguous descriptions.
LABELS = {
    'email':     'PII',           # Personally Identifiable Information
    'salary':    'CONFIDENTIAL',  # Financially sensitive business data
    'sku':       'PUBLIC',        # Publicly available product identifiers
    'diagnosis': 'PHI',           # Protected Health Information (HIPAA)
    'password':  'SECRET',        # Credentials / secrets — highest risk
    'unknown':   'REVIEW',        # Ambiguous — requires human review
}

# ---------------------------------------------------------------------------
# PROMPT ENGINEERING
# ---------------------------------------------------------------------------

# This system prompt is shared by BOTH the training pipeline (train.py) and
# inference.  Keeping them identical prevents prompt-distribution shift:
# the model learns the exact instruction it will receive at serving time.
SYSTEM = (
    'Classify the field description as PII, CONFIDENTIAL, PUBLIC, PHI, '
    'SECRET or REVIEW. '
    'Return only JSON with key label. '
    'If uncertain use REVIEW.'
)


# ---------------------------------------------------------------------------
# STEP 1 — GENERATE SYNTHETIC DATASET
# ---------------------------------------------------------------------------

def generate() -> None:
    """
    Create data/train.jsonl, data/validation.jsonl and data/test.jsonl.

    Dataset design principles
    ~~~~~~~~~~~~~~~~~~~~~~~~~
    • Wording families are separated across splits.
      Train sees "Column {x} in table {n}" but test never does.
      This prevents template memorisation from inflating test accuracy.
      A realistic benchmark would additionally use unseen vocabulary.

    • Vocabulary (the LABELS dict) is shared across splits.
      This makes the synthetic benchmark easy to solve and is intentional:
      the fixture verifies the pipeline, not production generalisation.

    • A fixed random seed (42) ensures reproducible row ordering.
      The SHA-256 hash of the test file is recorded in every run summary
      so comparisons always reference the same dataset version.

    Dataset sizes
    ~~~~~~~~~~~~~
      train      : 3 patterns × 6 labels × 40 repeats = 720 rows
      validation :  1 pattern × 6 labels × 10 repeats =  60 rows
      test       :  2 patterns × 6 labels × 10 repeats = 120 rows
    """
    # Template families — each family uses different surface phrasing but
    # always embeds the same keyword {x} that the rules baseline matches on.
    templates = {
        'train': [
            'Column {x} in table {n}',
            'Field storing {x} for record {n}',
            'Attribute {x} of entity {n}',
        ],
        'validation': [
            'Catalog entry {n}: {x}',
        ],
        'test': [
            'Data dictionary {n} describes {x}',
            'Audit inventory {n} contains {x}',
        ],
    }

    Path('data').mkdir(exist_ok=True)

    for split, patterns in templates.items():
        rows = []
        for pattern in patterns:
            for keyword, label in LABELS.items():
                # Repeat each (pattern, keyword) combination to build volume.
                reps = 40 if split == 'train' else 10
                for n in range(reps):
                    rows.append({
                        'id':     f'{split}-{len(rows)}',
                        'prompt': pattern.format(x=keyword, n=n),
                        'label':  label,
                    })

        # Shuffle within each split so batched training sees mixed labels.
        random.Random(42).shuffle(rows)

        out_path = Path(f'data/{split}.jsonl')
        out_path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
        print(f'  wrote {len(rows):>4} rows → {out_path}')


# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------

def read_jsonl(path: str) -> list[dict]:
    """Load a JSONL file and return a list of parsed dicts."""
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def score(output_text: str, expected_label: str) -> tuple[bool, bool]:
    """
    Validate and score a single model response.

    Returns
    -------
    (schema_valid, correct)
        schema_valid — True if the response is exactly {"label": "<KNOWN_LABEL>"}
        correct      — True if schema_valid AND the label matches expected_label

    Why strict schema validation?
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    A production system that feeds the label into an access-control policy
    cannot tolerate free-text or partial JSON responses.  Strict validation
    incentivises the model to produce clean, machine-parseable output rather
    than hedging with prose.
    """
    try:
        obj = json.loads(output_text)
        # The response must be a dict with exactly one key ('label') whose
        # value is one of the six known governance categories.
        schema_valid = (
            isinstance(obj, dict)
            and set(obj) == {'label'}
            and obj['label'] in LABELS.values()
        )
        is_correct = schema_valid and obj['label'] == expected_label
        return schema_valid, is_correct
    except (ValueError, TypeError):
        return False, False


def percentile(values: list[float], p: float) -> float:
    """
    Return the p-th percentile of a list of floats using the ceiling method.

    Example: percentile([1, 2, 3, 4], 0.95) → 4
    This is a conservative (worst-case) estimate: it never under-reports
    tail latency, which is the right bias for SLO analysis.
    """
    sorted_vals = sorted(values)
    idx = max(0, math.ceil(len(sorted_vals) * p) - 1)
    return sorted_vals[idx]


# ---------------------------------------------------------------------------
# STEP 2 — EVALUATE A SINGLE ROW
# ---------------------------------------------------------------------------

def evaluate_row(row: dict, args: argparse.Namespace) -> dict:
    """
    Classify one field description and return a per-request result dict.

    Parameters
    ----------
    row  : one record from the JSONL dataset  {'id', 'prompt', 'label'}
    args : parsed CLI arguments carrying mode, model URL, API key env var, etc.

    Returns
    -------
    A dict with these keys:
      id, expected, output, valid, correct, seconds, error,
      input_tokens, output_tokens

    Rules mode
    ~~~~~~~~~~
    Tokenise the prompt on whitespace, then do an O(1) dict lookup.
    If exactly one known keyword is found → use its label.
    If zero or multiple keywords are found → REVIEW (safe default).

    API mode
    ~~~~~~~~
    POST to any OpenAI-compatible /chat/completions endpoint.
    The local vLLM server uses the same wire format as the OpenAI API, so
    the same code path covers base, tuned and frontier evaluations.
    """
    start_time = time.perf_counter()
    usage: dict = {}
    error: str | None = None
    output_text: str = ''

    try:
        if args.mode == 'rules':
            # --- Rules baseline ------------------------------------------------
            # Split on whitespace so "email" matches but "emailing" does not.
            prompt_tokens = row['prompt'].lower().split()
            matched_labels = [
                label for keyword, label in LABELS.items()
                if keyword in prompt_tokens
            ]
            # Only emit a label if the match is unambiguous.
            label = matched_labels[0] if len(matched_labels) == 1 else 'REVIEW'
            output_text = json.dumps({'label': label})

        else:
            # --- LLM API call -------------------------------------------------
            payload = {
                'model': args.model,
                'messages': [
                    {'role': 'system', 'content': SYSTEM},
                    {'role': 'user',   'content': row['prompt']},
                ],
                'max_tokens': 64,   # label JSON fits in <10 tokens; 64 is generous
                'temperature': 0,   # deterministic output for reproducible benchmarks
            }

            # Read the API key from the environment variable (never hard-code it).
            api_key = os.environ.get(args.key_env, '')
            headers = {'Content-Type': 'application/json'}
            if api_key:
                headers['Authorization'] = 'Bearer ' + api_key

            endpoint = args.url.rstrip('/') + '/chat/completions'
            request_body = json.dumps(payload).encode()

            http_request = urllib.request.Request(endpoint, request_body, headers)
            with urllib.request.urlopen(http_request, timeout=60) as response:
                result = json.load(response)

            output_text = result['choices'][0]['message']['content']
            # Token counts may be absent on some providers/configurations;
            # treat missing usage as None so cost stays null rather than wrong.
            usage = result.get('usage') or {}

    except Exception as exc:
        # Record the exception type (e.g. HTTPError, TimeoutError) rather than
        # crashing.  Failed rows count as incorrect in the final summary.
        error = type(exc).__name__

    schema_valid, is_correct = score(output_text, row['label'])

    return {
        'id':            row['id'],
        'expected':      row['label'],
        'output':        output_text,
        'valid':         schema_valid,
        'correct':       is_correct,
        'seconds':       time.perf_counter() - start_time,
        'error':         error,
        'input_tokens':  usage.get('prompt_tokens'),
        'output_tokens': usage.get('completion_tokens'),
    }


# ---------------------------------------------------------------------------
# STEP 3 — RUN THE FULL BENCHMARK
# ---------------------------------------------------------------------------

def run(args: argparse.Namespace) -> None:
    """
    Evaluate all rows from the dataset and persist the summary + raw results.

    Key metrics collected
    ~~~~~~~~~~~~~~~~~~~~~
    accuracy         — fraction of rows with the correct label
    schema_validity  — fraction of rows that returned parseable {"label": ...}
    p95_seconds      — 95th-percentile end-to-end response time (conservative SLO proxy)
    goodput          — accepted outputs per second (correct AND within SLO latency)
    cost_per_accepted— estimated USD per accepted output (GPU or token billing)

    Concurrency model
    ~~~~~~~~~~~~~~~~~
    Uses a thread pool so the benchmark can saturate an API server and measure
    realistic throughput.  For the rules baseline, threads just add overhead
    (all work is in-process) but keep the code path identical.

    Cost estimation
    ~~~~~~~~~~~~~~~
    Two mutually exclusive billing models:
      --gpu-hour   : allocated GPU cost per hour × wall time ÷ 3600
                     (use for self-hosted vLLM where you pay for the GPU)
      --input-price / --output-price : per-million-token API prices
                     (use for hosted providers like OpenAI)
    Either way, cost is None if inputs are missing, not zero.
    """
    rows = read_jsonl(args.data)
    assert rows,                          'Dataset is empty'
    assert args.concurrency > 0,          '--concurrency must be ≥ 1'
    assert args.repeat > 0,               '--repeat must be ≥ 1'

    # Safety gate: prevent accidental charges from mis-configured scripts.
    # Remote calls must be explicitly opted into with --allow-remote.
    if args.mode == 'api' and not args.allow_remote:
        is_local = args.url.startswith(('http://127.0.0.1:', 'http://localhost:'))
        if not is_local:
            raise SystemExit(
                'Remote API calls require --allow-remote; charges may apply.'
            )

    # Repeat the dataset `args.repeat` times to build load volume.
    # For latency benchmarks keep repeat=1; for load tests use 20+.
    workload = rows * args.repeat

    print(f'Running {len(workload)} requests '
          f'(concurrency={args.concurrency}, repeat={args.repeat}) …')

    wall_start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        results = list(pool.map(lambda r: evaluate_row(r, args), workload))
    elapsed = time.perf_counter() - wall_start

    n = len(results)
    correct_count   = sum(r['correct'] for r in results)
    valid_count     = sum(r['valid']   for r in results)
    error_count     = sum(bool(r['error']) for r in results)
    latencies       = [r['seconds'] for r in results]

    # An "accepted" output is correct AND delivered within the SLO window.
    # Goodput = accepted / elapsed — the metric that ties quality to throughput.
    accepted = sum(
        r['correct'] and r['seconds'] <= args.slo
        for r in results
    )

    # --- Cost estimation -------------------------------------------------------
    cost: float | None = None

    if args.gpu_hour is not None:
        # GPU billing: pay for the wall-clock time the GPU was allocated,
        # regardless of whether it was busy or idle.
        cost = args.gpu_hour * elapsed / 3600

    elif (args.input_price is not None
          and args.output_price is not None
          and all(r['input_tokens'] is not None and r['output_tokens'] is not None
                  for r in results)):
        # Token billing: sum (input + output) tokens, convert from per-million.
        cost = sum(
            r['input_tokens']  * args.input_price
            + r['output_tokens'] * args.output_price
            for r in results
        ) / 1_000_000

    # ---------------------------------------------------------------------------
    # Build and persist the summary
    # ---------------------------------------------------------------------------
    summary = {
        'name':              args.name,
        'mode':              args.mode,
        'model':             args.model,
        # Hash the exact dataset file so multi-model comparisons can verify
        # they all ran on the same data version.
        'dataset_sha256':    hashlib.sha256(Path(args.data).read_bytes()).hexdigest(),
        'concurrency':       args.concurrency,
        'repeat':            args.repeat,
        'requests':          n,
        'elapsed_seconds':   elapsed,
        'accuracy':          correct_count / n,
        'schema_validity':   valid_count / n,
        'errors':            error_count,
        'p95_seconds':       percentile(latencies, 0.95),
        'requests_per_second': n / elapsed,
        'goodput':           accepted / elapsed,
        'accepted':          accepted,
        'slo_seconds':       args.slo,
        'estimated_cost':    cost,
        'cost_per_accepted': cost / accepted if (cost is not None and accepted) else None,
    }

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'summary.json').write_text(json.dumps(summary, indent=2))
    (out_dir / 'requests.jsonl').write_text(
        ''.join(json.dumps(r) + '\n' for r in results)
    )

    print(json.dumps(summary, indent=2))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Enterprise LLM Benchmark — generate data or run evaluation.'
    )
    subparsers = parser.add_subparsers(dest='cmd', required=True)

    # -- generate sub-command --------------------------------------------------
    subparsers.add_parser(
        'generate',
        help='Create data/train.jsonl, data/validation.jsonl, data/test.jsonl',
    )

    # -- run sub-command -------------------------------------------------------
    run_parser = subparsers.add_parser(
        'run',
        help='Evaluate a strategy against the test set',
    )

    # Identification
    run_parser.add_argument('--name',  default='rules',
                            help='Human-readable label for this run (shown in charts)')
    run_parser.add_argument('--mode',  default='rules',  choices=['rules', 'api'],
                            help='"rules" for keyword baseline; "api" for LLM endpoint')
    run_parser.add_argument('--model', default='',
                            help='Model identifier passed to the API (ignored for rules)')

    # API endpoint configuration
    run_parser.add_argument('--url', default='http://127.0.0.1:8000/v1',
                            help='Base URL of an OpenAI-compatible chat completions server')
    run_parser.add_argument('--key-env', default='OPENAI_API_KEY',
                            help='Name of the environment variable that holds the API key')
    run_parser.add_argument('--allow-remote', action='store_true',
                            help='Permit calls to non-localhost URLs (may incur charges)')

    # Dataset and output
    run_parser.add_argument('--data', default='data/test.jsonl',
                            help='Path to the JSONL file to evaluate against')
    run_parser.add_argument('--out',  default='runs/rules',
                            help='Directory for summary.json and requests.jsonl')

    # Load parameters
    run_parser.add_argument('--concurrency', type=int,   default=1,
                            help='Number of parallel request threads')
    run_parser.add_argument('--repeat',      type=int,   default=1,
                            help='How many times to repeat the dataset (increases load volume)')

    # SLO and cost parameters
    run_parser.add_argument('--slo',          type=float, default=5.0,
                            help='Latency SLO in seconds; responses over this do not count as accepted')
    run_parser.add_argument('--gpu-hour',     type=float, default=None,
                            help='Allocated GPU cost per hour (USD) for self-hosted serving')
    run_parser.add_argument('--input-price',  type=float, default=None,
                            help='Per-million input-token price (USD) for hosted API billing')
    run_parser.add_argument('--output-price', type=float, default=None,
                            help='Per-million output-token price (USD) for hosted API billing')

    args = parser.parse_args()

    if args.cmd == 'generate':
        generate()
    else:
        run(args)
