# Enterprise open-weight LLM engineering benchmark

**Status: CPU baseline verified; GPU training, model comparisons and load tests pending.** This is an independent synthetic-data lab that attempts to answer the quality comparison and productivity questions between a fine-tuned open weight model and a hosted frontier model

============================================================================================
============================================================================================
============================================================================================

![Architecture](docs/images/architecture.png)

## Research question
Can an adapted small model meet the same task-quality and latency requirements as a hosted frontier model at lower cost per accepted output? Include a rules baseline: on this deliberately simple vocabulary it already achieves 100%, so there is no justification for an LLM on this fixture alone. Extend with independently reviewed ambiguous descriptions, unseen synonyms, policy conflicts and adversarial inputs before making a commercial decision.

## Quick start (Linux / WSL)
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m unittest discover -s tests
python bench.py generate
python bench.py run
pip install matplotlib
python report.py runs/rules/summary.json
```
The generated dataset contains 720 training, 60 validation and 120 test examples. Templates are split by wording family, but vocabulary is shared: this is a smoke dataset, not a robust generalization benchmark. Labels are fictional policy categories, not legal determinations. Never use the model as an authorization authority.

![Recorded CPU baseline](docs/images/results.png)

The figure contains actual CPU rules measurements from the packaging environment, not LLM results. Cost was not measured. Raw evidence is in `docs/baseline/`.

## GPU training (experimental)
Install a CUDA-compatible PyTorch build for your driver from https://pytorch.org/get-started/locally/ then install `requirements-gpu.txt`. Run `nvidia-smi` and verify CUDA and BF16 support. Default Qwen2.5-1.5B-Instruct is selected for modest VRAM; check its license and resolve the immutable model commit from Hugging Face before running. Gemma or an existing adapter can be used if chat template, architecture and base revision match. The default targets q_proj/v_proj; compare ranks and target modules on validation only.
```bash
pip install -r requirements-gpu.txt
python train.py --revision YOUR_MODEL_COMMIT --steps 100
```
NF4 double quantization, rank 16, alpha 32, assistant-only loss, batch 1, accumulation 8, BF16 and checkpointing. No guarantee of fitting 8 GB; reduce sequence length or use a larger GPU if needed. Save `pip freeze`, `nvidia-smi`, training logs, model revision and dataset hashes. Training has not been executed in this environment.

## Serving and comparison
Use a separate environment for vLLM (see https://docs.vllm.ai/). Start a base endpoint, then an adapter endpoint using the same base revision. Example commands, subject to installed vLLM version and available GPU memory:
```bash
vllm serve Qwen/Qwen2.5-1.5B-Instruct --revision YOUR_MODEL_COMMIT --host 127.0.0.1 --port 8000 --max-model-len 512 --gpu-memory-utilization 0.85
# Stop base server before starting this on a single GPU:
vllm serve Qwen/Qwen2.5-1.5B-Instruct --revision YOUR_MODEL_COMMIT --host 127.0.0.1 --port 8000 --max-model-len 512 --enable-lora --lora-modules tuned=./adapter --max-lora-rank 16 --gpu-memory-utilization 0.85
```
If BF16 serving does not fit, use a compatible quantized checkpoint and document precision differences. Existing PEFT adapters can be served the same way after checking compatibility. These commands are untested here. For each endpoint warm up separately (discard warm-up results), then run:
```bash
python bench.py run --mode api --model Qwen/Qwen2.5-1.5B-Instruct --name base --out runs/base --concurrency 1 --gpu-hour 1.20
python bench.py run --mode api --model tuned --name tuned --out runs/tuned --concurrency 1 --gpu-hour 1.20
# Explicitly opt in to paid remote calls; set OPENAI_API_KEY in your shell securely.
python bench.py run --mode api --allow-remote --url https://api.openai.com/v1 --model YOUR_SUPPORTED_FRONTIER_MODEL --name frontier --out runs/frontier --input-price 3 --output-price 15
python report.py runs/rules/summary.json runs/base/summary.json runs/tuned/summary.json runs/frontier/summary.json
```
Prices above are illustrative, not vendor quotes. Select a chat-completions model supporting temperature and max_tokens, or adapt the request parameters consistently and document changes. No retries are performed; failed calls count as incorrect. Missing usage makes API cost unavailable. GPU cost uses elapsed wall time and total hourly allocation; excludes idle time outside run, training, hosting overhead and labor. API cost excludes failed calls with unreported usage, caching discounts and ancillary charges.

## Load protocol
Run each model at concurrency 1, 2, 4, 8 and 16 with distinct output directories and `--repeat 20` or more. For a sustained test increase repeats until at least 30 minutes elapsed; repeat three times and retain all raw results. This is closed-loop load, not fixed arrival rate; repeated prompts may benefit caching. Report cache configuration, hardware, request lengths, error rate, p95, throughput and goodput. Sample GPU utilization with `nvidia-smi --query-gpu=timestamp,utilization.gpu,memory.used --format=csv -l 1` in a separate terminal. This client measures complete response latency, not TTFT or inter-token latency. Use vLLM streaming benchmarks for those metrics. No real enterprise traffic is included.

See [evaluation protocol](docs/EVALUATION.md) for release criteria and interview guidance.
"# Enterprise-LLM-Benchmark" 
