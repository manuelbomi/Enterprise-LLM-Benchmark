"""
train.py — QLoRA Supervised Fine-Tuning on a Single GPU

OVERVIEW
--------
This script fine-tunes an instruction-tuned open-weight model (default:
Qwen/Qwen2.5-1.5B-Instruct) to specialise in the data-governance
classification task defined in bench.py.

Fine-tuning strategy: QLoRA (Quantized Low-Rank Adaptation)
------------------------------------------------------------
Full fine-tuning of even a 1.5-billion-parameter model requires tens of GBs
of GPU memory — impractical on a single consumer GPU.  QLoRA solves this by:

  1. QUANTIZATION  — load the frozen base model in 4-bit (NF4) precision,
                     reducing memory from ~3 GB (BF16) to ~1 GB.

  2. LOW-RANK ADAPTATION (LoRA) — add a small set of trainable weight
     matrices (rank-16) alongside the frozen attention layers.  Only these
     adapter weights (~0.5 % of total parameters) are updated during training.

  3. DOUBLE QUANTIZATION — quantise the 4-bit quantisation constants themselves,
                            saving another ~0.4 bits/parameter.

The result: a 1.5B model fine-tunes comfortably in ~6 GB VRAM with no
measurable quality loss vs. full BF16 fine-tuning on a narrow task like this.

After training, only the small adapter directory (~50 MB) needs to be saved
and deployed alongside the original base model — the base weights are unchanged.

LOSS MASKING (assistant-only loss)
-----------------------------------
The training objective should reward the model for generating the correct
JSON label, NOT for echoing back the system prompt or the user's question.
We achieve this by setting label=-100 for every token that belongs to the
prompt prefix; the HuggingFace Trainer ignores -100 tokens in the loss.

USAGE
-----
  # Install GPU dependencies first (see requirements-gpu.txt)
  pip install -r requirements-gpu.txt

  # Resolve an immutable model commit hash from Hugging Face before training
  # so your run is fully reproducible (the alias "main" can change over time).
  python train.py --revision <COMMIT_SHA> --steps 100

  # To use a different base model (must be a chat/instruct variant):
  python train.py --model google/gemma-2b-it --revision <COMMIT_SHA>

OUTPUTS
-------
  adapter/                 ← LoRA adapter weights (deploy alongside base model)
  adapter/training_log.json ← per-step loss and eval metrics
  adapter/base_revision.txt ← the base model commit this adapter was trained on
"""

import argparse
import json
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)

# Import the shared prompt constant and dataset reader from bench.py so the
# training and inference prompts are guaranteed to be identical.
from bench import SYSTEM, read_jsonl


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description='QLoRA fine-tuning for the data-governance classification task.'
    )
    parser.add_argument(
        '--model', default='Qwen/Qwen2.5-1.5B-Instruct',
        help='HuggingFace model ID of the instruction-tuned base model',
    )
    parser.add_argument(
        '--revision', required=True,
        help='Immutable git commit SHA from HuggingFace Hub (e.g. abc1234). '
             'Never use a mutable alias like "main" — it may point to a '
             'different checkpoint later and break reproducibility.',
    )
    parser.add_argument(
        '--out', default='adapter',
        help='Directory to save the LoRA adapter weights and training log',
    )
    parser.add_argument(
        '--steps', type=int, default=100,
        help='Total number of optimiser update steps. '
             'With batch=1 and accumulation=8, one step = 8 training rows. '
             'Monitor validation loss to detect overfitting.',
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# TOKENISATION
# ---------------------------------------------------------------------------

def encode_row(row: dict, tokenizer) -> dict:
    """
    Convert one training example into input_ids, attention_mask and labels.

    The key design decision here is PROMPT/RESPONSE BOUNDARY DETECTION:
    we tokenise the prompt-only prefix and the full sequence separately,
    then set label=-100 for the prefix so the model is only rewarded for
    predicting the JSON response, not for echoing the prompt.

    Why apply_chat_template instead of manual formatting?
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    Each instruction-tuned model uses a unique chat format (e.g. Qwen uses
    <|im_start|> tokens; Gemma uses <start_of_turn>).  apply_chat_template
    reads the model's tokenizer_config.json and uses the correct format
    automatically, ensuring training and serving use identical formatting.

    Sequence length guard
    ~~~~~~~~~~~~~~~~~~~~~
    The assert len(full) <= 512 hard-stops on accidental runaway tokenisation.
    If you switch to a model with a different vocabulary you may need to adjust
    this limit, but keep it ≤ the model's context window.
    """
    # Build the prompt-only prefix (system + user message, NO assistant response).
    # add_generation_prompt=True appends the assistant turn-start token so the
    # model knows it should begin generating its response.
    prompt_messages = [
        {'role': 'system', 'content': SYSTEM},
        {'role': 'user',   'content': row['prompt']},
    ]
    prefix_ids = tokenizer.apply_chat_template(
        prompt_messages,
        tokenize=True,
        add_generation_prompt=True,
    )

    # Build the full sequence including the ground-truth assistant response.
    full_ids = tokenizer.apply_chat_template(
        prompt_messages + [{'role': 'assistant', 'content': json.dumps({'label': row['label']})}],
        tokenize=True,
    )

    # Sanity checks:
    assert full_ids[:len(prefix_ids)] == prefix_ids, (
        'Chat template produced inconsistent prefix — check model compatibility'
    )
    assert len(full_ids) <= 512, (
        f'Tokenised length {len(full_ids)} exceeds 512 — shorten prompts or '
        'increase max_length'
    )

    # Mask the prompt prefix: -100 tells the Trainer to ignore these positions
    # in the cross-entropy loss.  The model only learns to predict the label.
    prompt_len = len(prefix_ids)
    labels = [-100] * prompt_len + full_ids[prompt_len:]

    return {
        'input_ids':      full_ids,
        'labels':         labels,
        'attention_mask': [1] * len(full_ids),
    }


# ---------------------------------------------------------------------------
# BATCHING
# ---------------------------------------------------------------------------

def collate_batch(rows: list[dict], tokenizer) -> dict[str, torch.Tensor]:
    """
    Pad a batch of variable-length sequences to the same length.

    Padding strategy
    ~~~~~~~~~~~~~~~~
    input_ids  → pad with tokenizer.pad_token_id (usually eos)
    labels     → pad with -100 (ignored in loss; padding positions don't
                 contribute to the gradient)
    attention_mask → pad with 0 (masked out by the attention mechanism)
    """
    max_len = max(len(r['input_ids']) for r in rows)
    return {
        key: torch.tensor([
            r[key] + [pad_value] * (max_len - len(r[key]))
            for r in rows
        ])
        for key, pad_value in [
            ('input_ids',      tokenizer.pad_token_id),
            ('labels',         -100),
            ('attention_mask', 0),
        ]
    }


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()

    # -- Verify CUDA is available before loading anything heavy ----------------
    assert torch.cuda.is_available(), (
        'CUDA GPU not found.  Run `nvidia-smi` to verify your driver, '
        'and ensure you installed a CUDA-compatible PyTorch build from '
        'https://pytorch.org/get-started/locally/'
    )

    # -- Tokenizer -------------------------------------------------------------
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)

    # Some models don't set a pad_token (e.g. older Llama variants).
    # Reusing eos_token is the standard workaround; it doesn't affect quality
    # because padding positions are masked in the attention and the loss.
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # -- Build datasets --------------------------------------------------------
    print('Encoding training set …')
    train_dataset = Dataset.from_list([
        encode_row(row, tokenizer)
        for row in read_jsonl('data/train.jsonl')
    ])

    print('Encoding validation set …')
    eval_dataset = Dataset.from_list([
        encode_row(row, tokenizer)
        for row in read_jsonl('data/validation.jsonl')
    ])

    # -- Load base model in 4-bit (NF4 double quantisation) --------------------
    # NF4 is superior to INT4 for normally-distributed weight tensors because
    # it uses a non-uniform quantisation grid optimised for that distribution.
    # Double quantisation quantises the 4-bit scaling factors themselves,
    # saving an additional ~0.4 bits/parameter with negligible quality impact.
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type='nf4',
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,  # BF16 compute for stability
    )

    print(f'Loading {args.model} @ {args.revision} in 4-bit …')
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        revision=args.revision,
        device_map={'': 0},            # place everything on GPU 0
        quantization_config=quantization_config,
    )

    # Disable KV-cache during training (incompatible with gradient checkpointing).
    model.config.use_cache = False

    # Prepare the quantised model for gradient computation.
    # This upcasts layer-norm and embedding weights to FP32 so gradients remain
    # numerically stable even though the linear layers run in 4-bit.
    model = prepare_model_for_kbit_training(model)

    # -- Attach LoRA adapter ---------------------------------------------------
    # We target q_proj and v_proj (query and value projection matrices in every
    # attention layer).  These two matrices have the strongest influence on
    # what the model attends to and how it transforms attended information —
    # exactly the behaviour we want to specialise.
    #
    # r=16 (rank) controls adapter capacity.  Higher rank = more parameters =
    # better fit but higher overfitting risk.  For a 6-label task, 16 is ample.
    # lora_alpha=32 sets the effective learning rate scaling (alpha/r = 2.0).
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=['q_proj', 'v_proj'],
        task_type='CAUSAL_LM',
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()   # sanity-check: should be ~0.5 % of total

    # -- Training configuration ------------------------------------------------
    training_args = TrainingArguments(
        output_dir=args.out,
        max_steps=args.steps,

        # Effective batch size = per_device_train_batch_size × gradient_accumulation_steps
        # = 1 × 8 = 8 rows per update.  Using accumulation instead of batch_size=8
        # avoids OOM on 8 GB VRAM because only one sequence is in memory at a time.
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,

        learning_rate=2e-4,
        bf16=True,                        # BF16 compute — requires Ampere GPU or newer

        # Gradient checkpointing trades recomputation for memory:
        # activations are discarded during the forward pass and recomputed
        # during the backward pass, roughly halving activation memory.
        gradient_checkpointing=True,

        eval_strategy='steps',
        eval_steps=25,
        logging_steps=10,
        save_steps=50,
        report_to='none',                 # disable W&B / TensorBoard by default
        seed=42,
    )

    def _collate(rows):
        return collate_batch(rows, tokenizer)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=_collate,
    )

    # -- Train -----------------------------------------------------------------
    print('Starting training …')
    trainer.train()

    # -- Save adapter and provenance metadata ----------------------------------
    print(f'Saving adapter to {args.out}/ …')
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)

    # Persist the training log and base revision so this adapter is fully
    # reproducible: given the same dataset hash and base revision you can
    # recreate it exactly.
    Path(args.out, 'training_log.json').write_text(
        json.dumps(trainer.state.log_history, indent=2)
    )
    Path(args.out, 'base_revision.txt').write_text(args.revision)

    print('Done.  Adapter saved.')


if __name__ == '__main__':
    main()
