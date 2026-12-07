"""Single GPU QLoRA SFT; assistant-only loss, no silent truncation."""
import argparse, json
from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, Trainer, TrainingArguments
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from datasets import Dataset
from bench import SYSTEM, read
p=argparse.ArgumentParser(); p.add_argument('--model',default='Qwen/Qwen2.5-1.5B-Instruct'); p.add_argument('--revision',required=True); p.add_argument('--out',default='adapter'); p.add_argument('--steps',type=int,default=100); a=p.parse_args()
assert torch.cuda.is_available(), 'CUDA required'
tok=AutoTokenizer.from_pretrained(a.model,revision=a.revision)
if tok.pad_token is None: tok.pad_token=tok.eos_token
# Use identical chat formatting for training and serving.
def encode(row):
    messages=[{'role':'system','content':SYSTEM},{'role':'user','content':row['prompt']}]
    prefix=tok.apply_chat_template(messages,tokenize=True,add_generation_prompt=True)
    full=tok.apply_chat_template(messages+[{'role':'assistant','content':json.dumps({'label':row['label']})}],tokenize=True)
    assert full[:len(prefix)]==prefix and len(full)<=512
    return {'input_ids':full,'labels':[-100]*len(prefix)+full[len(prefix):],'attention_mask':[1]*len(full)}
def collate(rows):
    length=max(len(r['input_ids']) for r in rows)
    return {k:torch.tensor([r[k]+[pad]*(length-len(r[k])) for r in rows]) for k,pad in [('input_ids',tok.pad_token_id),('labels',-100),('attention_mask',0)]}
model=AutoModelForCausalLM.from_pretrained(a.model,revision=a.revision,device_map={'':0},quantization_config=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16))
model=prepare_model_for_kbit_training(model); model.config.use_cache=False
model=get_peft_model(model,LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,target_modules=['q_proj','v_proj'],task_type='CAUSAL_LM')); model.print_trainable_parameters()
trainer=Trainer(model=model,args=TrainingArguments(output_dir=a.out,max_steps=a.steps,per_device_train_batch_size=1,gradient_accumulation_steps=8,learning_rate=2e-4,bf16=True,gradient_checkpointing=True,eval_strategy='steps',eval_steps=25,logging_steps=10,save_steps=50,report_to='none',seed=42),train_dataset=Dataset.from_list([encode(r) for r in read('data/train.jsonl')]),eval_dataset=Dataset.from_list([encode(r) for r in read('data/validation.jsonl')]),data_collator=collate)
trainer.train(); model.save_pretrained(a.out); tok.save_pretrained(a.out); Path(a.out,'training_log.json').write_text(json.dumps(trainer.state.log_history,indent=2)); Path(a.out,'base_revision.txt').write_text(a.revision)
