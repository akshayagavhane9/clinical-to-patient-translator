# src/train_lora.py
import argparse
import json
import os
from dataclasses import dataclass
from typing import List, Dict, Any

import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)
from peft import LoraConfig, get_peft_model
import textstat

# ---------------- Minimal SARI ----------------
def _ngrams(tokens: List[str], n: int):
    return set(tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1)) if n > 0 else set()

def _f1(p: float, r: float) -> float:
    return 0.0 if (p == 0 and r == 0) else (2 * p * r) / (p + r)

def _safe_div(num: int, den: int) -> float:
    return 1.0 if den == 0 else num / den

def _sentence_sari(orig: str, sys: str, refs: List[str], lowercase: bool = True, max_n: int = 4) -> float:
    if lowercase:
        orig = orig.lower()
        sys = sys.lower()
        refs = [r.lower() for r in refs]
    O = orig.split()
    S = sys.split()
    R_tok = [r.split() for r in refs]

    add_scores, keep_scores, del_scores = [], [], []
    for n in range(1, max_n + 1):
        O_n = _ngrams(O, n)
        S_n = _ngrams(S, n)
        R_n_list = [_ngrams(r, n) for r in R_tok]
        R_n_union = set().union(*R_n_list) if R_n_list else set()

        # ADD
        A_sys = S_n - O_n
        A_ref = R_n_union - O_n
        inter_add = len(A_sys & A_ref)
        p_add = _safe_div(inter_add, len(A_sys))
        r_add = _safe_div(inter_add, len(A_ref))
        add_scores.append(_f1(p_add, r_add))

        # KEEP
        K_sys = S_n & O_n
        K_ref = set()
        for R in R_n_list:
            K_ref |= (R & O_n)
        inter_keep = len(K_sys & K_ref)
        p_keep = _safe_div(inter_keep, len(K_sys))
        r_keep = _safe_div(inter_keep, len(K_ref))
        keep_scores.append(_f1(p_keep, r_keep))

        # DELETE
        D_sys = O_n - S_n
        D_ref = O_n - R_n_union
        inter_del = len(D_sys & D_ref)
        p_del = _safe_div(inter_del, len(D_sys))
        r_del = _safe_div(inter_del, len(D_ref))
        del_scores.append(_f1(p_del, r_del))

    add_mean = sum(add_scores) / len(add_scores)
    keep_mean = sum(keep_scores) / len(keep_scores)
    del_mean = sum(del_scores) / len(del_scores)
    return (add_mean + keep_mean + del_mean) / 3.0
# ---------------------------------------------

def auto_device():
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"

@dataclass
class Args:
    train_path: str
    val_path: str
    model_name: str
    output_dir: str
    lr: float
    epochs: int
    per_device_train_batch_size: int
    per_device_eval_batch_size: int
    grad_accum: int
    max_src_len: int
    max_tgt_len: int
    max_new_tokens: int
    lora_r: int
    lora_alpha: int
    lora_dropout: float
    num_beams: int
    eval_steps: int
    save_steps: int
    logging_steps: int
    device: str
    push_to_hub: bool
    hub_model_id: str

def main(cfg: Args):
    os.makedirs(cfg.output_dir, exist_ok=True)

    device = cfg.device if cfg.device in {"cpu", "mps"} else auto_device()

    tok = AutoTokenizer.from_pretrained(cfg.model_name)
    base_model = AutoModelForSeq2SeqLM.from_pretrained(cfg.model_name)

    # On Apple Silicon, keep model params in float16 to reduce memory;
    # DO NOT enable fp16 in TrainingArguments (Accelerate expects CUDA for fp16).
    if device == "mps":
        base_model = base_model.to(torch.float16)

    # LoRA
    lora = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        bias="none",
        task_type="SEQ_2_SEQ_LM",
        target_modules=["q", "v"],  # common T5 attention targets
    )
    model = get_peft_model(base_model, lora)
    model.print_trainable_parameters()

    # Load JSONL datasets
    data_files = {"train": cfg.train_path, "validation": cfg.val_path}
    raw = load_dataset("json", data_files=data_files)

    def extract_orig(full_input: str) -> str:
        if "Explain to a patient:" in full_input:
            parts = full_input.split("Explain to a patient:\n\n", 1)
            return parts[1] if len(parts) == 2 else full_input
        return full_input

    def preprocess(batch: Dict[str, Any]):
        inputs = batch["input"]
        targets = batch["target"]

        model_inputs = tok(
            inputs,
            max_length=cfg.max_src_len,
            truncation=True,
            padding="max_length",
        )
        # labels
        labels_enc = tok(
            text_target=targets,  # new API; avoids deprecation
            max_length=cfg.max_tgt_len,
            truncation=True,
            padding="max_length",
        )
        labels = labels_enc["input_ids"]
        labels = [[(lid if lid != tok.pad_token_id else -100) for lid in seq] for seq in labels]

        model_inputs["labels"] = labels
        model_inputs["orig_text"] = [extract_orig(x) for x in inputs]
        model_inputs["ref_text"] = targets
        return model_inputs

    cols = ["input_ids","attention_mask","labels","orig_text","ref_text"]
    train_ds = raw["train"].map(preprocess, batched=True, remove_columns=raw["train"].column_names).select_columns(cols)
    val_ds   = raw["validation"].map(preprocess, batched=True, remove_columns=raw["validation"].column_names).select_columns(cols)

    data_collator = DataCollatorForSeq2Seq(tok, model=model)

    def compute_metrics(eval_preds):
        preds, labels = eval_preds
        if isinstance(preds, tuple):
            preds = preds[0]
        decoded_preds = tok.batch_decode(preds, skip_special_tokens=True)
        labels = [[(lid if lid != -100 else tok.pad_token_id) for lid in seq] for seq in labels]
        decoded_labels = tok.batch_decode(labels, skip_special_tokens=True)

        sari_scores = []
        for orig, sys_out, ref in zip(val_ds["orig_text"], decoded_preds, decoded_labels):
            sari_scores.append(_sentence_sari(orig, sys_out, [ref], lowercase=True))
        sari = sum(sari_scores) / max(1, len(sari_scores))
        fkgl = sum(textstat.flesch_kincaid_grade(p) for p in decoded_preds) / max(1, len(decoded_preds))
        return {"sari": round(sari, 4), "fkgl": round(fkgl, 2)}

    args = Seq2SeqTrainingArguments(
        output_dir=cfg.output_dir,
        learning_rate=cfg.lr,
        num_train_epochs=cfg.epochs,
        per_device_train_batch_size=cfg.per_device_train_batch_size,
        per_device_eval_batch_size=cfg.per_device_eval_batch_size,
        gradient_accumulation_steps=cfg.grad_accum,
        evaluation_strategy="steps",
        eval_steps=cfg.eval_steps,
        save_strategy="steps",
        save_steps=cfg.save_steps,
        logging_steps=cfg.logging_steps,
        predict_with_generate=True,
        generation_max_length=cfg.max_new_tokens,
        generation_num_beams=cfg.num_beams,
        fp16=False,        # IMPORTANT: keep False on MPS; we already cast model to float16
        bf16=False,        # ensure accelerate doesn't try bf16 either
        dataloader_num_workers=0,
        report_to=["none"],  # switch to "tensorboard" if desired
        load_best_model_at_end=True,
        metric_for_best_model="sari",
        greater_is_better=True,
        push_to_hub=cfg.push_to_hub,
        hub_model_id=(cfg.hub_model_id if cfg.push_to_hub and cfg.hub_model_id else None),
    )

    # Move model to device
    model = model.to(device)

    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tok,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    train_result = trainer.train()
    trainer.save_model()
    metrics = train_result.metrics
    eval_metrics = trainer.evaluate()
    metrics.update({f"eval_{k}": v for k, v in eval_metrics.items()})

    with open(os.path.join(cfg.output_dir, "train_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train_path", type=str, default="data/processed/train.jsonl")
    p.add_argument("--val_path",   type=str, default="data/processed/validation.jsonl")
    p.add_argument("--model_name", type=str, default="google/flan-t5-small")
    p.add_argument("--output_dir", type=str, default="runs/flan-t5-small-lora-A")
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--epochs", type=int, default=1)  # start with 1 for sanity
    p.add_argument("--per_device_train_batch_size", type=int, default=1)
    p.add_argument("--per_device_eval_batch_size", type=int, default=2)
    p.add_argument("--grad_accum", type=int, default=8)
    p.add_argument("--max_src_len", type=int, default=512)
    p.add_argument("--max_tgt_len", type=int, default=192)
    p.add_argument("--max_new_tokens", type=int, default=160)
    p.add_argument("--lora_r", type=int, default=8)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lora_dropout", type=float, default=0.1)
    p.add_argument("--num_beams", type=int, default=2)
    p.add_argument("--eval_steps", type=int, default=200)
    p.add_argument("--save_steps", type=int, default=200)
    p.add_argument("--logging_steps", type=int, default=50)
    p.add_argument("--device", type=str, default="auto", help="'auto'|'cpu'|'mps'")
    p.add_argument("--push_to_hub", action="store_true")
    p.add_argument("--hub_model_id", type=str, default="")
    args = Args(**vars(p.parse_args()))
    main(args)
