# src/eval_baseline.py
import argparse
import json
import os
from typing import List, Set, Tuple

import torch
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import textstat


# -----------------------------
# Minimal SARI (Xu et al., 2016)
# -----------------------------
def _ngrams(tokens: List[str], n: int) -> Set[Tuple[str, ...]]:
    return set(tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)) if n > 0 else set()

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

        # ADD: n-grams added by system vs added by refs
        A_sys = S_n - O_n
        A_ref = R_n_union - O_n
        inter_add = len(A_sys & A_ref)
        p_add = _safe_div(inter_add, len(A_sys))
        r_add = _safe_div(inter_add, len(A_ref))
        add_scores.append(_f1(p_add, r_add))

        # KEEP: n-grams kept by system vs kept by refs
        K_sys = S_n & O_n
        K_ref = set()
        for R in R_n_list:
            K_ref |= (R & O_n)
        inter_keep = len(K_sys & K_ref)
        p_keep = _safe_div(inter_keep, len(K_sys))
        r_keep = _safe_div(inter_keep, len(K_ref))
        keep_scores.append(_f1(p_keep, r_keep))

        # DELETE: n-grams deleted by system vs should be deleted (not in any ref)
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

def corpus_sari(orig_sents: List[str], sys_sents: List[str], refs_sents: List[List[str]], lowercase: bool = True, max_n: int = 4) -> float:
    assert len(orig_sents) == len(sys_sents) == len(refs_sents)
    scores = [
        _sentence_sari(o, s, r, lowercase=lowercase, max_n=max_n)
        for o, s, r in zip(orig_sents, sys_sents, refs_sents)
    ]
    return sum(scores) / len(scores) if scores else 0.0
# -----------------------------


def pick_device() -> str:
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main(
    val_path: str,
    model_name: str = "google/flan-t5-small",
    n: int = 100,
    out_dir: str = "outputs",
    max_src_len: int = 512,
    max_new_tokens: int = 180,
    num_beams: int = 4,
):
    os.makedirs(out_dir, exist_ok=True)
    device = pick_device()

    # Load tokenizer/model
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    model.to(device)
    model.eval()

    # ---- Fixed dataset slicing: use .select(range(n)) instead of [:n] ----
    raw = load_dataset("json", data_files={"val": val_path})["val"]
    if n is not None and n > 0:
        n = min(n, len(raw))
        ds = raw.select(range(n))   # returns a Dataset to iterate row-by-row
    else:
        ds = raw

    # Prepare sources and references
    sources_for_metric: List[str] = []
    inputs_for_model: List[str] = []
    refs: List[str] = []

    for rec in ds:
        full_input = rec["input"]
        # Extract the raw clinical text for SARI "orig"
        if "Explain to a patient:" in full_input:
            parts = full_input.split("Explain to a patient:\n\n", 1)
            orig = parts[1] if len(parts) == 2 else full_input
        else:
            orig = full_input

        sources_for_metric.append(orig)
        inputs_for_model.append(full_input)   # keep instruction for generation
        refs.append(rec["target"])

    ref_list = [[r] for r in refs]  # SARI expects list of list

    # Generate predictions
    preds: List[str] = []
    for text in inputs_for_model:
        enc = tok(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=max_src_len,
        )
        enc = {k: v.to(device) for k, v in enc.items()}
        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                num_beams=num_beams,
            )
        pred = tok.decode(out[0], skip_special_tokens=True)
        preds.append(pred)

    # Metrics
    sari = corpus_sari(
        orig_sents=sources_for_metric,
        sys_sents=preds,
        refs_sents=ref_list,
    )
    fkgl = sum(textstat.flesch_kincaid_grade(p) for p in preds) / len(preds)

    # Save predictions
    pred_path = os.path.join(out_dir, "baseline_predictions.jsonl")
    with open(pred_path, "w", encoding="utf-8") as f:
        for inp, ref, pr in zip(inputs_for_model, refs, preds):
            f.write(json.dumps({"input": inp, "target": ref, "prediction": pr}, ensure_ascii=False) + "\n")

    # Save metrics
    metrics = {
        "baseline_model": model_name,
        "n": len(preds),
        "SARI": round(sari, 3),
        "Avg_FKGL": round(fkgl, 2),
        "device": device,
        "params": {
            "max_src_len": max_src_len,
            "max_new_tokens": max_new_tokens,
            "num_beams": num_beams,
        },
        "data_path": val_path,
        "predictions_path": pred_path,
    }
    metrics_path = os.path.join(out_dir, "baseline_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # Also print to console
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Evaluate zero-shot baseline on validation split.")
    ap.add_argument("--val_path", type=str, default="data/processed/validation.jsonl")
    ap.add_argument("--model_name", type=str, default="google/flan-t5-small")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--out_dir", type=str, default="outputs")
    ap.add_argument("--max_src_len", type=int, default=512)
    ap.add_argument("--max_new_tokens", type=int, default=180)
    ap.add_argument("--num_beams", type=int, default=4)
    args = ap.parse_args()
    main(**vars(args))
