# src/prepare_data.py
import re, json, os, unicodedata, argparse, random
from collections import Counter
from datasets import load_dataset

SEED = 42
random.seed(SEED)

# Sections to trim off from article tails
SECTION_HEADERS = [
    r"\breferences\b", r"\backnowledg(e)?ments\b", r"\bfunding\b",
    r"\bconflict\s+of\s+interest(s)?\b", r"\bdata\s+availability\b"
]

def strip_sections(t: str) -> str:
    pat = re.compile(r"\n\s*(%s)\s*[:\n]" % "|".join(SECTION_HEADERS), flags=re.I)
    m = pat.search(t)
    return t[:m.start()].strip() if m else t

def rm_inline_cites(t: str) -> str:
    # Remove [1], [1,2], (Smith 2021), (Smith et al., 2021)
    t = re.sub(r"\[\s*\d+(?:\s*,\s*\d+)*\s*\]", "", t)
    t = re.sub(r"\(\s*[A-Z][A-Za-z\-\s]+(?:et al\.)?,?\s*\d{4}[^\)]*\)", "", t)
    return t

def rm_markup(t: str) -> str:
    # Drop HTML/LaTeX-ish markup and figure/table callouts
    t = re.sub(r"<[^>]+>", " ", t)
    t = re.sub(r"(Figure|Fig\.|Table)\s*\d+[^\n]*", " ", t, flags=re.I)
    t = re.sub(r"\\(cite|ref|section)\{[^}]*\}", " ", t)
    return t

def norm_ws(t: str) -> str:
    t = unicodedata.normalize("NFC", t).replace("\u00A0", " ")
    t = re.sub(r"[ \t]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    return t.strip()

def tidy_punct(t: str) -> str:
    t = re.sub(r"\s+([,.;:!?])", r"\1", t)
    t = re.sub(r"([,.;:!?])([^\s])", r"\1 \2", t)
    t = re.sub(r"([!?]){2,}", r"\1", t)
    return t

def clean(x: str) -> str:
    if not x: return ""
    x = strip_sections(x)
    x = rm_inline_cites(x)
    x = rm_markup(x)
    x = norm_ws(x)
    x = tidy_punct(x)
    return x

def valid(src, tgt, min_s=40, min_t=20, max_s=6000, max_t=2000):
    sl, tl = len(src.split()), len(tgt.split())
    return (min_s <= sl <= max_s) and (min_t <= tl <= max_t) and (src.lower() != tgt.lower())

def save_jsonl(path: str, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

def stats(name, rows):
    Ls = [len(r["input"].split()) for r in rows]
    Lt = [len(r["target"].split()) for r in rows]
    p95 = lambda L: (sorted(L)[int(0.95*len(L))-1] if L else 0)
    return {
        "split": name, "count": len(rows),
        "src_avg_tok": round(sum(Ls)/max(1,len(Ls)),1), "src_p95": p95(Ls),
        "tgt_avg_tok": round(sum(Lt)/max(1,len(Lt)),1), "tgt_p95": p95(Lt)
    }

def main(out_dir="data"):
    print("Loading BioLaySumm (PLOS) ...")
    ds = load_dataset("BioLaySumm/BioLaySumm2025-PLOS")
    seen = set()
    drops = Counter()
    reports = []

    for split in ["train", "validation", "test"]:
        rows = []
        for i, ex in enumerate(ds[split]):
            src = clean(ex.get("article") or ex.get("source") or "")
            tgt = clean(ex.get("summary") or ex.get("target") or "")
            if not valid(src, tgt):
                drops["length/empty"] += 1
                continue
            h = hash(src[:1000] + "||" + tgt[:1000])
            if h in seen:
                drops["dedupe"] += 1
                continue
            seen.add(h)
            rows.append({
                "input": f"Explain to a patient:\n\n{src}",
                "target": tgt,
                "meta": {"id": str(ex.get("id", f"{split}-{i}")),
                         "source": "BioLaySumm-PLOS", "split": split}
            })

        random.Random(SEED).shuffle(rows)
        out = os.path.join(out_dir, "processed", f"{split}.jsonl")
        save_jsonl(out, rows)
        rep = stats(split, rows)
        reports.append(rep)
        print(f"[{split}] {rep}")

    with open(os.path.join(out_dir, "processed", "_prep_report.json"), "w", encoding="utf-8") as f:
        json.dump({"reports": reports, "drops": dict(drops)}, f, indent=2, ensure_ascii=False)
    print("Drop summary:", dict(drops))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", type=str, default="data")
    args = ap.parse_args()
    main(args.out_dir)
