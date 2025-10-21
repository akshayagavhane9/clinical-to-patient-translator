🧠 Clinical-to-Patient Language Translator

Fine-Tuning a Large Language Model — Assignment Submission

1️⃣ Assignment Overview

This project fine-tunes a pre-trained Large Language Model (Flan-T5) to convert clinical/medical abstracts into patient-friendly summaries.
It aligns with all eight functional requirements (80 pts) and the 20 pt Quality Score defined in the course rubric.

2️⃣ Motivation

Patients often struggle to understand complex medical research.
This model bridges that gap — translating clinical language into clear, accessible English while preserving factual accuracy.

3️⃣ Environment Setup

Python: 3.11 (Apple Silicon compatible)
Virtual Env: .venv
Frameworks:

torch==2.9.0
transformers==4.44.2
datasets==2.20.0
evaluate==0.4.2
textstat==0.7.4
peft==0.11.1 (for LoRA fine-tuning)
accelerate==0.34.2

Commands Used
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip wheel setuptools
pip install "torch==2.9.0" "transformers==4.44.2" "tokenizers==0.19.1" \
            "datasets==2.20.0" "evaluate==0.4.2" "textstat==0.7.4" \
            "accelerate==0.34.2" "peft==0.11.1"


✅ Environment Ready

4️⃣ Dataset Preparation (Checkpoint 1 – 12 pts)

| Task                          | Points | Status                                |
| ----------------------------- | ------ | ------------------------------------- |
| Selection of domain dataset   | 3      | ✅ BioLaySumm 2025 (PLOS subset)       |
| Preprocessing + cleaning      | 3      | ✅ Token cleanup, removal of null rows |
| Proper split (train/val/test) | 3      | ✅ 80 / 10 / 10 split                  |
| Formatting for fine-tuning    | 3      | ✅ JSONL (article → summary pairs)     |

Output Artifacts
data/
 └── processed/
      ├── train.jsonl
      ├── validation.jsonl
      ├── test.jsonl
      └── _prep_report.json


train.jsonl / validation.jsonl / test.jsonl — cleaned and tokenized pairs of
{ "article": "<clinical_text>", "summary": "<patient_friendly_text>" }

_prep_report.json — metadata: dataset sizes, cleaning stats, token distribution, etc.

5️⃣ Model Selection & Baseline (Checkpoint 2 – 10 pts)

**Choice:** `google/flan-t5-small`  
**Rationale:** Instruction-tuned, compact (fits M1/M2/M3 memory), strong zero-shot generalization; ideal starter for LoRA PEFT on Mac.

**Baseline Evaluation (Validation slice n=100)**
- **SARI:** `0.356`
- **Avg FKGL:** `14.76`
- **Device:** `mps` (Apple Silicon)
- **Artifacts:**
  - `outputs/baseline_predictions.jsonl`
  - `outputs/baseline_metrics.json`

**Interpretation:**  
- SARI≈0.36 indicates limited simplification versus references (expected for zero-shot).  
- FKGL≈14.8 implies the outputs read at ~college level—**too complex for patients**.  
- This creates a clear target for fine-tuning: **increase SARI** (better add/keep/delete) and **lower FKGL** (simpler language) while preserving meaning.

---
