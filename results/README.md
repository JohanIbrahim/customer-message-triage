# Evaluation Results

## Model Information

- Team: NULL
- Model version: V24
- Base model: unsloth/Llama-3.1-8B-Instruct
- Training method: QLoRA + SFT
- Training examples: 1,825

## Local Evaluation

Both models were evaluated using the same 50 test
cases from test_raw.jsonl with temperature set to 0.

| Metric | Base Model | V24 | Improvement |
|---|---:|---:|---:|
| Exact-match accuracy | 38% | 96% | +58 pp |
| Correct cases | 19/50 | 48/50 | +29 |
| Category accuracy | 90% | 100% | +10 pp |
| Urgency accuracy | 54% | 96% | +42 pp |
| Human accuracy | 52% | 98% | +46 pp |
| Human recall | 95% | 100% | +5 pp |
| Human precision | 44% | 95% | +51 pp |
| JSON-only compliance | 80% | 100% | +20 pp |
| Valid JSON | 100% | 100% | 0 pp |
| Standard cases | 40% | 97% | +57 pp |
| Hard cases | 35% | 95% | +60 pp |

## Lecturer Benchmark

| Metric | Base Model | V24 |
|---|---:|---:|
| Overall accuracy | 31% | 76% |
| Passing threshold | 75% | 75% |
| Assessment result | FAIL | PASS |

## Key Findings

- Fine-tuning improved local accuracy by 58 percentage points.
- Lecturer benchmark accuracy improved by 45 percentage points.
- Human escalation precision improved substantially.
- V24 achieved 100% category accuracy and JSON compliance
  on the local evaluation.
- Hard-case accuracy improved from 35% to 95%
  on the local evaluation.

## Evaluation Reports

### Base Model
- [Report](base/report.md)
- [Metrics](base/report.json)
- [Predictions](base/predictions.jsonl)

### Fine-Tuned Model V24
- [Report](v24/report.md)
- [Metrics](v24/report.json)
- [Predictions](v24/predictions.jsonl)

## Limitations

The local test dataset was used during model development
and is not an independent final benchmark.

The lecturer benchmark provides a separate assessment
of model performance.

Exported model inference testing remains pending.

## Published Model

https://huggingface.co/johanibrahim123/Llama-3.1-8B-Triage-NULL