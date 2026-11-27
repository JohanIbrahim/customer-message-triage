# Llama-3.1-8B-Triage-NULL: Customer-Message Triage

**Built with Llama** · **Team NULL** · SHRDC Generative AI training project

A multilingual customer-message triage model fine-tuned from Llama 3.1 8B Instruct using supervised fine-tuning (SFT) and QLoRA in Unsloth Studio. This repository documents the selected V24 release.

**Published model:** [johanibrahim123/Llama-3.1-8B-Triage-NULL on Hugging Face](https://huggingface.co/johanibrahim123/Llama-3.1-8B-Triage-NULL)

## Contents

- [Overview](#overview)
- [Results](#results)
- [Quick start](#quick-start)
- [Dataset](#dataset)
- [Training](#training)
- [Evaluation](#evaluation)
- [Repository structure](#repository-structure)
- [Limitations](#limitations)
- [License](#license)

## Overview

The model classifies customer messages from a fictional Malaysian online shop. It assigns a category, urgency level and human-escalation flag to help customer-service teams prioritize complaints. It returns structured JSON instead of answering or resolving the complaint directly.

**Example input**

```text
My parcel was supposed to arrive last week, but I still haven't received it.
```

**Expected output (illustrative)**

```json
{"category":"delivery","urgency":"medium","needs_human":false}
```

| Field | Allowed values |
|---|---|
| `category` | delivery, refund_return, product_fault, payment_billing, account_access, general_enquiry |
| `urgency` | low, medium, high |
| `needs_human` | true, false |

The decision rules are described in the course [labelling guide](data/LABELING_GUIDE.md).

## Results

### Local evaluation (50 cases)

Both models were evaluated using the same course test dataset, original system prompt and temperature of zero. Exact match requires all three classification fields to be correct.

| Metric | Untuned base | V24 | Improvement |
|---|---:|---:|---:|
| **Exact-match accuracy** | **38%** | **96%** | **+58 pp** |
| Correct cases | 19/50 | 48/50 | +29 |
| Category accuracy | 90% | 100% | +10 pp |
| Urgency accuracy | 54% | 96% | +42 pp |
| Human escalation accuracy | 52% | 98% | +46 pp |
| Human escalation recall | 95% | 100% | +5 pp |
| Human escalation precision | 44% | 95% | +51 pp |
| JSON-only compliance | 80% | 100% | +20 pp |
| Valid JSON and correct shape | 100% | 100% | 0 pp |
| Standard cases (30) | 40% | 97% | +57 pp |
| Hard cases (20) | 35% | 95% | +60 pp |

![Base model versus V24 local evaluation](assets/comparison.jpeg)

### Lecturer benchmark (separate evaluation)

The lecturer benchmark has 100 customer messages: 24 standard and 76 hard. They are in English, Malay, Chinese, Tamil, German and code-switched text. All three fields must be correct for a message to score. A missing or unreadable answer counts as wrong on every field.

| Model | Overall score | Result (75% threshold) |
|---|---:|---|
| Untuned base | 31% (31/100) | FAIL |
| V24 | **76%** (76/100) | **PASS** |

V24 improved by 45 percentage points on the lecturer's benchmark. These scores are not the local evaluation scores above. Both evaluations were consulted during development; neither should be interpreted as a fresh independent final test.

#### Untuned base model: field-level scorecard

From the lecturer's baseline scorecard. The base model was `llama3.1:latest` (8B, 4-bit) run in Ollama at temperature 0, with the project's system prompt and no examples. V24's field-level metrics on this benchmark have not been recorded.

| Metric | All (100) | Standard (24) | Hard (76) |
|---|---:|---:|---:|
| **All three fields correct** | **31%** | **33%** | **30%** |
| Category accuracy | 84% | 71% | 88% |
| Urgency accuracy | 40% | 38% | 41% |
| Human escalation accuracy | 59% | 58% | 59% |
| Human escalation recall | 95% | 87% | 98% |
| Human escalation precision | 58% | 62% | 57% |
| Valid JSON and correct shape | 99% | 100% | 99% |
| JSON-only compliance | 9% | 8% | 9% |

The baseline already chose the right category most of the time. It failed mainly on urgency and escalation: it labelled 79 of the 100 messages `high` and flagged roughly 9 in 10 for a human, so it caught nearly every real escalation but only 58% of its flags were needed. It also rarely gave clean output: 91 of 100 answers were wrapped in Markdown code fences, and one multi-issue message (Q001) produced three separate JSON objects. One message is 1 point overall and about 4 points in the standard group, so differences of a few points can be luck. The scorecard is one run of one build of the base model.

## Quick start

### Unsloth Studio

1. Open Model Hub and select **All formats**.
2. Search for `johanibrahim123/Llama-3.1-8B-Triage-NULL` and download the adapter.
3. Load the adapter with its compatible base model in a new chat.
4. Use [the original system prompt](data/system_prompt.txt), temperature 0 and a maximum of 120 new tokens.
5. Enter a customer message and inspect the JSON output.

Model discovery and download were verified in Studio. Inference from the downloaded adapter still needs verification. The released adapter requires the original base model; it is not a standalone 8B model.

### Python with Unsloth

In an environment with Unsloth installed and a compatible NVIDIA GPU, download the adapter:

```bash
pip install -U huggingface_hub
hf download johanibrahim123/Llama-3.1-8B-Triage-NULL --local-dir model
```

```python
from pathlib import Path
from unsloth import FastLanguageModel

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="model", max_seq_length=2048, load_in_4bit=True
)
FastLanguageModel.for_inference(model)
messages = [
    {"role": "system", "content": Path("data/system_prompt.txt").read_text(encoding="utf-8").strip()},
    {"role": "user", "content": "My parcel has not arrived."},
]
inputs = tokenizer.apply_chat_template(
    messages, tokenize=True, add_generation_prompt=True,
    return_tensors="pt"
).to(model.device)
outputs = model.generate(input_ids=inputs, max_new_tokens=120, do_sample=False)
print(tokenizer.decode(outputs[0][inputs.shape[1]:], skip_special_tokens=True))
```

This Python example is provided for reproduction and has not been independently executed against the published adapter. Base-model access and compatible package versions may be required. See [serving instructions](serving/README.md).

## Dataset

| File | Examples | Source / purpose |
|---|---:|---|
| `data/train_sft_v24.jsonl` | 1,825 | Final SFT dataset: course examples and synthetic augmentation |
| `data/train_raw.jsonl` | 157 | Original labelled course training examples |
| `data/data_starter.xlsx` | 50 | Additional course training examples / template |
| `data/test_raw.jsonl` | 50 | Original course evaluation set; not training data; publish only with permission |
| Lecturer benchmark | 100 | Separate instructor evaluation (24 standard, 76 hard); not distributed here |

The training set contains English, Malay, code-switched messages and examples in additional languages. Synthetic augmentation focuses on category boundaries, urgency, conditional escalation, multi-issue complaints and multilingual phrasing. Native-speaker and independent semantic review is incomplete.

### Training label distribution

| Category | Count |
|---|---:|
| delivery | 303 |
| refund_return | 299 |
| product_fault | 313 |
| payment_billing | 318 |
| account_access | 293 |
| general_enquiry | 299 |
| **Total** | **1,825** |

| Urgency | Count | Human escalation | Count |
|---|---:|---|---:|
| low | 440 | false | 1,102 |
| medium | 918 | true | 723 |
| high | 467 | | |

The SFT file uses JSON Lines, with one `messages` array containing system, user and assistant roles per record. The assistant response contains the serialized JSON labels. The file has 1,825 records, the original system prompt is preserved, and no exact case-insensitive, trimmed message overlap with the 50 local test messages was found. This check does not establish the absence of semantic near-duplicates or prove label correctness.

## Training

### Method and justification

| Method | Advantages | Trade-offs | Selected |
|---|---|---|---|
| Full fine-tuning | Updates all model parameters | High GPU memory and storage requirements | No |
| LoRA with non-quantized base | Parameter-efficient adapters | Higher base-model memory than 4-bit loading | No |
| QLoRA + SFT | 4-bit base, lightweight adapters, direct supervision on JSON labels | Quantization trade-offs and limited adapter capacity | Yes |

QLoRA enables training an 8B instruction model within the available GPU memory. SFT is appropriate because the training examples provide explicit target labels for each customer message. Llama 3.1 8B Instruct was chosen as a practical instruction-following base for multilingual text classification. The exported adapter is approximately 336 MB, making distribution easier than publishing full model weights.

### Settings

| Setting | Value |
|---|---|
| Base model | `unsloth/Llama-3.1-8B-Instruct` |
| Method | QLoRA + supervised fine-tuning |
| Training quantization | 4-bit |
| Tool | Unsloth Studio |
| Epochs | 3 |
| Training steps | Approximately 687 (from training graph) |
| Learning rate | 0.0002 |
| Batch size / gradient accumulation | 2 / 4 |
| Effective batch size | 8 |
| LoRA rank / alpha | 32 / 32 |
| LoRA dropout / bias | 0.0 / none |
| Target modules | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj |
| Maximum training sequence length | 2048 |
| Optimizer | AdamW 8-bit |
| Learning-rate schedule | Linear |
| Weight decay | 0.001 |
| Loss supervision | Assistant completions only |
| Hardware | GrafiLab NVIDIA L4, approximately 22 GiB available VRAM |
| PEFT version | 0.18.1 (exported config) |
| Export | LoRA Only; checkpoint `1795748341` |

See [training configuration](config/training_config.yaml). Adapter rank, alpha, dropout, bias and target modules were verified in the exported `adapter_config.json`. Other settings reflect the recorded experiment configuration and should be checked against the original run. Exact training duration, random seed and full software versions are not recorded. The exported checkpoint number should be matched to the lecturer's scored run before hand-in.

### Training curves

![V24 training loss](assets/training_loss.jpeg)
![Gradient norm](assets/gradient_norm.jpeg)
![Learning rate](assets/learning_rate.jpeg)

Training loss dropped rapidly and stabilized near zero; the graph displays an average of 0.0134. Gradient norm generally decreased, with occasional spikes. The learning rate decayed approximately linearly following the initial warmup.

**Evaluation loss was not configured during training.** No validation-loss curve was recorded. Low training loss indicates successful optimization on the training data but does not establish generalization or rule out overfitting. Performance was measured separately after training, as reported above.

### Reproduce

1. Install Unsloth Studio on a compatible GPU environment.
2. Load the original base model and the V24 SFT dataset.
3. Apply the settings in `config/training_config.yaml` and enable assistant-only training.
4. Train from the original base model and export the LoRA adapter.
5. Evaluate using the same system prompt and evaluation data.

Exact replication is not guaranteed without the original seed, package versions and full run metadata.

## Evaluation

The course evaluator sends each test message to an OpenAI-compatible inference endpoint and scores its prediction. Set the API URL, API key and model identifier privately in Windows CMD. Do not commit credentials or private endpoints.

```cmd
python scripts/auto_eval.py --test data/test_raw.jsonl --openai-url "%UNSLOTH_API_URL%" --model "%MODEL_ID%" --api-key "%UNSLOTH_API_KEY%" --out results/v24
```

Repeat for the untuned base model using its model ID and `--out results/base`. The course evaluator uses a default local pass mark of 70%; the lecturer's separate benchmark threshold is 75%. Use the original permitted course evaluation file if it is not publicly distributed.

| Report | Base model | V24 |
|---|---|---|
| Human-readable report | [report.md](results/base/report.md) | [report.md](results/v24/report.md) |
| Metrics | [report.json](results/base/report.json) | [report.json](results/v24/report.json) |
| Predictions | [predictions.jsonl](results/base/predictions.jsonl) | [predictions.jsonl](results/v24/predictions.jsonl) |

See [evaluation summary](results/README.md). Local V24 evaluation used the served original checkpoint, not an independently reloaded Hugging Face adapter.

### Error analysis

V24 made two exact-match errors on the local set. Category classification was correct for all 50 cases, while urgency was incorrect for two and human escalation for one. This indicates that at least some label errors occurred in the same case. Individual error messages should be examined using the evaluation reports before attributing a specific cause. The lecturer benchmark still shows a larger performance gap; V24's prediction-level errors on it are unavailable here. On the same benchmark, the untuned base model's main errors were over-rating urgency (79 of 100 messages labelled `high`, for example "URGENT!!! Do you sell gift wrap?"), over-escalating (58% escalation precision) and wrapping answers in code fences (9% JSON-only compliance).

## Repository structure

```text
.
├── README.md
├── LICENSE
├── .gitignore
├── requirements.txt
├── assets/                 # Comparison and training graphs
├── config/                 # V24 training configuration
├── data/                   # Permitted datasets, prompt, labelling guide
├── scripts/                # Course evaluation and validation scripts
├── serving/                # Model loading instructions
└── results/                # Base and V24 reports and predictions
```

Model weights are hosted on Hugging Face rather than GitHub.

## Limitations

- Local data was repeatedly consulted during development, and lecturer benchmark feedback informed model selection.
- Multilingual training does not imply reliable accuracy in every language; synthetic labels and native-language phrasing need further review.
- Multi-issue complaints, timing thresholds and human escalation may be misclassified.
- No validation loss was recorded during training. Published-adapter inference verification is pending.
- Use for decision support, not unattended resolution of safety, fraud or other high-risk customer cases.

## License

- **Code:** see `LICENSE` once the team confirms the code license; course-provided scripts remain subject to their applicable permissions.
- **Model:** Built with Llama, subject to the [Llama 3.1 Community License](https://github.com/meta-llama/llama-models/blob/main/models/llama3_1/LICENSE) and [Acceptable Use Policy](https://llama.meta.com/llama3_1/use-policy). The model repository includes the license and Notice.
- **Data:** original training and starter data are attributed to the course and published under its stated permission. Confirm reuse terms for team-generated and other data, and permission for evaluation data, before public release. No blanket data license is claimed here.

## Acknowledgements and authors

Team NULL · SHRDC course instructors · Meta Llama · Unsloth.
