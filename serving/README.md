# Model Serving Guide

## Model Information

- Model: Llama-3.1-8B-Triage-NULL
- Version: V24
- Team: NULL
- Method: QLoRA
- Base model: unsloth/Llama-3.1-8B-Instruct
- Format: PEFT LoRA Adapter
- Lecturer benchmark accuracy: 76%

## Hugging Face Repository

https://huggingface.co/johanibrahim123/Llama-3.1-8B-Triage-NULL

## Run with Unsloth Studio

1. Open Unsloth Studio.
2. Navigate to Model Hub.
3. Change the model filter to All formats.
4. Search for NIKAIDIT/Llama-3.1-8B-Triage-NULL.
5. Download the model.
6. Open a new chat and load the adapter.
7. Use the original system prompt from data/system_prompt.txt.
8. Set temperature to 0.
9. Set maximum new tokens to 120.
10. Enter a customer message.

## Example Input

My parcel was supposed to arrive last week,
but I still haven't received it.

## Expected Output

{"category":"delivery","urgency":"medium","needs_human":false}

## Requirements

- Unsloth Studio
- Compatible NVIDIA GPU
- Original Llama 3.1 8B Instruct base model

## Notes

The published model contains LoRA adapter weights,
not a complete standalone model.

Model discovery and download have been verified.
Exported model inference testing is pending.

Built with Llama.