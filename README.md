# Arabic Poem & Story Generation with an LLM (Project P9)

Université Ferhat Abbas Sétif 1 — Large Language Models, Final Project 2026–2027.

Generates Arabic poems and short stories (MSA, Egyptian, Moroccan and other varieties) from a simple form
(content type, topic, tone, length, language variety) using open-weight Qwen2.5 models, with optional LoRA fine-tuning,
automatic quality metrics and a Gradio demo.

Pipeline: **input form → prompt builder → model inference → post-process → output**

## Files
| File | Role |
|---|---|
| `config.py` | model ids, generation parameters, dataset paths |
| `prompts.py` | Arabic prompt templates (type, topic, tone, length, variety) |
| `generator.py` | loads the LLM (4-bit if needed), generates, post-processes |
| `data_prep.py` | downloads/inspects/cleans/splits Arabic Poetry IFT and AraStories |
| `metrics.py` | length, repetition, keyword coverage, Arabic ratio, rhyme heuristics |
| `evaluate.py` | same prompts across models/parameters → `results/evaluation.csv` |
| `evaluate_dataset.py` | evaluation on real dataset prompts (poetry test + 3 story varieties) |
| `finetune_lora.py` | LoRA fine-tuning on the dev splits |
| `app.py` | Gradio demo |
| `docs/final_report.docx` | full project report |

## Run on Google Colab (GPU runtime)
```bash
!git clone https://github.com/<USERNAME>/arabic-poem-story-generation.git
%cd arabic-poem-story-generation
!pip install -r requirements.txt
!python data_prep.py --clone          # clone the two datasets into data/raw/
!python data_prep.py                  # clean + split
!python evaluate_dataset.py --models qwen3b --n 5
!python finetune_lora.py --out adapters/qwen3b_lora
!python app.py                        # Gradio demo (public link in Colab)
```
Quick test from Python:
```python
from generator import ArabicGenerator
ArabicGenerator("qwen3b").generate("poem", "الصداقة", "hopeful", "short", "msa")
```
Gated models (ALLaM, Fanar) need `huggingface-cli login` and accepting the licence.

## Datasets
- Arabic Poetry IFT: https://github.com/mbzuai-nlp/instructpoet-ar
- AraStories: https://github.com/UBC-NLP/arastories

## Main findings (see the report)
- LoRA fine-tuning (840 dev examples, 17.5 min on a free T4) brought story length close to the references and removed non-Arabic letters in poems, but did not improve requested-rhyme following.
- Qwen2.5-7B (4-bit) followed the requested rhyme letter more often but drifted out of Arabic in Egyptian stories.
- Results rest on small samples and proxy metrics; human evaluation was prepared but not completed.

## Authors
Group [number] — [names] — Instructor: Prof. Abdelouahab Moussaoui
