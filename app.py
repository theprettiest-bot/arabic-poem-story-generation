"""Gradio demo (pipeline steps 1 and 5).  Run:  python app.py"""
import gradio as gr

import config
from generator import ArabicGenerator
from metrics import compute_metrics
from prompts import LANGUAGES, TONES, build_user_prompt

_cache: dict[str, ArabicGenerator] = {}


def get_generator(model_key: str, adapter: str = "") -> ArabicGenerator:
    key = f"{model_key}|{adapter}"
    if key not in _cache:
        for g in _cache.values():       # keep only one model in GPU memory
            g.unload()
        _cache.clear()
        _cache[key] = ArabicGenerator(model_key, adapter=adapter.strip() or None)
    return _cache[key]


def run(content_type, topic, tone, length, language, model_key, adapter, temperature, top_p, rep_pen):
    if not topic.strip():
        return "Please enter a topic / keywords.", "", ""
    gen = get_generator(model_key, adapter)
    text = gen.generate(content_type, topic.strip(), tone, length, language,
                        temperature=temperature, top_p=top_p, repetition_penalty=rep_pen)
    prompt = build_user_prompt(content_type, topic.strip(), tone, length, language)
    stats = compute_metrics(text, topic, content_type)
    return text, prompt, ", ".join(f"{k}: {v}" for k, v in stats.items())


with gr.Blocks(title="Arabic Poem & Story Generator") as demo:
    gr.Markdown("# ✍️ Arabic Poem & Story Generator (P9)")
    with gr.Row():
        with gr.Column():
            ctype = gr.Radio(["poem", "story"], value="poem", label="Content type")
            topic = gr.Textbox(label="Topic / keywords (Arabic)", placeholder="الصداقة", rtl=True)
            tone = gr.Dropdown(list(TONES), value="hopeful", label="Tone / style")
            length = gr.Radio(["short", "medium", "long"], value="short", label="Length")
            language = gr.Dropdown(list(LANGUAGES), value="msa", label="Language variety")
            model = gr.Dropdown(list(config.MODELS), value=config.DEFAULT_MODEL, label="Model")
            adapter = gr.Textbox(label="LoRA adapter path (optional, e.g. adapters/qwen3b_lora)")
            with gr.Accordion("Generation settings", open=False):
                temp = gr.Slider(0.1, 1.5, value=config.DEFAULT_PARAMS["temperature"], step=0.05, label="Temperature")
                top_p = gr.Slider(0.5, 1.0, value=config.DEFAULT_PARAMS["top_p"], step=0.05, label="Top-p")
                rep = gr.Slider(1.0, 1.5, value=config.DEFAULT_PARAMS["repetition_penalty"], step=0.01, label="Repetition penalty")
            btn = gr.Button("Generate / Regenerate", variant="primary")
        with gr.Column():
            out = gr.Textbox(label="Result", lines=16, rtl=True)
            prompt_box = gr.Textbox(label="Prompt sent to the model", rtl=True)
            stats = gr.Textbox(label="Quick quality signals")
    btn.click(run, [ctype, topic, tone, length, language, model, adapter, temp, top_p, rep],
              [out, prompt_box, stats])

if __name__ == "__main__":
    demo.launch(share=True)   # share=True gives a public link in Colab
