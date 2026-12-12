"""Model loading + inference + post-processing (pipeline steps 3 and 4)."""
import gc
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

import config
from prompts import build_messages, max_tokens_for


class ArabicGenerator:
    def __init__(self, model_key: str = config.DEFAULT_MODEL, load_4bit: bool | None = None,
                 adapter: str | None = None):
        self.model_key = model_key
        self.model_id = config.MODELS.get(model_key, model_key)  # allow raw HF ids too
        has_gpu = torch.cuda.is_available()
        if load_4bit is None:               # default: 4-bit for 7B+ models on GPU
            load_4bit = has_gpu and any(s in self.model_id for s in ("7B", "9B"))

        kwargs = {"device_map": "auto"}
        if load_4bit:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
            )
        else:
            kwargs["dtype"] = torch.float16 if has_gpu else torch.float32

        print(f"[ArabicGenerator] Loading {self.model_id} (4bit={load_4bit}) ...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id, trust_remote_code=True, **kwargs
        )
        if adapter:                                   # LoRA adapter produced by finetune_lora.py
            from peft import PeftModel
            print(f"[ArabicGenerator] Loading LoRA adapter {adapter}")
            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()

    @torch.inference_mode()
    def generate_raw(self, messages: list[dict], temperature: float, top_p: float,
                     repetition_penalty: float, max_new_tokens: int) -> str:
        # tokenize=False -> plain string, works on old and new transformers versions
        prompt = self.tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        inputs = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        inputs = {k: v.to(self.model.device) for k, v in inputs.items()}
        output = self.model.generate(
            **inputs,
            do_sample=temperature > 0,
            temperature=max(temperature, 1e-5),
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            max_new_tokens=max_new_tokens,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        new_tokens = output[0][inputs["input_ids"].shape[-1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True)

    def generate(self, content_type: str, topic: str, tone: str = "emotional",
                 length: str = "short", language: str = "msa", **overrides) -> str:
        """Full pipeline: prompt building -> inference -> post-processing."""
        params = {**config.DEFAULT_PARAMS, **overrides}
        if not params.get("max_new_tokens"):
            params["max_new_tokens"] = max_tokens_for(content_type, length)
        messages = build_messages(content_type, topic, tone, length, language)
        raw = self.generate_raw(messages, **params)
        return postprocess(raw, content_type)

    def unload(self):
        del self.model, self.tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Post-processing (pipeline step 4)
# ---------------------------------------------------------------------------
def postprocess(text: str, content_type: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S)   # reasoning tags, if any
    text = text.replace("\r", "").strip()
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    if content_type == "poem":
        # one verse per line, no blank lines between verses
        lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
        text = "\n".join(lines)
    return text
