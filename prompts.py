"""Prompt builder: turns the user's form choices into a chat prompt (pipeline step 2)."""

CONTENT_TYPES = {"poem": "قصيدة", "story": "قصة قصيرة"}

LANGUAGES = {
    "msa": "اللغة العربية الفصحى",
    "egyptian": "اللهجة المصرية",
    "levantine": "اللهجة الشامية",
    "gulf": "اللهجة الخليجية",
    "moroccan": "اللهجة المغربية",
    "algerian": "اللهجة الجزائرية",
}

TONES = {
    "emotional": "عاطفية",
    "hopeful": "مليئة بالأمل",
    "funny": "فكاهية",
    "formal": "رسمية",
    "simple": "بسيطة وسهلة",
    "sad": "حزينة",
}

# length -> (poem lines, story words, max_new_tokens for poem, for story)
LENGTHS = {
    "short":  {"lines": 4,  "words": 120, "tok_poem": 200, "tok_story": 400},
    "medium": {"lines": 8,  "words": 300, "tok_poem": 350, "tok_story": 800},
    "long":   {"lines": 16, "words": 600, "tok_poem": 600, "tok_story": 1400},
}

SYSTEM_PROMPT = (
    "أنت كاتب عربي مبدع. تكتب نصوصاً أدبية أصيلة وسليمة لغوياً، "
    "وتلتزم تماماً بالموضوع والأسلوب والطول المطلوب. "
    "اكتب النص فقط دون مقدمات أو شروحات."
)


def max_tokens_for(content_type: str, length: str) -> int:
    key = "tok_poem" if content_type == "poem" else "tok_story"
    return LENGTHS[length][key]


def build_user_prompt(content_type: str, topic: str, tone: str,
                      length: str, language: str) -> str:
    """Arabic task template. Example (poem/friendship/hopeful/short/msa):
    'اكتب قصيدة باللغة العربية الفصحى عن الصداقة، بنبرة مليئة بالأمل، من 4 أبيات.'"""
    ctype = CONTENT_TYPES[content_type]
    lang = LANGUAGES[language]
    tone_ar = TONES.get(tone, tone)
    spec = LENGTHS[length]

    if content_type == "poem":
        size = f"من {spec['lines']} أبيات"
        extra = " التزم بقافية موحدة ووزن شعري منتظم قدر الإمكان، وضع كل بيت في سطر مستقل."
    else:
        size = f"بحدود {spec['words']} كلمة"
        extra = " يجب أن تتضمن القصة شخصيات واضحة وأحداثاً متسلسلة منطقياً وخاتمة."

    return f"اكتب {ctype} باستخدام {lang} عن «{topic}»، بنبرة {tone_ar}، {size}.{extra}"


def build_messages(content_type: str, topic: str, tone: str,
                   length: str, language: str) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": build_user_prompt(content_type, topic, tone, length, language)},
    ]
