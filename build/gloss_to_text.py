"""
gloss_to_text.py

Turns a recognized ASL *gloss* sequence into a natural English sentence using the
**Groq API** — a hosted, OpenAI-compatible inference service with a free tier and
very fast Llama models. Unlike a local Ollama server, Groq is reachable from a
deployed app (Streamlit Community Cloud, a tunnel, etc.), so translation keeps
working behind a shared link.

Why this exists
---------------
The LSTM recognizes one sign per gesture, so predict_sentence.py produces a
*gloss* string — the words in signing order, e.g. "I WANT WATER" or
"YOU NAME WHAT". ASL gloss is not English: it drops articles, copulas, and
inflection, and word order differs. A language model turns the gloss into the
sentence a hearing person would actually say ("I want some water",
"What is your name?").

One-time setup
--------------
1. Make a free key at https://console.groq.com/keys
2. Export it (locally):        export GROQ_API_KEY=gsk_...
   On Streamlit Cloud:         add GROQ_API_KEY to the app's Secrets.
3. (optional) pick a model:    export GROQ_MODEL=llama-3.1-8b-instant

Usage
-----
    from gloss_to_text import GlossTranslator
    tr = GlossTranslator()
    print(tr.translate(["I", "WANT", "WATER"]))   # -> "I want some water."

The webcam app / dashboard calls translate() so the recognized gloss becomes
readable English on demand.
"""

import json
import os
import urllib.error
import urllib.request

# Groq's OpenAI-compatible chat endpoint. Override the model with GROQ_MODEL.
MODEL = os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile")
GROQ_URL = os.environ.get(
    "GROQ_URL", "https://api.groq.com/openai/v1/chat/completions"
)

def _system_prompt(language: str) -> str:
    """Build the interpreter instruction for a given target language.

    language="English" gives natural English; language="Hindi" gives the same
    sentence in Hindi (Devanagari script). Any language name works.
    """
    return (
        "You are an American Sign Language (ASL) interpreter. You are given a "
        "sequence of ASL glosses — the signs a person performed, in signing "
        "order, in UPPERCASE. ASL gloss omits articles, the verb 'to be', and "
        "inflection, and uses ASL word order. Rewrite the gloss as the single "
        f"most natural {language} sentence a native {language} speaker would "
        "say, written in that language's native script. Infer questions from "
        "question words (WHAT, WHERE, WHO, HOW) and add the right punctuation. "
        "Reply with ONLY the finished sentence — no quotes, no explanation, no "
        "preamble, no transliteration."
    )


class GlossTranslator:
    """Gloss -> English via the Groq API (OpenAI-compatible chat completions)."""

    def __init__(self, model: str = MODEL, api_key: str | None = None):
        self.model = model
        # Read the key at construction so the app can fail early and clearly
        # (predict_sentence.py / dashboard.py then carry on as a gloss recognizer).
        self.api_key = api_key or os.environ.get("GROQ_API_KEY")
        if not self.api_key:
            raise RuntimeError(
                "GROQ_API_KEY is not set — get a free key at "
                "https://console.groq.com/keys and export it (or add it to "
                "Streamlit Secrets)."
            )

    def _post(self, payload, timeout):
        req = urllib.request.Request(
            GROQ_URL,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
                # Groq sits behind Cloudflare, which 403s (error 1010) the default
                # "Python-urllib" agent. A normal UA gets the request through.
                "User-Agent": "SignLanguageTranslator/1.0",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def translate(self, glosses, language: str = "English") -> str:
        """glosses: list[str] of recognized signs -> one sentence in `language`.

        Returns the input joined as-is if the list is empty or the request
        errors, so the caller always gets something displayable and the app
        never crashes mid-session.
        """
        gloss_str = " ".join(glosses).strip()
        if not gloss_str:
            return ""
        try:
            data = self._post(
                {
                    "model": self.model,
                    "temperature": 0.3,
                    "messages": [
                        {"role": "system", "content": _system_prompt(language)},
                        {"role": "user", "content": f"Gloss: {gloss_str}"},
                    ],
                },
                timeout=30,
            )
            text = data["choices"][0]["message"]["content"].strip()
            return text or gloss_str
        except urllib.error.HTTPError as e:
            # Surface auth / rate-limit problems in the console, keep the app up.
            body = e.read().decode("utf-8", "ignore")
            print(f"[gloss_to_text] Groq HTTP {e.code}: {body}")
            return gloss_str
        except (urllib.error.URLError, ValueError, KeyError, IndexError) as e:
            print(f"[gloss_to_text] Groq error: {e}")
            return gloss_str

    def translate_multi(self, glosses, languages=("English", "Hindi")) -> dict:
        """One gloss interpretation rendered in several languages at once.

        A single request decides the meaning of the gloss FIRST, then expresses
        that one sentence in every requested language — so e.g. the Hindi can
        never mean something different from the English. (Two separate
        translate() calls each resolve an ambiguous gloss on their own, and
        regularly land on different readings.)

        Returns {language: sentence}. Falls back to per-language translate()
        calls if the JSON reply cannot be parsed, so the caller always gets a
        usable dict.
        """
        gloss_str = " ".join(glosses).strip()
        if not gloss_str:
            return {lang: "" for lang in languages}
        keys = {lang: lang.lower().replace(" ", "_") for lang in languages}
        shape = json.dumps({k: f"<the sentence in {lang}>"
                            for lang, k in keys.items()})
        sys_prompt = (
            "You are an American Sign Language (ASL) interpreter. You are "
            "given a sequence of ASL glosses — the signs a person performed, "
            "in signing order, in UPPERCASE. ASL gloss omits articles, the "
            "verb 'to be', and inflection, and uses ASL word order. First "
            "decide the single most natural sentence the signer meant (infer "
            "questions from question words like WHAT, WHERE, WHO, HOW and "
            "punctuate accordingly). Then express that ONE meaning in each "
            "requested language, in its native script — every version must be "
            "a faithful translation of the same sentence, not a fresh reading "
            f"of the gloss. Reply with ONLY a JSON object shaped like {shape} "
            "— no other text."
        )
        try:
            data = self._post(
                {
                    "model": self.model,
                    "temperature": 0.3,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": f"Gloss: {gloss_str}"},
                    ],
                },
                timeout=30,
            )
            reply = json.loads(data["choices"][0]["message"]["content"])
            out = {lang: str(reply.get(k, "")).strip()
                   for lang, k in keys.items()}
            if all(out.values()):
                return out
            print(f"[gloss_to_text] translate_multi missing languages: {reply}")
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "ignore")
            print(f"[gloss_to_text] Groq HTTP {e.code}: {body}")
        except (urllib.error.URLError, ValueError, KeyError, IndexError) as e:
            print(f"[gloss_to_text] Groq error: {e}")
        # Degraded path: independent per-language calls (old behavior).
        return {lang: self.translate(glosses, lang) for lang in languages}


# Quick manual test:  GROQ_API_KEY=... python gloss_to_text.py  I WANT WATER
if __name__ == "__main__":
    import sys

    words = sys.argv[1:] or ["I", "WANT", "WATER"]
    print("gloss  :", " ".join(words))
    print("english:", GlossTranslator().translate(words))
