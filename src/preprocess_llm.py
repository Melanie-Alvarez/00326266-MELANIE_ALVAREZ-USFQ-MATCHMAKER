# src/preprocess_llm.py
import os
from openai import OpenAI
from dotenv import load_dotenv
from text_preprocessing import preprocess_text, detect_language
from typing import List

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

SYSTEM = (
    "Eres un asistente experto en convocatorias de investigación. "
    "Tu trabajo es identificar el idioma, traducir si es necesario, "
    "y extraer los temas clave, áreas prioritarias, requisitos técnicos "
    "y objetivos principales del documento."
)

def translate_to_english(text: str) -> str:
    """Traduce cualquier idioma a inglés usando GPT."""
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0,
        messages=[
            {"role": "system", "content": "You are a translation expert."},
            {"role": "user", "content": f"Translate the following text to English:\n{text}"}
        ]
    )
    return resp.choices[0].message.content


def summarize_call(text: str) -> List[str]:
    """
    Detecta idioma, traduce si es necesario, resume la convocatoria
    y devuelve los tokens procesados para BM25.
    """

    # -------------------------
    # 1. Detección de idioma
    # -------------------------
    lang = detect_language(text)
    # detect_language es simple → más exacto:
    if any(c in text for c in "áéíóúñ¿¡"):
        lang = "es"

    # -------------------------
    # 2. Traducción si no es inglés
    # -------------------------
    if lang != "en":
        print("🌐 El texto no está en inglés. Traduciendo...")
        text = translate_to_english(text)

    # -------------------------
    # 3. Resumen orientado a BM25
    # -------------------------
    prompt = (
        "Summarize the following research call into:\n"
        "- required research topics\n"
        "- technical requirements\n"
        "- main objectives\n"
        "- essential keywords\n\n"
        "This summary will be used as a BM25 search query. "
        "Make it concise, technical, and focused on research terminology.\n\n"
        f"Original text:\n{text}"
    )

    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt}
        ]
    )

    summary = resp.choices[0].message.content

    # -------------------------
    # 4. Preprocesamiento (lemmatización, stopwords, POS, acrónimos)
    # -------------------------
    tokens = preprocess_text(summary, lang="en")

    return {
        "summary_text": summary,
        "tokens": tokens,
    }