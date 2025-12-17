# src/ranking_llm.py
import os
import json
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

RANKING_SYSTEM = (
    "Eres un comité evaluador de convocatorias de investigación. "
    "Tu función es analizar los requerimientos de una convocatoria "
    "y comparar su alineación con el perfil académico de un profesor "
    "de la Universidad San Francisco de Quito (USFQ). "
    "Debes determinar qué tan adecuado es el profesor para participar en la convocatoria, "
    "proporcionando una breve justificación y una calificación de afinidad de 0 a 100."
)

RANKING_INSTRUCTIONS = (
    "Criterios para calcular la afinidad (0–100):\n"
    "- 40%: Alineación temática entre los temas de la convocatoria y las líneas de trabajo del profesor "
    "   (áreas de interés + temas de sus publicaciones).\n"
    "- 25%: Experiencia demostrada en el área (trayectoria, número y tipo de publicaciones relevantes, "
    "   proyectos o dirección de trabajo en el tema).\n"
    "- 20%: Impacto e innovación (reconocimientos, participación en redes internacionales, contribuciones relevantes,\n"
    "   aplicaciones novedosas, trabajos en contextos complejos o interdisciplinarios).\n"
    "- 15%: Cumplimiento de requisitos específicos de la convocatoria (grado académico, idioma, institución, etc.),\n"
    "   en la medida en que se pueda inferir del perfil.\n\n"
    "Guía para el puntaje:\n"
    "- 90–100: Encaje casi perfecto: alta coincidencia temática y fuerte experiencia directa en el tema.\n"
    "- 70–89: Buen encaje: temas relacionados y experiencia consistente, aunque no sea el foco único del profesor.\n"
    "- 40–69: Encaje parcial: hay algunos puntos en común, pero el perfil está más orientado a otros temas.\n"
    "- 10–39: Encaje débil: coincidencias superficiales o tangenciales.\n"
    "-   0–9: No se observa una relación significativa con la convocatoria.\n\n"
    "Instrucciones de salida:\n"
    "- Devuelve SOLO un objeto JSON.\n"
    "- El objeto debe tener exactamente estos campos:\n"
    "  - \"nombre\": string\n"
    "  - \"email\": string\n"
    "  - \"afinidad\": número entero de 0 a 100\n"
    "  - \"justificacion\": string (3–5 líneas, en español, tono académico).\n"
    "- No incluyas nada fuera del JSON (ni explicaciones adicionales, ni texto libre)."
)

def score_profile(call_summary: str, prof: dict) -> dict:
    """
    Usa OpenAI para puntuar la afinidad de UN profesor con UNA convocatoria.
    Devuelve SIEMPRE un dict de Python (parseado desde JSON).
    El score es ABSOLUTO (0–100) según los criterios del prompt.
    """
    pubs = "\n".join(
        [f"- {p.get('title','')}" for p in prof.get("scientific_production", [])]
    )

    profile_txt = f"""
Nombre: {prof.get('name')}
Email: {prof.get('email')}

Áreas de interés:
{', '.join(prof.get('areas_of_interest', []))}

Publicaciones (títulos):
{pubs}
    """

    user_prompt = f"""
Convocatoria (resumida):
\"\"\"{call_summary}\"\"\"

Perfil del profesor:
\"\"\"{profile_txt}\"\"\"

{RANKING_INSTRUCTIONS}
"""

    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0,
        response_format={"type": "json_object"},  # 🔒 fuerza JSON plano
        messages=[
            {"role": "system", "content": RANKING_SYSTEM},
            {"role": "user", "content": user_prompt},
        ],
    )

    content = resp.choices[0].message.content

    try:
        data = json.loads(content)
    except json.JSONDecodeError:
        print("⚠️ DEBUG - Respuesta del modelo NO es JSON válido:")
        print(repr(content))
        start = content.find("{")
        end = content.rfind("}")
        if start != -1 and end != -1:
            try:
                data = json.loads(content[start : end + 1])
                return data
            except json.JSONDecodeError:
                pass
        raise

    return data
