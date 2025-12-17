# src/utils.py
import json

def load_profiles(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def build_bm25_document(profile: dict) -> str:
    parts = []

    parts.append(profile.get("name", ""))

    # Áreas de interés
    areas = profile.get("areas_of_interest", [])
    parts.append(" ".join(areas))

    # Publicaciones (títulos + abstracts)
    for pub in profile.get("scientific_production", []):
        parts.append(pub.get("title", ""))
        parts.append(pub.get("abstract", ""))

    return "\n".join(parts)
