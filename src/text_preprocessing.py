# src/text_preprocessing.py
import re
from typing import List, Optional

METADATA_MARKERS = [
    "Idioma original",               # "Idioma original Inglés ..."
    "Título de la publicación alojada",
    "Editores",
    "Editorial",
    "Páginas",
    "Número de páginas",
    "ISBN",
    "ISSN",
    "DOI",
    "Estado",
    "Evento",
    "Serie de la publicación",
    "Conferencia",
    "País/Territorio",
    "Ciudad",
    "Período",
]

# ===================================
# STOPWORDS BÁSICAS EN ES Y EN
# ===================================
EN_STOPWORDS = {
    "the", "and", "or", "but", "if", "then", "else", "for", "on", "in", "at",
    "of", "a", "an", "to", "from", "by", "with", "about", "as", "is", "are",
    "was", "were", "be", "been", "being", "this", "that", "these", "those",
    "it", "its", "into", "over", "under", "up", "down", "out", "off", "so",
    "such", "than", "too", "very", "can", "could", "may", "might", "will",
    "would", "should", "no", "not", "only", "just", "so", "through"
}

ES_STOPWORDS = {
    "el", "la", "los", "las", "un", "una", "unos", "unas",
    "y", "o", "pero", "porque", "que", "de", "del", "al",
    "en", "a", "con", "por", "para", "sin", "sobre", "entre",
    "como", "cuando", "donde", "quien", "cual", "cuales",
    "ese", "esa", "esos", "esas", "este", "esta", "estos", "estas",
    "lo", "le", "les", "se", "entre",
    "es", "son", "fue", "fueron", "era", "eran", "ser", "estar",
    "muy", "más", "menos", "ya", "no", "sí", "si"
}

# ===================================
# STOPWORDS DE DOMINIO CIENTÍFICO
# (palabras típicas de papers poco informativas)
# ===================================
EN_DOMAIN_STOPWORDS = {
    # términos genéricos de artículos        
    "using", "used", "based", "approach", "method", "methods", "methodology",
    "technique", "techniques", "procedure", "procedures", "framework",
    "model", "models", "modelling", "modeling", "architecture",
    "process", "processes", "pipeline", "pipelines", "workflow",

    # verbos neutros típicos de redacción científica
    "proposed", "propose", "proposing", "present", "presented", "presenting",
    "evaluate", "evaluated", "evaluating", "evaluation",
    "investigate", "investigated", "investigating", "investigation",
    "conducted", "conduct", "performed", "performing", "perform",
    "applied", "apply", "applying", "analyze", "analyzed", "analyzing",
    "assess", "assessed", "assessing", "assessment",
    "demonstrate", "demonstrated", "demonstrating",
    "tested", "testing", "test", "show", "showed", "shown",

    # palabras de transición / estructura
    "thus", "therefore", "however", "furthermore", "moreover",
    "additionally", "overall", "finally", "firstly", "secondly", "thirdly",
    "consequently", "nevertheless", "nonetheless",

    # palabras neutras de resultados
    "results", "result", "finding", "findings", "outcome", "outcomes",
    "observation", "observations", "analysis", "analyses",
    "performance", "experimental", "experiment", "experiments",
    "significant", "significantly", "important", "major", "minor",
    "compare", "compared", "comparison", "comparative",

    # expresiones genéricas de aportes
    "contribution", "contributions", "originality", 
    "advance", "advancement", "improve", "improved", "improving",
    "enhance", "enhanced", "enhancing", "novel", "new", "recent",

    # palabras comunes de ciencia
    "study", "studies", "research", "researchers", "paper", "work",
    "article", "manuscript", "literature", "review",
    "field", "area", "domain", "topic", "context",

    # términos neutros de métrica o procedimiento
    "approach", "method", "analysis", "observed", "obtained",
    "achieved", "achieve", "obtaining", "validation", "validated",
    "optimize", "optimized", "optimizing", "optimization",

    # expresiones de datos "testset",
    "validation", "split", "sample", "samples", "sampling",
    "groundtruth", "ground", "truth",

    # otras palabras redundantes
    "overall", "general", "common", "standard", "typical", 
    "various", "several", "multiple", "different",
    "implemented", "implementation", "implementing",
    "generate", "generated", "generating",

    # estructuras frásticas inútiles
    "in", "into", "within", "throughout", "across", "towards",
    "among", "between", "per", "via", "via",

    # adjetivos descriptivos generales
    "high", "low", "large", "small", "big", "little",
    "strong", "weak", "primary", "secondary",

    # adverbios
    "significantly", "slightly", "commonly", "primarily", "widely",

    # expresiones típicas de papers que no aportan a BM25
    "stateoftheart", "stateofart", "state", "art", 
    "recently", "previously", "typically",
}


ES_DOMAIN_STOPWORDS = {
    "metodo", "método", "metodos", "métodos", "resultado", "resultados",
    "conclusion", "conclusión", "conclusiones", "estudio", "estudios",
    "trabajo", "investigacion", "investigación", "analisis", "análisis",
    "observado", "observada", "mostrado", "mostrada", "propuesto",
    "propuesta", "discusion", "discusión", "principal", "importante",
    "significativo", "significativa", "resumen"
}

# Regex simple para extraer "palabras" (letras/números)
WORD_RE = re.compile(r"\b\w+\b", re.UNICODE)

# ===================================
# CONFIGS AVANZADAS
# ===================================

# ¿Filtrar por categoría gramatical cuando spaCy esté disponible?
POS_FILTER_ENABLED = True

# Qué POS queremos conservar (spaCy POS tags)
# Para inglés y español: NOUN (sustantivo), PROPN (nombre propio), ADJ (adjetivo)
KEEP_POS = {"NOUN", "PROPN", "ADJ"}

# Normalización manual de acrónimos/variantes
ACRONYM_NORMALIZATION = {
    "convnet": "cnn",
    "convnets": "cnn",
    "cnn": "cnn",
    "cnns": "cnn",
    "dnn": "dnn",
    "dnns": "dnn",
    "vit": "vit",
    "vision_transformer": "vit",
    "cvts": "cvt",
    "cvt": "cvt",
    "mri": "mri",
    "ct": "ct",
    "pet": "pet",
    "us": "ultrasound",
    "ultrasound": "ultrasound"
}

# -----------------------------------
# (Opcional) spaCy para lematización
# -----------------------------------
try:
    import spacy
    try:
        NLP_EN = spacy.load("en_core_web_sm")
    except Exception:
        NLP_EN = None
    try:
        NLP_ES = spacy.load("es_core_news_sm")
    except Exception:
        NLP_ES = None
except ImportError:
    NLP_EN = NLP_ES = None


def detect_language(text: str) -> str:
    """
    Detección de idioma ultra simple: mira qué stopwords aparecen más.
    Devuelve 'es' o 'en'. Si empata / hay poco texto, por defecto 'en'.
    Aquí podrías reemplazar por una API externa si quieres.
    """
    text_lower = text.lower()
    tokens = WORD_RE.findall(text_lower)

    es_count = sum(1 for t in tokens if t in ES_STOPWORDS or t in ES_DOMAIN_STOPWORDS)
    en_count = sum(1 for t in tokens if t in EN_STOPWORDS or t in EN_DOMAIN_STOPWORDS)

    if es_count > en_count:
        return "es"
    elif en_count > es_count:
        return "en"
    else:
        return "en"


def normalize_token(token: str) -> str:
    """
    Normaliza algunos acrónimos o variantes manualmente.
    """
    t = token.lower()
    return ACRONYM_NORMALIZATION.get(t, t)


def preprocess_text(text: str, lang: Optional[str] = None) -> List[str]:
    """
    Preprocesa el texto:
      - minúsculas
      - tokenización
      - eliminación de puntuación/números
      - eliminación de stopwords (básicas + dominio)
      - normalización de acrónimos
      - lematización (si hay spaCy y modelo para ese idioma)
      - filtrado por POS (opcional)
    Devuelve lista de tokens listos para BM25.
    """
    if not text:
        return []

    # 1) Normalizar a minúsculas
    text = text.lower()

    # 2) Detectar idioma si no viene dado
    if lang is None:
        lang = detect_language(text)

    # 3) Seleccionar stopwords (básicas + dominio científico)
    if lang == "es":
        stopwords = ES_STOPWORDS | ES_DOMAIN_STOPWORDS
        nlp = NLP_ES
    else:
        stopwords = EN_STOPWORDS | EN_DOMAIN_STOPWORDS
        nlp = NLP_EN

    # 4) Si hay spaCy para el idioma, usarlo para lematizar, filtrar y normalizar
    if nlp is not None:
        doc = nlp(text)
        tokens: List[str] = []

        for token in doc:
            # Saltar espacios, puntuación, números
            if token.is_space or token.is_punct or token.like_num:
                continue

            lemma = token.lemma_.lower().strip()
            if not lemma:
                continue

            # Normalizar acrónimos (cnn, vit, etc.)
            lemma = normalize_token(lemma)

            # Filtrar por POS si está activado
            if POS_FILTER_ENABLED and token.pos_ not in KEEP_POS:
                # si quieres conservar también VERB, añade "VERB" a KEEP_POS
                continue

            # Filtrar stopwords y tokens muy cortos
            if lemma in stopwords:
                continue
            if len(lemma) < 2:
                continue

            tokens.append(lemma)

        return tokens

    # 5) Fallback sin spaCy: regex + filtros básicos + normalización acrónimos
    raw_tokens = WORD_RE.findall(text)
    tokens: List[str] = []
    for tok in raw_tokens:
        tok = tok.strip().lower()
        if not tok:
            continue
        if tok.isnumeric():
            continue

        tok = normalize_token(tok)

        if tok in stopwords:
            continue
        if len(tok) < 2:
            continue

        tokens.append(tok)

    return tokens

def strip_publication_metadata(text: str) -> str:
    """
    Elimina el bloque de metadatos en español que viene después del abstract,
    por ejemplo: 'Idioma original Inglés ... ISSN ... Conferencia ...'.
    Se queda solo con la parte anterior al primer marcador encontrado.
    """
    if not text:
        return ""

    # Trabajamos sobre el texto tal cual (case-sensitive porque los marcadores vienen así)
    cut_pos = None
    for marker in METADATA_MARKERS:
        idx = text.find(marker)
        if idx != -1:
            if cut_pos is None or idx < cut_pos:
                cut_pos = idx

    if cut_pos is not None:
        text = text[:cut_pos]

    return text.strip()
