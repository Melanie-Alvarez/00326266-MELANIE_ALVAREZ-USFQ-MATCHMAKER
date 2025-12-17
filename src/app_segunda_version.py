import streamlit as st
from pathlib import Path

from pdf_utils import pdf_to_text
from preprocess_llm import summarize_call
from search_bm25 import search_bm25
from ranking_llm import score_profile

# Ruta robusta al índice BM25
BASE_DIR = Path(__file__).resolve().parent.parent
INDEX_PATH = BASE_DIR / "data" / "index_bm25.pkl"

st.title("🔍 Sistema de Match de Convocatorias — BM25 + LLM")

pdf_file = st.file_uploader("Sube la convocatoria en PDF", type=["pdf"])
k = st.number_input("Top-K profesores", min_value=1, max_value=50, value=5)

if pdf_file and st.button("Generar Top-K"):
    # Guardar PDF temporalmente
    temp_pdf_path = BASE_DIR / "temp_convocatoria.pdf"
    with open(temp_pdf_path, "wb") as f:
        f.write(pdf_file.read())

    # 1) Extraer texto del PDF
    raw_text = pdf_to_text(str(temp_pdf_path))

    # 2) LLM prepara la query (resumen de la convocatoria + tokens)
    st.subheader("📄 Resumen de la convocatoria")
    call_summary = summarize_call(raw_text)   # devuelve dict

    summary_text = call_summary["summary_text"]
    call_summary_tokens = call_summary["tokens"]

    # Mostrar el resumen legible
    st.write(summary_text)

    # 3) Recuperación BM25 (con tokens)
    st.subheader("🔍 Recuperando perfiles (BM25)...")
    bm25_results = search_bm25(str(INDEX_PATH), call_summary_tokens, top_k=50)

    if not bm25_results:
        st.warning("No se encontraron profesores usando BM25.")
    else:
        # -------------------------
        # 4) Preparar ranking BM25 puro
        # -------------------------
        bm25_rank = []
        for item in bm25_results:
            prof = item["profile"]
            bm25_score = item.get("score_bm25", 0.0)
            bm25_expl = item.get("explanation_bm25", {})

            bm25_rank.append(
                {
                    "prof_id": prof.get("prof_id"),
                    "nombre": prof.get("name"),
                    "email": prof.get("email"),
                    "url_image": prof.get("url_image"),
                    "areas_of_interest": prof.get("areas_of_interest", []),
                    "bm25_score": bm25_score,
                    "bm25_explanation": bm25_expl,
                }
            )

        # Ordenar por score BM25 descendente y tomar Top-K
        bm25_topk = sorted(
            bm25_rank,
            key=lambda x: x["bm25_score"],
            reverse=True
        )[:k]

        # -------------------------
        # 5) Reranking LLM (BM25 + LLM)
        # -------------------------
        st.subheader("🤖 Reranking con LLM...")
        llm_scores = []
        for item in bm25_results:
            prof = item["profile"]
            bm25_score = item.get("score_bm25", 0.0)
            bm25_expl = item.get("explanation_bm25", {})

            llm_out = score_profile(summary_text, prof)

            combined = {
                "prof_id": prof.get("prof_id"),
                "nombre": llm_out.get("nombre") or prof.get("name"),
                "email": llm_out.get("email") or prof.get("email"),
                "afinidad": llm_out.get("afinidad", 0),
                "justificacion": llm_out.get("justificacion", ""),
                "url_image": prof.get("url_image"),
                "areas_of_interest": prof.get("areas_of_interest", []),
                "bm25_score": bm25_score,
                "bm25_explanation": bm25_expl,
            }
            llm_scores.append(combined)

        llm_topk = sorted(
            llm_scores,
            key=lambda x: x["afinidad"],
            reverse=True
        )[:k]

        # -------------------------
        # 6) Mostrar rankings lado a lado
        # -------------------------
        st.subheader("🏆 Comparación de rankings")

        col_bm25, col_llm = st.columns(2)

        # ===== Columna izquierda: Ranking BM25 puro =====
        with col_bm25:
            st.markdown("## 📚 Ranking por BM25")
            if not bm25_topk:
                st.warning("No se encontraron profesores con BM25.")
            else:
                for rank, prof in enumerate(bm25_topk, start=1):
                    with st.container():
                        st.markdown(f"### #{rank} — {prof['nombre'] or 'Nombre no disponible'}")

                        cols = st.columns([1, 3])

                        # Foto
                        with cols[0]:
                            if prof.get("url_image"):
                                st.image(prof["url_image"], width=120)
                            else:
                                st.write("Sin foto disponible")

                        # Info textual + evidencia BM25
                        with cols[1]:
                            st.markdown(f"**Score BM25:** {prof['bm25_score']:.3f}")

                            if prof.get("email"):
                                st.markdown(f"**Email:** {prof['email']}")

                            if prof.get("areas_of_interest"):
                                areas_preview = ", ".join(prof["areas_of_interest"][:8])
                                st.markdown(f"**Áreas de interés:** {areas_preview}")

                            st.markdown("**Evidencia BM25:**")

                            exp = prof.get("bm25_explanation", {}) or {}
                            matched_tokens = exp.get("matched_tokens", [])
                            token_scores = exp.get("token_scores", {})
                            evidence = exp.get("evidence", {})

                            if not matched_tokens:
                                st.caption(
                                    "No se encontraron tokens coincidentes en BM25 "
                                    "(posible query muy general o demasiado filtrada)."
                                )
                            else:
                                st.markdown("**Top-10 tokens coincidentes (por contribución):**")
                                for tok in matched_tokens:
                                    val = token_scores.get(tok, 0.0)
                                    st.markdown(f"- **{tok}** → contribución aprox: `{val:.3f}`")

                                    titles = evidence.get(tok, [])
                                    if titles:
                                        st.caption("  Publicaciones donde aparece:")
                                        for title in titles[:3]:  # máx 3 títulos por token
                                            st.caption(f"  · {title}")
                                    else:
                                        st.caption("  (sin publicaciones claramente asociadas)")

                        st.markdown("---")

        # ===== Columna derecha: Ranking BM25 + LLM =====
        with col_llm:
            st.markdown("## 🤝 Ranking BM25 + LLM")
            if not llm_topk:
                st.warning("No se encontraron profesores con afinidad suficiente.")
            else:
                for rank, prof in enumerate(llm_topk, start=1):
                    with st.container():
                        st.markdown(f"### #{rank} — {prof['nombre']}")

                        cols = st.columns([1, 3])

                        # Foto
                        with cols[0]:
                            if prof.get("url_image"):
                                st.image(prof["url_image"], width=120)
                            else:
                                st.write("Sin foto disponible")

                        # Info textual + justificación LLM + evidencia BM25
                        with cols[1]:
                            st.markdown(f"**Afinidad LLM:** {prof['afinidad']}/100")
                            st.markdown(f"**Score BM25:** {prof['bm25_score']:.3f}")

                            if prof.get("email"):
                                st.markdown(f"**Email:** {prof['email']}")

                            if prof.get("areas_of_interest"):
                                areas_preview = ", ".join(prof["areas_of_interest"][:8])
                                st.markdown(f"**Áreas de interés:** {areas_preview}")

                            st.markdown("**Justificación LLM:**")
                            st.write(prof["justificacion"])

                            st.markdown("### 🔎 Evidencia BM25")

                            exp = prof.get("bm25_explanation", {}) or {}
                            matched_tokens = exp.get("matched_tokens", [])
                            token_scores = exp.get("token_scores", {})
                            evidence = exp.get("evidence", {})

                            if not matched_tokens:
                                st.caption(
                                    "No se encontraron tokens coincidentes en BM25 "
                                    "(posible query muy general o demasiado filtrada)."
                                )
                            else:
                                st.markdown("**Top-10 tokens coincidentes (por contribución):**")
                                for tok in matched_tokens:
                                    val = token_scores.get(tok, 0.0)
                                    st.markdown(f"- **{tok}** → contribución aprox: `{val:.3f}`")

                                    titles = evidence.get(tok, [])
                                    if titles:
                                        st.caption("  Publicaciones donde aparece:")
                                        for title in titles[:3]:
                                            st.caption(f"  · {title}")
                                    else:
                                        st.caption("  (sin publicaciones claramente asociadas)")

                        st.markdown("---")
