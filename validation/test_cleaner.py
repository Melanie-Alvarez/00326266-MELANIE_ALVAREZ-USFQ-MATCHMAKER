# src/test_metadata_cleaner.py

from text_preprocessing import strip_publication_metadata

# Texto de ejemplo (tu caso real)
raw_text = """
Resumen Aim: To investigate the mobile genetic elements harboring blaKPC gene in carbapenem-resistant Klebsiella pneumoniae recovered during a 6-month outbreak in a high-complexity hospital from Ecuador. Results: A total of 62 isolates belonging to ST258 pilv-I-positive (n = 45), ST25 serotype K2 (n = 8), ST348 (n = 6), ST42 (n = 1), ST196 (n = 1), and ST1758 (n = 1) were collected from intensive care unit (ICU), neurosurgery, burn unit, internal medicine, pneumology, and neurology. Pulsed-field gel electrophoresis analysis showed two major clusters of ST258 and ST25 related to bloodstream infections and pneumonia circulating in ICU. The PCR assay showed that in non-ST258 isolates, the blaKPC-2 gene were located on the Tn4401a transposon inserted in the transferable pKpQIL-like IncFIIK2 plasmid; the whole-genome sequencing of ST258 clone showed two plasmids, the blaKPC-2 gene was located on nonconjugative IncR plasmid, whereas the IncFIB/IncFII plasmid lacked ß-lactamase genes. We found an IncM plasmid in blaKPC-2-harboring Klebsiella pneumoniae ST1758 clone. Conclusions: These findings highlight the presence of pKpQIL-like plasmids in non-ST258 and nonconjugative plasmids in ST258 isolates causing hospital outbreaks. Idioma original Inglés Páginas (desde-hasta) 752-759 Número de páginas 8 Publicación Microbial Drug Resistance Volumen 27 N.º 6 DOI https://doi.org/10.1089/mdr.2019.0433 Estado Publicada - jun. 2021
"""

print("==============================================")
print("🔍 TEXTO ORIGINAL (RECORTADO)")
print("==============================================")
print(raw_text[:300] + "...")
print()

cleaned = strip_publication_metadata(raw_text)

print("==============================================")
print("✨ TEXTO LIMPIO (RESULTADO)")
print("==============================================")
print(cleaned)
print()

# Comprobación automática
if "Idioma original" in cleaned:
    print("❌ ERROR: El texto NO fue limpiado correctamente.")
else:
    print("✅ ÉXITO: La metadata fue eliminada correctamente.")
