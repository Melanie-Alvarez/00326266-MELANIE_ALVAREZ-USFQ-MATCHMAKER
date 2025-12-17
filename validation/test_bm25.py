from search_bm25 import search_bm25

query = "inteligencia artificial salud rural"
res = search_bm25("data/index_bm25.pkl", query, top_k=10)

for r in res:
    print(r["prof_id"], r["score_bm25"])
