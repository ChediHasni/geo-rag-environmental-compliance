from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from sentence_transformers import CrossEncoder



# ==========================
# LOAD BGE EMBEDDING
# ==========================

embedding_model = HuggingFaceEmbeddings(
    model_name="BAAI/bge-m3",
    encode_kwargs={
        "normalize_embeddings": True
    }
)



# ==========================
# LOAD FAISS
# ==========================

db = FAISS.load_local(
    "../faiss_db",
    embedding_model,
    allow_dangerous_deserialization=True
)



# ==========================
# LOAD RERANKER
# ==========================

print("Loading reranker...")

reranker = CrossEncoder(
    "BAAI/bge-reranker-v2-m3"
)


print("Reranker ready")



# ==========================
# QUESTION
# ==========================


question=input(
"""
Question:
> """
)



# ==========================
# FIRST RETRIEVAL
# ==========================


documents = db.similarity_search(
    question,
    k=20
)



# ==========================
# RERANK
# ==========================


pairs=[]


for doc in documents:

    pairs.append(
        [
            question,
            doc.page_content
        ]
    )



scores = reranker.predict(pairs)



# attach scores

results=list(
    zip(
        documents,
        scores
    )
)



# sort best first

results.sort(
    key=lambda x:x[1],
    reverse=True
)



# ==========================
# SHOW FINAL RESULTS
# ==========================


print("\n========== RERANKED RESULTS ==========")



for i,(doc,score) in enumerate(results[:5]):


    print("\n")
    print("="*60)

    print(
        "RESULT:",
        i+1
    )


    print(
        "Rerank score:",
        score
    )


    print(
        "Source:",
        doc.metadata["source"]
    )


    print(
        doc.page_content[:700]
    )