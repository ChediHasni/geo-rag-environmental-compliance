# ==========================================
# RAG Retrieval Test
# Geo-RAG Environmental Compliance Agent
# Tests FAISS + BGE-M3 search
# ==========================================


from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS


# ==========================================
# CONFIGURATION
# ==========================================

FAISS_FOLDER = "../faiss_db"


# ==========================================
# LOAD EMBEDDING MODEL
# ==========================================

print("\n========== LOADING BGE-M3 ==========")

embedding_model = HuggingFaceEmbeddings(
    model_name="BAAI/bge-m3",
    encode_kwargs={
        "normalize_embeddings": True
    }
)

print("✅ BGE-M3 loaded")


# ==========================================
# LOAD FAISS DATABASE
# ==========================================

print("\n========== LOADING FAISS DATABASE ==========")

db = FAISS.load_local(
    FAISS_FOLDER,
    embedding_model,
    allow_dangerous_deserialization=True
)

print("✅ FAISS loaded")


# ==========================================
# USER QUESTION
# ==========================================

question = input(
    "\nEnter your legal/environmental question:\n> "
)


# ==========================================
# SEARCH SIMILAR CHUNKS
# ==========================================

print("\n========== SEARCHING ==========")


results = db.similarity_search_with_score(
    "Represent this sentence for searching relevant passages: " + question,
    k=10
)


# ==========================================
# DISPLAY RESULTS
# ==========================================

for i, (result, score) in enumerate(results):

    print("="*60)

    print("RESULT:", i+1)
    print("Similarity score:", score)

    print("Source:", result.metadata["source"])

    print(result.page_content[:500])


print("\n\n✅ Retrieval test finished")