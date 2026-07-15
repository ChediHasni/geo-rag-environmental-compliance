# ==========================================
# GEO-RAG
# Chunking + BGE-M3 Embeddings + FAISS
# ==========================================

import os

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# ==========================================
# CONFIGURATION
# ==========================================

# Folder containing extracted text files
DOCUMENTS_FOLDER = "../processed"

# Folder where FAISS database will be stored
FAISS_FOLDER = "../faiss_db"

# ==========================================
# STEP 1 — LOAD DOCUMENTS
# ==========================================

print("\n========== LOADING DOCUMENTS ==========\n")

documents = []

if not os.path.exists(DOCUMENTS_FOLDER):
    raise FileNotFoundError(
        f"Folder not found: {DOCUMENTS_FOLDER}"
    )

for filename in os.listdir(DOCUMENTS_FOLDER):

    if filename.endswith(".txt") or filename.endswith(".md"):

        filepath = os.path.join(DOCUMENTS_FOLDER, filename)

        print(f"Loading: {filename}")

        loader = TextLoader(
            filepath,
            encoding="utf-8"
        )

        docs = loader.load()

        for doc in docs:
            doc.metadata["source"] = filename
            doc.metadata["document_name"] = filename
            doc.metadata["document_path"] = filepath

        documents.extend(docs)

if len(documents) == 0:
    raise ValueError(
        f"No TXT or MD files found in {DOCUMENTS_FOLDER}"
    )

print(f"\n✅ Documents loaded: {len(documents)}")

# ==========================================
# STEP 2 — CHUNKING
# ==========================================

print("\n========== CHUNKING ==========\n")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1500,
    chunk_overlap=300,
    separators=[
        "\nArticle ",
        "\nARTICLE ",
        "\nChapitre ",
        "\nCHAPITRE ",
        "\nTitre ",
        "\nTITRE ",
        "\nSection ",
        "\nSECTION ",
        "\n\n",
        "\n",
        ". ",
        " "
    ]
)

chunks = text_splitter.split_documents(documents)

for i, chunk in enumerate(chunks):
    chunk.metadata["chunk_id"] = i

print(f"✅ Total chunks created: {len(chunks)}")

print("\n----- Example Chunk -----\n")
print(chunks[0].page_content[:500])

# ==========================================
# STEP 3 — EMBEDDINGS (BGE-M3)
# ==========================================

print("\n========== LOADING BGE-M3 ==========\n")
print("First run may download ~2GB of model files.")

embedding_model = HuggingFaceEmbeddings(
    model_name="BAAI/bge-m3",
    encode_kwargs={
        "normalize_embeddings": True
    }
)

print("✅ BGE-M3 loaded successfully")

# ==========================================
# STEP 4 — BUILD FAISS DATABASE
# ==========================================

print("\n========== BUILDING FAISS ==========\n")

vector_db = FAISS.from_documents(
    chunks,
    embedding_model
)

os.makedirs(FAISS_FOLDER, exist_ok=True)

vector_db.save_local(FAISS_FOLDER)

print("✅ FAISS database saved")

print(f"\nLocation: {FAISS_FOLDER}")
print(f"Files created:")
print(f" - {FAISS_FOLDER}/index.faiss")
print(f" - {FAISS_FOLDER}/index.pkl")

# ==========================================
# STEP 5 — SANITY TEST
# ==========================================

print("\n========== TEST SEARCH ==========\n")

test_query = (
    "Represent this sentence for searching relevant passages: "
    "zone protégée"
)

results = vector_db.similarity_search(
    test_query,
    k=3
)

for i, result in enumerate(results):

    print(f"\nRESULT {i+1}")
    print("=" * 60)

    print(
        f"Source: "
        f"{result.metadata.get('source')}"
    )

    print(
        f"Chunk ID: "
        f"{result.metadata.get('chunk_id')}"
    )

    print("\nPreview:\n")

    print(result.page_content[:500])

    print("\n" + "=" * 60)

print("\n🎉 SUCCESS")
print("Your FAISS knowledge base is ready.")
print("Next step: Retrieval + LLM Agent (Week 3)")