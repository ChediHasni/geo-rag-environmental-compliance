import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS




BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.dirname(
            os.path.abspath(__file__)
        )
    )
)

FAISS_FOLDER = os.path.join(
    BASE_DIR,
    "faiss_db"
)


# Load embedding model once
embedding_model = HuggingFaceEmbeddings(
    model_name="BAAI/bge-m3",
    encode_kwargs={
        "normalize_embeddings": True
    }
)


# Load FAISS once
db = FAISS.load_local(
    FAISS_FOLDER,
    embedding_model,
    allow_dangerous_deserialization=True
)


def retrieve(question, k=5):
    """
    Retrieve relevant documents from FAISS.
    """

    results = db.similarity_search_with_score(
        "Represent this sentence for searching relevant passages: "
        + question,
        k=k
    )

    formatted_results = []

    for doc, score in results:
        formatted_results.append({
            "content": doc.page_content,
            "source": doc.metadata.get("source"),
            "score": float(score)
        })

    return formatted_results