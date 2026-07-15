from scripts.rag.retriever import retrieve


def rag_search(question):
    """
    Search environmental/legal documents.
    """

    return retrieve(question)