"""Vector store: embed chunks with nomic-embed-text (Ollama) and store them in Chroma."""
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings

from rag import config


class NomicEmbeddings(OllamaEmbeddings):
    """nomic-embed-text is trained with a task prefix on every input."""

    def embed_documents(self, texts):
        return super().embed_documents(["search_document: " + t for t in texts])

    def embed_query(self, text):
        return super().embed_documents(["search_query: " + text])[0]


def open_store(collection=config.COLLECTION, persist_dir=config.CHROMA_DIR):
    """Open the persisted collection (created empty if it does not exist yet)."""
    return Chroma(
        collection_name=collection,
        embedding_function=NomicEmbeddings(model=config.EMBED_MODEL),
        persist_directory=persist_dir,
        collection_metadata={"hnsw:space": "cosine"},
    )


def build_index(chunks, collection=config.COLLECTION, persist_dir=config.CHROMA_DIR):
    """Embed the chunks and store them, replacing whatever the collection held."""
    store = open_store(collection, persist_dir)
    store.reset_collection()
    store.add_documents(chunks, ids=[c.metadata["chunk_id"] for c in chunks])
    return store


def metadata_filter(chunk_type=None, section=None):
    """Chroma `where` clause for the optional filters; None means no filter."""
    conditions = [{key: value} for key, value in (("chunk_type", chunk_type), ("section", section)) if value]
    if len(conditions) > 1:
        return {"$and": conditions}
    return conditions[0] if conditions else None


def search(store, query, k=config.TOP_K, chunk_type=None, section=None):
    """Top-k (chunk, cosine distance) pairs; a lower distance is a closer match."""
    return store.similarity_search_with_score(query, k=k, filter=metadata_filter(chunk_type, section))
