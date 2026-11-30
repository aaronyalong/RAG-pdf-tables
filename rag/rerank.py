"""Reranker: a cross-encoder scores every (question, chunk) pair and reorders the retrieved chunks."""
from functools import lru_cache

from langchain_classic.retrievers import ContextualCompressionRetriever
from langchain_core.documents import BaseDocumentCompressor, Document
from sentence_transformers import CrossEncoder

from rag import config
from rag.chain import vector_retriever


@lru_cache(maxsize=1)
def load_model():
    return CrossEncoder(config.RERANK_MODEL)


def rerank(query, docs, top_n=None):
    """Sort chunks by cross-encoder score, best first; the score is stored in the metadata."""
    scores = load_model().predict([(query, doc.page_content) for doc in docs])
    ranked = sorted(zip(docs, scores), key=lambda pair: pair[1], reverse=True)
    return [Document(page_content=doc.page_content, metadata={**doc.metadata, "rerank_score": float(score)})
            for doc, score in ranked[:top_n]]


class CrossEncoderReranker(BaseDocumentCompressor):
    """Lets LangChain's ContextualCompressionRetriever call the reranker."""

    top_n: int = config.TOP_N

    def compress_documents(self, documents, query, callbacks=None):
        return rerank(query, list(documents), self.top_n)


def reranking_retriever(store, k=config.TOP_K, top_n=config.TOP_N, chunk_type=None, section=None):
    """Retrieve k chunks from the vector store, rerank them, keep the best top_n."""
    return ContextualCompressionRetriever(
        base_compressor=CrossEncoderReranker(top_n=top_n),
        base_retriever=vector_retriever(store, k, chunk_type, section),
    )
