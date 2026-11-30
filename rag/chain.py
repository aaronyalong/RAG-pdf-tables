"""LLM chain: RetrievalQA with a grounded prompt, returning the answer and its sources."""
from langchain_classic.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
from langchain_ollama import ChatOllama

from rag import config
from rag.index import metadata_filter

NUM_CTX = 8192  # context window; Ollama's 4,096-token default is too small for three table chunks

PROMPT = PromptTemplate.from_template(
    """You answer questions about a company's financial press release, using only the context below.

Rules:
- Use only facts stated in the context. If the answer is not there, reply exactly: Not found in the document.
- Give figures exactly as written, with their unit (each table says whether it is in millions or billions) and the period they refer to.
- If the question needs a calculation, show the numbers you used.
- Finish with the sources you used, for example (Table 3, page 5) or (page 2).

Context:
{context}

Question: {question}
Answer:"""
)

# How each retrieved chunk is shown to the LLM.
DOCUMENT_PROMPT = PromptTemplate.from_template("[{chunk_id}, page {page}]\n{page_content}")


def get_llm():
    return ChatOllama(model=config.LLM_MODEL, temperature=0, num_ctx=NUM_CTX)


def vector_retriever(store, k, chunk_type=None, section=None):
    """Plain similarity retriever with optional metadata filters."""
    search_kwargs = {"k": k}
    where = metadata_filter(chunk_type, section)
    if where:
        search_kwargs["filter"] = where
    return store.as_retriever(search_kwargs=search_kwargs)


def build_chain(retriever):
    """RetrievalQA that stuffs the retrieved chunks into the prompt."""
    return RetrievalQA.from_chain_type(
        llm=get_llm(),
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": PROMPT, "document_prompt": DOCUMENT_PROMPT},
    )


def ask(chain, question):
    """Return (answer, source chunks)."""
    result = chain.invoke({"query": question})
    return result["result"].strip(), result["source_documents"]
