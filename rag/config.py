"""Settings shared by every module."""

# Source document
PDF_PATH = "data/nvidia_q3_fy2027_press_release.pdf"
PAGES = (1, 9)  # pages 10-12 are the website footer, not the press release
DROP_LINES = (  # website navigation printed around the press release
    r"^Investors$",
    r"^News\b.*Investor Resources$",
    r"^Press Release Details$",
    r"^VIEW ALL NEWS$",
    r"^Source: NVIDIA",
)

# Chunking
CHUNK_SIZE = 800        # characters per text chunk
CHUNK_OVERLAP = 120
MAX_TABLE_CHARS = 1800  # a table longer than this is split by rows, header repeated

# Models (the first two are served by Ollama)
EMBED_MODEL = "nomic-embed-text"
LLM_MODEL = "qwen2.5:7b"
RERANK_MODEL = "BAAI/bge-reranker-base"

# Vector store
CHROMA_DIR = "chroma_db"
COLLECTION = "nvidia_q3_fy2027"

# Retrieval
TOP_K = 10  # chunks retrieved from the vector store
TOP_N = 3   # chunks kept after reranking and passed to the LLM
