# RAG over PDFs with Tables

A retrieval-augmented generation pipeline that answers questions about a PDF containing text and financial tables, using a local LLM. Coursework for CMPE 259 (HW 5).

Everything lives in `RAG_PDF_TABLES.ipynb`: the notebook writes the Python modules, runs them, and shows the results.

## Stack

pdfplumber · LangChain · Chroma · Ollama (`qwen2.5:7b`, `nomic-embed-text`) · `BAAI/bge-reranker-base`

## Run it

```bash
ollama pull qwen2.5:7b
ollama pull nomic-embed-text
python -m venv .venv && source .venv/bin/activate
pip install jupyter ipykernel
```

Then open `RAG_PDF_TABLES.ipynb` and run the cells from the top. The setup section installs the pinned dependencies.

After that, the web app runs with:

```bash
streamlit run app.py
```

## Data

`data/nvidia_q3_fy2027_press_release.pdf` is NVIDIA's third quarter fiscal 2027 earnings press release, saved from the company's investor relations site.
