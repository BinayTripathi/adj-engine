# Adjugation Engine (prototype)

Adjugation Engine finds files in a directory, extracts text (OCR for images and PDFs), and summarizes the content using an LLM.

Quick start

1. Install Python dependencies (recommended via Poetry):

   poetry add pdfplumber pillow pytesseract

2. Install the Tesseract OCR engine on your OS:

   - Windows: download from https://github.com/tesseract-ocr/tesseract or via package manager and add to PATH

3. Populate a `data/` directory at the project root with files (text, PDF, images).

4. Run the CLI:

   python scripts/run_summary.py "some query text" --base-dir ./data

   You can also ask specific questions about the matched documents using `-Q/--question` (repeatable) or provide a file of questions with `--questions-file` (one question per line):

   ```bash
   python scripts/run_summary.py "some query text" -Q "What is the main conclusion?" -Q "Any critical dates?" --questions-file questions.txt
   ```

Notes

- The code uses `pdfplumber` for PDF text extraction and `pytesseract` + `Pillow` for image OCR.
- Configure your LLM backend (OpenAI key in `OPENAI_API_KEY` or an Ollama endpoint) for summaries to work.

Installing dependencies

- Using Poetry (recommended):

  ```bash
  poetry add pdfplumber pillow pytesseract
  ```

- Windows: you must also install the Tesseract OCR engine and make sure it's on your PATH. Download from https://github.com/tesseract-ocr/tesseract/releases or use a package manager.

LLM configuration

- Preferred backends:
  - **ChatOllama / Ollama** (preferred)
  - **OpenAI** (fallback)

- ChatOllama:
  - If a ChatOllama integration is installed (`langchain_ollama.ChatOllama`), the code will instantiate it as `ChatOllama(model="llama3.1:latest", temperature=0)`.

- OpenAI:
  - If Ollama isn't available but LangChain's OpenAI is, it will be used as a fallback. The code wraps OpenAI to expose an `.invoke(prompt)` method so the rest of the code can call `.invoke` uniformly.

- If neither Ollama nor OpenAI is available, the library raises a clear `RuntimeError` instructing you to install/configure one of the supported backends.

Helper: get_default_llm()

- Use `get_default_llm()` to obtain the auto-detected LLM object (or `None` if none were found):

```python
from adjugation_engine.pipeline import get_default_llm
llm = get_default_llm()
if llm is None:
    print('No LLM found; configure OpenAI or ChatOllama')
else:
    # llm behaves like a callable or has .predict(prompt)
    print(llm('Summarize this text...'))
```


Files

- `adjugation_engine/reader.py`: file discovery and text extraction + OCR
- `adjugation_engine/pipeline.py`: searching and summarization orchestration
- `adjugation_engine/langgraph_adapter.py`: helper nodes and a small adapter to wire the pipeline into LangGraph
- `scripts/run_summary.py`: small CLI to run a query and print a summary

LangGraph integration

We provide a lightweight adapter in `adjugation_engine/langgraph_adapter.py` which exposes three LangGraph-friendly functions:

- `node_find_matching_files(query, base_dir)` → list of matching file paths
- `node_collect_texts_from_paths(paths)` → dict mapping path strings to extracted text
- `node_summarize_texts(texts_map)` → final summary string (uses LLM backends)

A convenience `run_sequential_graph(query, base_dir)` executes these steps in sequence without LangGraph; use this for local testing or if you don't have LangGraph installed.

If you'd like to construct a real LangGraph `Graph` programmatically, use `build_langgraph_graph()` from the adapter. It will attempt to build a `Graph` when a compatible `langgraph` package is available.

