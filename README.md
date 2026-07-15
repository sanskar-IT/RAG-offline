# 📑 RAG with Cross-Encoders Re-ranking (Offline Edition)

An offline, purely local Retrieval-Augmented Generation (RAG) application utilizing local Ollama models and an elegant cross-encoder for re-ranking. This fork has been highly optimized to run out-of-the-box on Windows environments without requiring complex C++ compiler setups.

## 🚀 Key Features
- **Local LLM Inference**: Powered by `lfm2.5-thinking:latest` via [Ollama](https://ollama.com).
- **Local Embeddings**: Powered by `mxbai-embed-large:latest` via Ollama.
- **Pure-Python Vector Store Fallback**: Uses a custom SQLite and NumPy-based vector store if ChromaDB fails to compile (e.g., on Windows Python 3.12 without MSVC).
- **Cross-Encoder Re-ranking**: Uses `ms-marco-MiniLM-L-6-v2` to drastically improve retrieval accuracy.

## 🤖 Prerequisites
- [Ollama](https://ollama.com/download) installed and running locally.
- Python > 3.10 (tested on Python 3.12).
- Ensure the required models are pulled in Ollama:
  ```sh
  ollama pull lfm2.5-thinking:latest
  ollama pull mxbai-embed-large:latest
  ```

## 🔨 Setting up locally

Create virtualenv and install dependencies:

```sh
make setup
```

*(On Windows, you can manually run:)*
```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements/requirements-dev.txt -r requirements/requirements.txt
```

## ⚡️ Running the application

```sh
make run
```
*(On Windows: `.venv\Scripts\streamlit run app.py`)*

## 🔧 FAQ & Troubleshooting (Conversation Reference)

This repository includes critical fixes identified during a collaborative AI pair-programming session.

### 1. `chroma-hnswlib` Compilation Fails on Windows (Python 3.12)
**Issue:** `error: Microsoft Visual C++ 14.0 or greater is required.`
**Solution:** The application gracefully falls back to a custom pure-Python `SimpleChromaDB` implementation (using `sqlite3` and `numpy`). This completely eliminates the need for C++ build tools while maintaining the exact same API.

### 2. `PermissionError: [WinError 32] The process cannot access the file`
**Issue:** Uploading a PDF on Windows triggers a file lock error when `PyMuPDFLoader` or `os.unlink` tries to access the `tempfile.NamedTemporaryFile`.
**Solution:** Explicitly closed the temporary file handle (`temp_file.close()`) immediately after writing the uploaded data, and wrapped the cleanup step in a `try-except` block to gracefully handle lingering file locks.

### 3. `IndexError: list index out of range` in Cross-Encoder
**Issue:** When querying without any processed documents, the cross-encoder attempts to rank an empty list.
**Solution:** Added a guard clause to handle empty document contexts and surface a user-friendly warning in the Streamlit UI instead of crashing. Also fixed implicit variable scoping of the `prompt` variable in the `re_rank_cross_encoders` function.
