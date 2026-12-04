# RagCola

**A lightweight, offline-first Retrieval-Augmented Generation (RAG) CLI for local documents and language models.**

RagCola is a command-line knowledge retrieval system that allows users to index, search, and interact with information stored across multiple document formats using locally hosted language models.

It combines SQLite, FTS5, and sqlite-vec to provide persistent storage, keyword retrieval, semantic search, and hybrid retrieval without requiring a remote vector database or cloud API.

RagCola supports Ollama and local GGUF models, making it suitable for private, offline-first knowledge management and document question answering.

---

## Features

- **Multi-format document ingestion:** Extract information from PDFs, Word documents, Excel spreadsheets, PowerPoint presentations, CSV, JSON, Markdown, text files, and source code.
- **Hybrid retrieval:** Combines keyword-based and semantic retrieval using Reciprocal Rank Fusion (RRF).
- **Local vector storage:** Stores embeddings directly in SQLite using sqlite-vec.
- **Full-text search:** Uses SQLite FTS5 for efficient keyword retrieval.
- **Local LLM inference:** Supports Ollama and GGUF models.
- **Independent model backends:** Use different models for embedding generation and text generation.
- **Persistent knowledge base:** Indexed documents and their embeddings remain available between sessions.
- **Incremental indexing:** Skips unchanged files using SHA-256 content hashes.
- **Interactive chat:** Ask follow-up questions using retrieved document context and limited conversation history.
- **Source attribution:** Answers identify retrieved sources using source labels.
- **Lightweight architecture:** No LangChain, LlamaIndex, cloud APIs, or external vector database required.

## Architecture

```text
                  DOCUMENT SOURCES
       PDF | DOCX | XLSX | PPTX | CSV
          TXT | MD | JSON | XML | CODE
                       |
                       v
              DOCUMENT EXTRACTION
                       |
                       v
                 TEXT CHUNKING
                       |
                       v
              EMBEDDING GENERATION
                       |
                       v
             SQLITE KNOWLEDGE STORE
             /                   \
            v                     v
      SQLite FTS5             sqlite-vec
      Keyword Index           Vector Index
            |                     |
            v                     v
       KEYWORD SEARCH        SEMANTIC SEARCH
            |                     |
            +----------+----------+
                       |
                       v
             RECIPROCAL RANK FUSION
                       |
                       v
                TOP-K RETRIEVAL
                       |
                       v
                CONTEXT ASSEMBLY
                       |
                       v
                 LLM INFERENCE
                 /           \
                v             v
             OLLAMA          GGUF
                \             /
                 \           /
                       |
                       v
                GENERATED ANSWER
                 + SOURCE LABELS
```

### Technology Stack

| Component | Technology |
|---|---|
| Language | Python |
| CLI | argparse |
| Primary database | SQLite |
| Keyword retrieval | SQLite FTS5 |
| Vector retrieval | sqlite-vec |
| Embedding generation | Ollama / GGUF |
| Text generation | Ollama / GGUF |
| PDF extraction | pypdf |
| DOCX extraction | python-docx |
| XLSX extraction | openpyxl |
| PPTX extraction | python-pptx |

## Requirements

- Python 3.10 or newer.
- SQLite with support for loadable extensions.
- sqlite-vec.
- Ollama or llama-cpp-python.
- An embedding model.
- A text-generation model for question answering.

Optional document extraction dependencies:

- pypdf
- python-docx
- openpyxl
- python-pptx

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/henrynyoike/RagCola.git
cd RagCola
```

### 2. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install core dependencies

```bash
pip install "sqlite-vec==0.1.9"
```

### 4. Install document extraction dependencies

```bash
pip install pypdf python-docx openpyxl python-pptx
```

### 5. Install GGUF support (optional)

```bash
pip install llama-cpp-python
```

Ollama can be used independently without installing llama-cpp-python.

## Model Configuration

RagCola separates embedding generation from text generation.

This means the embedding model and generation model do not need to be the same.

### Ollama

Install Ollama and download the required models:

```bash
ollama pull nomic-embed-text
ollama pull llama3.2:1b
```

Start Ollama:

```bash
ollama serve
```

Default configuration:

| Purpose | Model |
|---|---|
| Embeddings | nomic-embed-text |
| Generation | llama3.2:1b |
| API endpoint | http://127.0.0.1:11434 |

### GGUF

RagCola can also load local GGUF models through llama-cpp-python.

Generation example:

```bash
python ragcola.py chat \
    --backend gguf \
    --model ~/Models/model.gguf \
    --context 4096 \
    --threads 2
```

For GGUF embedding, provide an embedding-capable GGUF model:

```bash
python ragcola.py index ~/Documents \
    --embed-backend gguf \
    --embed-model ~/Models/embedding-model.gguf
```

Not every GGUF model supports embedding generation. The model must be suitable for embedding mode.

## Usage

### 1. Index documents

Index an entire directory recursively:

```bash
python ragcola.py index ~/Documents
```

Index an individual file:

```bash
python ragcola.py index ~/Documents/research.pdf
```

Index without recursive directory traversal:

```bash
python ragcola.py index ~/Documents --no-recursive
```

Rebuild the entire knowledge base:

```bash
python ragcola.py index ~/Documents --rebuild
```

### 2. Search documents

Search the knowledge base without generating an LLM response:

```bash
python ragcola.py search "machine learning"
```

Change the number of retrieved chunks:

```bash
python ragcola.py search "neural networks" --top-k 10
```

Choose a retrieval method:

```bash
# Combined keyword and semantic retrieval
python ragcola.py search "neural networks" --mode hybrid

# Keyword retrieval only
python ragcola.py search "neural networks" --mode keyword

# Semantic retrieval only
python ragcola.py search "neural networks" --mode semantic
```

### 3. Ask questions

Ask a single question:

```bash
python ragcola.py ask "Explain the principles of neural networks" \
    --model llama3.2:1b
```

Specify a different generation model:

```bash
python ragcola.py ask "Summarize my research" \
    --backend ollama \
    --model qwen2.5:1.5b
```

Use GGUF:

```bash
python ragcola.py ask "Explain this document" \
    --backend gguf \
    --model ~/Models/model.gguf
```

### 4. Interactive chat

Start a persistent-in-session conversation:

```bash
python ragcola.py chat --model llama3.2:1b
```

Available interactive commands:

| Command | Action |
|---|---|
| `/exit` | Exit the session |
| `/clear` | Clear conversation history |

Conversation history is currently held in memory and is not persisted between separate chat sessions.

### 5. Manage the knowledge base

Display database statistics:

```bash
python ragcola.py stats
```

List indexed documents:

```bash
python ragcola.py sources
```

Remove a document:

```bash
python ragcola.py remove ~/Documents/research.pdf
```

## Retrieval System

RagCola uses hybrid retrieval to improve the relevance of retrieved information.

### Keyword retrieval

SQLite FTS5 provides full-text search.

It identifies document chunks containing relevant terms and returns ranked matches.

This is useful for:

- Technical terminology.
- Function and class names.
- Specific identifiers.
- Exact phrases and keywords.
- Numerical and domain-specific terminology.

### Semantic retrieval

sqlite-vec stores embedding vectors and performs vector similarity searches.

An embedding model converts document chunks and queries into numerical representations.

Semantic retrieval identifies conceptually related information even when the query and document use different wording.

### Hybrid retrieval

RagCola combines keyword and semantic results using Reciprocal Rank Fusion.

The current implementation uses:

\[
RRF(d)=\sum_{r \in R}\frac{1}{60+rank_r(d)}
\]

Where:

- \(d\) is a retrieved document chunk.
- \(R\) represents the retrieval result lists.
- \(rank_r(d)\) is the position of the chunk in a retrieval list.
- 60 is the RRF rank constant.

This allows results from different retrieval systems to be combined without directly comparing their raw scores.

## Document Processing

RagCola extracts text from supported files before splitting it into chunks.

### Supported formats

| Category | Extensions |
|---|---|
| Text | TXT, MD, RST, LOG |
| Programming | PY, C, H, CPP, HPP, GO, RS, JAVA, JS, TS, JSX, TSX |
| Web | HTML, HTM, CSS |
| Structured data | JSON, XML, YAML, YML, TOML |
| Configuration | INI, CFG, CONF, ENV |
| Data | CSV, TSV, SQL |
| Shell | SH, BASH, ZSH |
| Documents | PDF, DOCX, XLSX, PPTX |
| Technical writing | TEX |

Some formats require their corresponding optional Python packages.

### Chunking

The default chunking configuration is:

| Parameter | Default |
|---|---:|
| Chunk size | 900 characters |
| Overlap | 140 characters |

Change these values during indexing:

```bash
python ragcola.py index ~/Documents \
    --chunk-size 1200 \
    --overlap 200
```

Chunk overlap helps preserve context across adjacent chunks.

### Incremental indexing

RagCola calculates SHA-256 hashes for source files.

When a file has not changed, its existing indexed content is retained instead of being extracted, chunked, and embedded again.

Modified files are reprocessed.

Use `--rebuild` to regenerate the complete index.

## Database Structure

The default database location is:

```text
~/.ragcola/ragcola.db
```

The database contains the following primary tables:

| Table | Purpose |
|---|---|
| documents | Source file information and hashes |
| chunks | Extracted document chunks |
| chunks_fts | SQLite FTS5 keyword index |
| chunk_vectors | sqlite-vec embedding index |
| settings | Embedding model and vector configuration |

Change the database location using:

```bash
python ragcola.py --db ./knowledge.db stats
```

The database option must appear before the subcommand.

## CLI Reference

```text
ragcola.py [OPTIONS] COMMAND
```

Available commands:

| Command | Description |
|---|---|
| index | Extract, chunk, embed and index documents |
| search | Retrieve relevant chunks |
| ask | Answer a single question |
| chat | Start interactive RAG chat |
| stats | Display knowledge base statistics |
| sources | List indexed files |
| remove | Remove a source document |

Common options:

| Option | Description |
|---|---|
| --db | Custom SQLite database path |
| --backend | Generation backend: ollama or gguf |
| --model | Generation model name or GGUF path |
| --embed-backend | Embedding backend |
| --embed-model | Embedding model name or GGUF path |
| --top-k | Number of retrieved chunks |
| --mode | hybrid, keyword or semantic |
| --context | GGUF context window |
| --threads | CPU thread limit |
| --temperature | Generation temperature |
| --max-context | Maximum assembled context characters |

## Design Principles

RagCola follows several architectural principles:

1. **Local-first:** Documents, indexes, and inference remain on the local machine.
2. **Backend independence:** Retrieval, embeddings, and generation are separate components.
3. **Minimal infrastructure:** No remote database or application server is required.
4. **Persistent storage:** Indexing survives application restarts.
5. **Resource awareness:** Avoid unnecessary heavyweight frameworks and dependencies.
6. **Source traceability:** Retrieved information is associated with its originating file and chunk.
7. **Extensibility:** New extraction formats and inference backends can be added without replacing the core retrieval architecture.

## Current Limitations

RagCola is an evolving project. The current implementation has several limitations:

- Scanned PDFs do not undergo OCR.
- PDF page labels are extracted as text, but precise page-level source citations are not yet implemented.
- Retrieval quality depends on the selected embedding model.
- The current chunker is primarily character-based rather than fully document-structure-aware.
- Conversation history is not persisted.
- No automatic OCR, image understanding, or multimodal retrieval.
- No cross-encoder reranking.
- No automatic synchronization of deleted files in indexed directories.
- GGUF embedding requires a compatible embedding model.
- SQLite must support loading the sqlite-vec extension.

## Roadmap

### v2.x — Retrieval improvements

- [ ] Configurable hybrid retrieval weights.
- [ ] BM25 tuning.
- [ ] Cross-encoder reranking.
- [ ] Query expansion.
- [ ] Metadata filtering.
- [ ] Improved document-aware chunking.
- [ ] Better PDF page-level citations.

### v2.x — Knowledge management

- [ ] Automatic detection of deleted source files.
- [ ] Document collections and namespaces.
- [ ] Persistent conversation sessions.
- [ ] Import and export knowledge bases.
- [ ] Configurable indexing profiles.

### v3.x — Advanced RAG

- [ ] Multi-query retrieval.
- [ ] Context compression.
- [ ] Parent-child retrieval.
- [ ] Hierarchical document indexing.
- [ ] Retrieval evaluation and benchmarking.
- [ ] Optional OCR integration.
- [ ] Multimodal document support.

## License

MIT License.

---

**RagCola — Your documents. Your models. Your knowledge.**
