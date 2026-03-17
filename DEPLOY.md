# Deploy Guide

This repository is a source-only version. It does not include local models, checkpoints,
MongoDB data, generated indexes, or cached runtime artifacts.

## 1. Clone the repository

```bash
git clone <your-repo-url>
cd <repo-dir>
```

## 2. Create environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-slim.txt
```

If you really need the original full environment, use `requirements.txt` instead. It is much heavier.

## 3. Prepare environment variables

Copy `.env.example` and export the values manually, or load them with your own shell tooling.

Minimum variables:

```bash
export PROJECT_ROOT=$(pwd)
export RUNTIME_ROOT=$(pwd)/runtime
export MODEL_ROOT=/path/to/models
export RERANKER_ROOT=/path/to/RAG-Retrieval

export LOCAL_LLM_BASE_URL=http://127.0.0.1:8000/v1
export LOCAL_LLM_MODEL_NAME=/path/to/your/local-llm
export SEMANTIC_CHUNK_URL=http://127.0.0.1:6000/v1/semantic-chunks

export MONGO_HOST=127.0.0.1
export MONGO_PORT=27017
export MONGO_DB_NAME=mydatabase
```

Optional external API variables:

```bash
export DOUBAO_API_KEY=...
export DOUBAO_BASE_URL=...
export DOUBAO_MODEL_NAME=...
```

## 4. Initialize runtime directories

```bash
python scripts/init_runtime_dirs.py
```

## 5. Prepare local resources on the server

You need these resources outside the repo:

- local LLM weights for generation
- embedding/reranker models under `MODEL_ROOT`
- reranker checkpoint under `RERANKER_ROOT` if you still use the tuned checkpoint path
- MongoDB service

## 6. Start auxiliary services

### semantic chunk service

```bash
bash scripts/start_semantic_chunk.sh
```

### local LLM service

```bash
bash scripts/start_local_llm.sh
```

### MongoDB

Use your server's MongoDB service, or start a local one:

```bash
bash scripts/start_mongodb.sh
```

## 7. Build indexes

```bash
python build_index.py
```

## 8. Run inference

```bash
python infer.py
```

## Known gaps

- `final_score.py` and training scripts still expect datasets that are not included in this slim repo.
- GPU-oriented code paths are still present in several modules.
- This guide has not been executed end-to-end in the current environment.
