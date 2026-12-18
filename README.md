# Local AI Studio

![Local AI Studio banner](assets/social-preview.png)

**Local LLM workspace and file-oriented coding assistant · v1.5.1 (development preview)**

[فارسی](README.fa.md) | [Original Persian guides](README_FA.md)

Local AI Studio brings local inference, project files, indexed conversation history and model management into a browser-based workspace. It uses FastAPI, SQLite FTS5 and a local inference server. Model weights are not included. After dependencies and models are installed, ordinary inference and file operations can run offline.

## Highlights

- Persian (RTL) and English (LTR) interfaces sharing one local conversation database. Switch languages using the sidebar or visit `/` and `/en`.
- Streaming model responses, Markdown/code rendering, separate code-copy controls, and per-chat token statistics.
- Import ZIP archives, inspect manifests, map projects, locate symbols, read targeted line ranges and search indexed text.
- Revision-backed file editing, undo, file downloads and ZIP export.
- GGUF metadata inspection and supervised Windows `llama-server.exe` launch; optional Transformers/safetensors engine.
- Version-aware CPU/GPU offloading parameters, adjustable context and KV cache. Optional vision for supported GGUF models with a projector.
- SQLite FTS5 virtual context library and retrieval of older conversations. This is lexical retrieval, not vector embeddings or a guaranteed million-token model context.

## Screenshots

Actual interface rendered in Chromium with a Python bridge to the running FastAPI server (direct browser loopback navigation was unavailable in the build environment). No LLM was loaded. The project view contains an uploaded demonstration Python file, not generated model output.

| English | فارسی |
| --- | --- |
| ![English workspace](assets/screenshots/studio-en.png) | ![Persian workspace](assets/screenshots/studio-fa.png) |
| ![English model manager](assets/screenshots/models-en.png) | ![Persian model manager](assets/screenshots/models-fa.png) |
| ![English project explorer](assets/screenshots/project-en.png) | ![Persian project explorer](assets/screenshots/project-fa.png) |

## Getting started

Requires Python 3.10+ and an installed local model runtime. On Windows, run `START_AI_STUDIO.bat` and open `http://127.0.0.1:7860/en` (English) or `http://127.0.0.1:7860/` (Persian). The first setup downloads Python dependencies. If the browser opens before the server is ready, reload the page.

Manual installation (PowerShell, in this repository):

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 7860
```

Start an OpenAI-compatible local inference server on port 8080 (the original integration targets llama.cpp), or use Model Manager to select a complete GGUF model and a compatible `llama-server.exe`. Optional `INSTALL_SAFETENSORS.bat` prepares a separate Transformers environment; `INSTALL_CUDA_ACCELERATION.bat` is the original optional NVIDIA installer and may require a compatible driver and available package wheels. Do not run an installer merely to view the interface. Do not use externally sourced models or executables without verifying their provenance. Strata compatibility has not been tested.

## Architecture

```text
Browser UI (FA/EN) -> FastAPI REST + SSE -> Agent -> local inference :8080
                         |                 |
                         |                 +-- bounded file tools / optional Python
                         +-- SQLite / FTS5 + per-chat workspaces
                         +-- model manager / runtime metadata
```

`backend/agent.py` handles inference and tool rounds; `store.py` handles chat history, memory and indexes; `workspace.py` implements uploads, safe path resolution, file revisions and export; `model_manager.py` and `performance.py` manage runtime configuration. `frontend/index.html` and `app.js` are Persian; `index-en.html` and `app-en.js` are English. The phrase catalog records the original translation pass; both views share the API and CSS. Future UI edits must be mirrored in both views.

## Safety and limitations

- Local personal application only. Bind to `127.0.0.1`, not a public or shared network. There is no multi-user authentication or encrypted local storage.
- Python execution is opt-in, **not sandboxed** and can access files and network under your OS permissions. Treat all model outputs, uploads and tool calls as untrusted. Use a disposable restricted environment for untrusted code. Model-generated edits can change workspace files.
- The reported context is not proof of useful inference across that context. Estimated token counts and hardware detection are not benchmarks.
- The English view covers fixed frontend text and main chat status/validation and deterministic ZIP summary. Some backend model-manager, native file-dialog, tool error and original documentation text remains Persian; model output follows the model and user prompt.
- No real LLM, CUDA, vision, Transformers launch or Windows runtime was tested in the packaging environment. No OCR, vector embeddings, internet agent or secure execution sandbox is included.
- Preserve `data/` and your virtual environments when updating an existing installation. Never upload local chats, configuration, model weights or workspace files to GitHub.

## Tests

```powershell
python -m pip install -r requirements.txt pytest httpx
python -m pytest -q
```

Run in a clean checkout, not a live personal installation. 48 tests passed in the packaging environment (43 original + 5 localization tests). JavaScript syntax checks passed for both views. Chromium checks rendered both languages and opened model management/project explorer with actual FastAPI requests through the bridge. Tests use mocked inference; they do not certify real model behavior or security.

## About the Creator & AI-Assisted Development

**Iron Crow — Unity Game Developer & AI-Assisted Project Engineer**

My primary specialization is game development in Unity. I engineered this project: its concept, requirements, workflows, design decisions, roadmap and overall direction. Coding and implementation were carried out with the assistance of OpenAI's GPT models (ChatGPT), under my direction. The projects in my GitHub portfolio are AI-assisted creations.

**Project Engineering & Direction:** Iron Crow  
**Coding & Implementation Assistance:** OpenAI GPT / ChatGPT

Human Engineering × Artificial Intelligence

## License

Released under the [MIT License](LICENSE).
