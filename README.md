# HomeGPT — Fully Local ChatGPT-Style Assistant

HomeGPT is a privacy-first, offline chat interface that mimics the ChatGPT UX while running entirely on your own hardware. A Python backend serves a local HuggingFace 20B model (no OpenAI calls), and a lightweight JavaScript frontend handles the conversation flow.

## Disclaimer

This app was 100% vibe coded as project for experimenting with the limits of OAI's Codex agent.

## Features
- Offline-first: uses local weights if present; will auto-download from HuggingFace when missing (unless `MODEL_AUTO_DOWNLOAD=0` or offline flags are set).
- ChatGPT-inspired UI with continuous conversation flow and keyboard shortcuts (Enter to send, Shift+Enter for newline).
- Streaming responses: UI updates token-by-token via `/api/chat/stream`.
- Single JSON API: success responses look like `{ "response": "..." }`, errors like `{ "error": "..." }`.
- Structured error handling when the model is unavailable or improperly configured.
- Unit tests (Jest) for client logic and Playwright E2E scaffolding with mocked API calls.

## Project Layout
```
README.md
requirements.txt
package.json
src/
  backend/
    model.py          # Local HF model wrapper (PyTorch)
    server.py         # Flask API + static file serving
  frontend/
    index.html
    app.js
    styles.css
tests/                # Jest unit tests
playwright-tests/     # Playwright E2E tests + config
```

## Prerequisites
- Python 3.10+
- Node.js 18+ (for running Jest/Playwright)
- Local copy of an open-source 20B model (default: `EleutherAI/gpt-neox-20b`) stored on disk
- Adequate GPU memory for inference (20B models generally require >= 24GB VRAM); use `USE_FAKE_MODEL=1` to run without the heavy weights

## Setup
1. **Python environment**
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

2. **Download the model locally (one-time, with internet access)**  
   You can let the server auto-download on first run, or pre-download manually:
   ```bash
   # Example: download gpt-neox-20b to ./models/gpt-neox-20b
   huggingface-cli download EleutherAI/gpt-neox-20b --local-dir ./models/gpt-neox-20b --local-dir-use-symlinks False
   ```
   After downloading, keep the files offline and point `MODEL_NAME_OR_PATH` to the local directory. Auto-download is enabled by default when the model is missing and the environment is not in offline mode.

3. **Offline environment variables**
   ```bash
   # Optional: force offline (skip auto-download)
   # export HF_HUB_OFFLINE=1
   # export TRANSFORMERS_OFFLINE=1

   # Optional: auto-download toggle and location
   # export MODEL_AUTO_DOWNLOAD=0        # disable download attempts
   # export MODEL_DOWNLOAD_DIR=./models  # force download location

   # Optional: logging verbosity (DEBUG, INFO, WARNING, ERROR)
   # export LOG_LEVEL=DEBUG
   # Optional tuning
   export MODEL_NAME_OR_PATH=./models/gpt-neox-20b
   export MAX_NEW_TOKENS=256
   export TEMPERATURE=0.7
   export LLM_DEVICE=auto      # or "cuda", "cpu"
   ```

## Running the backend (serves API + frontend)
- **Fast, no-weights smoke test (uses a tiny fake model):**
  ```bash
  USE_FAKE_MODEL=1 python -m src.backend.server
  ```
- **Full model:**
  ```bash
  MODEL_NAME_OR_PATH=./models/gpt-neox-20b python -m src.backend.server
  ```
The server listens on port `5000` by default and serves the frontend at `http://localhost:5000/`.

## API
- **POST `/api/chat`**
  - Request JSON: `{ "message": "text", "history": [{ "role": "user"|"assistant", "content": "..." }, ...] }`
  - Success: `{ "response": "text" }`
  - Errors: `{ "error": "description" }` with appropriate HTTP status (e.g., 400 for bad input, 503 when the model is unavailable).
- **POST `/api/chat/stream`** (streaming ChatGPT-style UI)
  - Same request JSON as `/api/chat`.
  - Response is newline-delimited JSON chunks: `{"delta": "partial text"}` repeated, followed by `{"done": true}`. Error chunks look like `{"error": "description"}`.
- **GET `/api/health`**
  - Returns `{ "status": "ok" | "model_error", "model_ready": bool, "error": "..." | null }`.

## Frontend
No build step required. The Flask server serves `src/frontend/` directly. Keyboard shortcuts match the ChatGPT flow (Enter to send, Shift+Enter for newline). The UI polls `/api/health` once on load to report model readiness.

## Testing
Install Node dependencies (requires cached/offline packages):
```bash
npm install
npm test                    # Jest unit tests in /tests
npm run playwright:test     # Playwright tests (expects the frontend to be reachable at BASE_URL or http://localhost:5000)
```
For Playwright, ensure the server is running; the tests mock API responses, so the model is never invoked.

## Troubleshooting
- **"Model is not ready" / 503:** Confirm `MODEL_NAME_OR_PATH` points to your local weights. If you want auto-download, ensure the environment is online and `MODEL_AUTO_DOWNLOAD=1`; if you want offline-only behavior, set `HF_HUB_OFFLINE=1`.
- **Out of memory:** Lower `MAX_NEW_TOKENS`, switch to a smaller model, or set `LLM_DEVICE=cpu` (much slower) or `device_map="auto"` via the env var.
- **Frontend cannot reach API:** Check that Flask is running on the expected port and that `BASE_URL` is set when running Playwright.
- **Torch/transformers import errors:** Reinstall dependencies from `requirements.txt` inside a clean virtual environment.

## Packaging
Create a distributable archive once everything is ready:
```bash
zip -r home-gpt.zip README.md src tests playwright-tests package.json requirements.txt
```
The resulting `home-gpt.zip` will contain the required root layout (`README.md`, `/src`, `/tests`, `/playwright-tests`).
