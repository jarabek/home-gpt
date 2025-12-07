import json
import logging
import os
import time
from pathlib import Path
from typing import List, Dict

from flask import Flask, Response, jsonify, request, send_from_directory, stream_with_context

from .model import LocalLLM, ModelNotReady


LOG_LEVEL = os.environ.get("LOG_LEVEL", "INFO").upper()
logging.basicConfig(
    level=LOG_LEVEL,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("homegpt.server")


FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

app = Flask(
    __name__,
    static_folder=str(FRONTEND_DIR),
    static_url_path="",
)

# Load the model once at startup. If it fails, we keep the error to surface via the API.
logger.info("Starting HomeGPT server with log level %s", LOG_LEVEL)
llm = None
model_load_error: Exception | None = None
try:
    llm = LocalLLM.from_env()
    logger.info("Model loaded successfully")
except Exception as exc:  # noqa: BLE001
    model_load_error = exc
    logger.error("Model failed to load: %s", exc)


def _normalize_history(raw_history) -> List[Dict[str, str]]:
    if not isinstance(raw_history, list):
        return []
    cleaned: List[Dict[str, str]] = []
    for entry in raw_history:
        if not isinstance(entry, dict):
            continue
        role = entry.get("role", "user")
        content = entry.get("content", "")
        cleaned.append({"role": role, "content": str(content)})
    return cleaned


@app.route("/api/chat", methods=["POST"])
def chat():
    if model_load_error:
        logger.warning("Chat request rejected: model not ready: %s", model_load_error)
        return (
            jsonify(
                {
                    "error": (
                        "Model is not ready. "
                        "Ensure local 20B weights are available and restart the server."
                    )
                }
            ),
            503,
        )

    payload = request.get_json(silent=True) or {}
    message = str(payload.get("message", "")).strip()
    history = _normalize_history(payload.get("history", []))

    if not message:
        logger.warning("Chat request missing message field")
        return jsonify({"error": "The 'message' field is required."}), 400

    logger.info(
        "Chat request accepted: history_len=%d message_chars=%d",
        len(history),
        len(message),
    )

    started = time.time()
    try:
        response_text = llm.generate_response(history=history, user_message=message)
    except ModelNotReady as exc:
        logger.error("Model not ready during generation: %s", exc)
        return jsonify({"error": str(exc)}), 503
    except Exception as exc:  # noqa: BLE001
        logger.exception("Inference failed")
        return jsonify({"error": f"Inference failed: {exc}"}), 500
    duration = (time.time() - started) * 1000
    logger.info("Chat response produced in %.1fms (chars=%d)", duration, len(response_text))

    return jsonify({"response": response_text})


@app.route("/api/chat/stream", methods=["POST"])
def chat_stream():
    if model_load_error:
        logger.warning("Stream request rejected: model not ready: %s", model_load_error)
        return jsonify({"error": "Model is not ready. Ensure weights are available."}), 503

    payload = request.get_json(silent=True) or {}
    message = str(payload.get("message", "")).strip()
    history = _normalize_history(payload.get("history", []))

    if not message:
        return jsonify({"error": "The 'message' field is required."}), 400

    logger.info(
        "Streaming chat request accepted: history_len=%d message_chars=%d",
        len(history),
        len(message),
    )

    def generate():
        started = time.time()
        try:
            for delta in llm.stream_response(history=history, user_message=message):
                yield json.dumps({"delta": delta}) + "\n"
            yield json.dumps({"done": True}) + "\n"
            duration = (time.time() - started) * 1000
            logger.info("Streaming response finished in %.1fms", duration)
        except ModelNotReady as exc:
            logger.error("Model not ready during streaming: %s", exc)
            yield json.dumps({"error": str(exc)}) + "\n"
        except Exception as exc:  # noqa: BLE001
            logger.exception("Streaming inference failed")
            yield json.dumps({"error": f"Inference failed: {exc}"}) + "\n"

    return Response(stream_with_context(generate()), mimetype="application/json")


@app.route("/api/health", methods=["GET"])
def health():
    logger.debug("Health check requested; ready=%s", model_load_error is None)
    return jsonify(
        {
            "status": "ok" if not model_load_error else "model_error",
            "model_ready": model_load_error is None,
            "error": str(model_load_error) if model_load_error else None,
        }
    )


@app.route("/")
def root():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/<path:path>")
def static_files(path):
    target = Path(app.static_folder) / path
    if target.exists():
        return send_from_directory(app.static_folder, path)
    return send_from_directory(app.static_folder, "index.html")


@app.errorhandler(404)
def not_found(_):
    return jsonify({"error": "Not found"}), 404


@app.errorhandler(500)
def internal_error(error):
    return jsonify({"error": f"Server error: {error}"}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(host="0.0.0.0", port=port, debug=debug)
