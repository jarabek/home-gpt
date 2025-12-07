import logging
import os
import time
from typing import List, Dict

import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
from threading import Thread


logger = logging.getLogger("homegpt.model")


class ModelNotReady(Exception):
    """Raised when the model cannot be loaded or is unavailable."""


def _should_use_fake_model() -> bool:
    return os.environ.get("USE_FAKE_MODEL", "").lower() in {"1", "true", "yes"}


def _should_auto_download() -> bool:
    return os.environ.get("MODEL_AUTO_DOWNLOAD", "1").lower() in {"1", "true", "yes"}


def _offline_mode_enabled() -> bool:
    flags = [os.environ.get("HF_HUB_OFFLINE", ""), os.environ.get("TRANSFORMERS_OFFLINE", "")]
    return any(str(flag).lower() in {"1", "true", "yes"} for flag in flags)


class FakeModel:
    """Lightweight stand-in used for tests and environments without the real weights."""

    def __init__(self) -> None:
        self.device = torch.device("cpu")

    def generate_text(self, prompt: str, max_new_tokens: int = 128) -> str:
        canned = (
            "This is an offline placeholder response. "
            "Install the local 20B model to get real completions."
        )
        return f"{canned} Prompt received: {prompt[:200]}"


class LocalLLM:
    """
    Wrapper around a HuggingFace causal language model that stays completely offline.
    """

    def __init__(
        self,
        model_name_or_path: str,
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        device: str | None = None,
        use_fake: bool = False,
        auto_download: bool = True,
    ) -> None:
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.use_fake = use_fake
        self.auto_download = auto_download
        self._fake = FakeModel() if use_fake else None
        self.model = None
        self.tokenizer = None
        self.offline_mode = _offline_mode_enabled()
        self.model_path = model_name_or_path
        logger.info(
            "Initializing LocalLLM path=%s max_new_tokens=%s temperature=%.2f auto_download=%s offline=%s use_fake=%s",
            model_name_or_path,
            max_new_tokens,
            temperature,
            auto_download,
            self.offline_mode,
            use_fake,
        )

        if self.use_fake:
            logger.warning("Using FakeModel; real LLM weights are not loaded.")
            return

        # Respect explicit offline settings but do not force offline by default (so we can auto-download).
        if self.offline_mode:
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
            os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
            logger.info("Offline mode detected; will not attempt network downloads.")

        self._load_or_download_model(device)


    @classmethod
    def from_env(cls) -> "LocalLLM":
        model_path = os.environ.get("MODEL_NAME_OR_PATH", "EleutherAI/gpt-neox-20b")
        max_new_tokens = int(os.environ.get("MAX_NEW_TOKENS", "256"))
        temperature = float(os.environ.get("TEMPERATURE", "0.7"))
        device = os.environ.get("LLM_DEVICE")
        use_fake = _should_use_fake_model()
        auto_download = _should_auto_download()
        return cls(
            model_name_or_path=model_path,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            device=device,
            use_fake=use_fake,
            auto_download=auto_download,
        )

    def _build_prompt(self, history: List[Dict[str, str]], user_message: str) -> str:
        """
        Turn chat history into a single text prompt with simple role tags.
        """
        segments: List[str] = []
        for entry in history:
            role = entry.get("role", "user")
            content = entry.get("content", "")
            if not content:
                continue
            label = "User" if role == "user" else "Assistant"
            segments.append(f"{label}: {content}")
        segments.append(f"User: {user_message}")
        segments.append("Assistant:")
        return "\n".join(segments)

    def generate_response(self, history: List[Dict[str, str]], user_message: str) -> str:
        if self.use_fake:
            return self._fake.generate_text(user_message, max_new_tokens=self.max_new_tokens)

        if not self.model or not self.tokenizer:
            raise ModelNotReady("Model was not initialized.")

        prompt = self._build_prompt(history, user_message)
        inputs = self.tokenizer(prompt, return_tensors="pt")

        # Move tensors to the same device as the model.
        device = self.model.device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        started = time.time()
        logger.info(
            "Generating response: history=%d user_chars=%d max_new_tokens=%d device=%s",
            len(history),
            len(user_message),
            self.max_new_tokens,
            device,
        )
        output_tokens = self.model.generate(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=True,
            temperature=self.temperature,
            pad_token_id=self.tokenizer.eos_token_id,
        )

        generated = output_tokens[0][inputs["input_ids"].shape[1] :]
        text = self.tokenizer.decode(generated, skip_special_tokens=True)
        duration = (time.time() - started) * 1000
        logger.info("Generation finished in %.1fms; output_chars=%d", duration, len(text))
        return text.strip()

    def stream_response(self, history: List[Dict[str, str]], user_message: str):
        """
        Yield incremental text chunks as the model generates them.
        """
        if self.use_fake:
            fake_full = self._fake.generate_text(user_message, max_new_tokens=self.max_new_tokens)
            for idx in range(0, len(fake_full), 32):
                yield fake_full[idx : idx + 32]
            return

        if not self.model or not self.tokenizer:
            raise ModelNotReady("Model was not initialized.")

        prompt = self._build_prompt(history, user_message)
        inputs = self.tokenizer(prompt, return_tensors="pt")
        device = self.model.device
        inputs = {k: v.to(device) for k, v in inputs.items()}

        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True, skip_special_tokens=True)
        gen_kwargs = dict(
            **inputs,
            max_new_tokens=self.max_new_tokens,
            do_sample=True,
            temperature=self.temperature,
            pad_token_id=self.tokenizer.eos_token_id,
            streamer=streamer,
        )

        logger.info(
            "Streaming generation start: history=%d user_chars=%d max_new_tokens=%d device=%s",
            len(history),
            len(user_message),
            self.max_new_tokens,
            device,
        )

        thread = Thread(target=self.model.generate, kwargs=gen_kwargs)
        thread.start()
        for text in streamer:
            if not text:
                continue
            yield text
        thread.join()
        logger.info("Streaming generation completed.")

    def _download_model(self, model_name_or_path: str) -> str:
        """
        Download model weights from HuggingFace when they are not available locally.
        """
        local_dir = os.environ.get("MODEL_DOWNLOAD_DIR")
        download_args = {
            "repo_id": model_name_or_path,
            "local_files_only": False,
        }
        if local_dir:
            download_args["local_dir"] = local_dir
            download_args["local_dir_use_symlinks"] = False

        logger.warning("Attempting model download for %s (target=%s)", model_name_or_path, download_args.get("local_dir"))
        return snapshot_download(**download_args)

    def _load_model(self, model_path: str, device: str | None, local_only: bool = True) -> None:
        logger.info(
            "Loading model from %s (local_only=%s) device=%s", model_path, local_only, device or "auto"
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            local_files_only=local_only,
        )

        device_map = "auto"
        torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32
        if device:
            device_map = device

        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch_dtype,
            device_map=device_map,
            local_files_only=local_only,
        )
        logger.info("Model load complete (dtype=%s device_map=%s)", torch_dtype, device_map)

    def _load_or_download_model(self, device: str | None) -> None:
        """
        Try loading locally first; if missing and allowed, download then load.
        """
        try:
            self._load_model(self.model_path, device=device, local_only=True)
            logger.info("Model loaded from local cache: %s", self.model_path)
            return
        except Exception as exc:  # noqa: BLE001
            logger.warning("Local model load failed: %s", exc)
            if self.offline_mode:
                raise ModelNotReady(
                    "Model not found locally and offline mode is enabled. "
                    "Download weights before starting the server."
                ) from exc
            if not self.auto_download:
                raise ModelNotReady(
                    "Model not found locally and automatic download is disabled. "
                    "Set MODEL_AUTO_DOWNLOAD=1 to enable downloading."
                ) from exc

        # Attempt download
        try:
            downloaded_path = self._download_model(self.model_path)
            self.model_path = downloaded_path
            self._load_model(downloaded_path, device=device, local_only=False)
            logger.info("Model downloaded and loaded from %s", downloaded_path)
        except Exception as exc:  # noqa: BLE001
            raise ModelNotReady(
                "Model could not be downloaded from HuggingFace. "
                "Ensure network access and a valid MODEL_NAME_OR_PATH."
            ) from exc
