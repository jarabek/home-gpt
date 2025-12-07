(function () {
  const state = {
    conversation: [],
    sending: false,
  };

  const conversationEl = document.getElementById("conversation");
  const formEl = document.getElementById("chat-form");
  const inputEl = document.getElementById("prompt-input");
  const sendButton = document.getElementById("send-button");
  const statusLine = document.getElementById("status-line");
  const statusPill = document.getElementById("status-pill");

  function setStatus(text) {
    statusLine.textContent = text;
  }

  function avatarLabel(role) {
    if (role === "assistant") return "AI";
    if (role === "system") return "!";
    return "You";
  }

  function createMessageBubble(role, content) {
    const wrapper = document.createElement("div");
    wrapper.className = `message ${role}`;

    const avatar = document.createElement("div");
    avatar.className = "avatar";
    avatar.textContent = avatarLabel(role);

    const contentBox = document.createElement("div");
    contentBox.className = "content";

    const label = document.createElement("div");
    label.className = "label";
    label.textContent = role === "assistant" ? "Assistant" : role === "system" ? "System" : "You";

    const text = document.createElement("div");
    text.className = "message-text";
    text.textContent = content;

    contentBox.appendChild(label);
    contentBox.appendChild(text);

    wrapper.appendChild(avatar);
    wrapper.appendChild(contentBox);
    return wrapper;
  }

  function scrollToBottom() {
    conversationEl.scrollTop = conversationEl.scrollHeight;
  }

  function appendMessage(role, content, options = { persist: false }) {
    const bubble = createMessageBubble(role, content);
    conversationEl.appendChild(bubble);
    scrollToBottom();

    if (options.persist) {
      state.conversation.push({ role, content });
    }

    return bubble;
  }

  function buildPayload(message) {
    return {
      message,
      history: state.conversation.map((item) => ({ ...item })),
    };
  }

  async function requestCompletionStream(message, onDelta) {
    const response = await fetch("/api/chat/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(buildPayload(message)),
    });

    if (!response.ok || !response.body) {
      throw new Error("The model is unavailable.");
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let fullText = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      let newlineIndex;
      while ((newlineIndex = buffer.indexOf("\n")) >= 0) {
        const line = buffer.slice(0, newlineIndex).trim();
        buffer = buffer.slice(newlineIndex + 1);
        if (!line) continue;

        let payload;
        try {
          payload = JSON.parse(line);
        } catch (_) {
          continue;
        }

        if (payload.error) {
          throw new Error(payload.error);
        }

        if (payload.delta) {
          fullText += payload.delta;
          if (typeof onDelta === "function") {
            onDelta(fullText, payload.delta);
          }
        }

        if (payload.done) {
          return fullText;
        }
      }
    }

    return fullText;
  }

  function disableInput(disabled) {
    state.sending = disabled;
    inputEl.disabled = disabled;
    sendButton.disabled = disabled;
  }

  async function handleSubmit(event) {
    event.preventDefault();
    if (state.sending) return;

    const message = inputEl.value.trim();
    if (!message) return;

    inputEl.value = "";
    disableInput(true);
    setStatus("Generating response...");

    appendMessage("user", message, { persist: false });
    const thinkingBubble = appendMessage("assistant", "", { persist: false });
    const textEl = thinkingBubble.querySelector(".message-text");

    try {
      const reply = await requestCompletionStream(message, (full) => {
        if (textEl) textEl.textContent = full;
        scrollToBottom();
      });
      if (textEl) textEl.textContent = reply;

      state.conversation.push({ role: "user", content: message });
      state.conversation.push({ role: "assistant", content: reply });
    } catch (err) {
      thinkingBubble.classList.add("error");
      if (textEl) {
        textEl.textContent = `Error: ${err.message}`;
      }
    } finally {
      setStatus("");
      disableInput(false);
      inputEl.focus();
      scrollToBottom();
    }
  }

  function autoResizeTextarea() {
    inputEl.style.height = "auto";
    inputEl.style.height = `${inputEl.scrollHeight}px`;
  }

  async function checkHealth() {
    try {
      const res = await fetch("/api/health");
      const data = await res.json();
      if (res.ok && data.model_ready) {
        statusPill.textContent = "Model ready • Offline";
        statusPill.style.background = "rgba(34, 197, 94, 0.12)";
      } else {
        statusPill.textContent = "Model offline";
        statusPill.style.background = "rgba(248, 113, 113, 0.15)";
      }
    } catch (_) {
      statusPill.textContent = "Server unreachable";
      statusPill.style.background = "rgba(248, 113, 113, 0.15)";
    }
  }

  function init() {
    appendMessage(
      "assistant",
      "You are connected to HomeGPT. This chat runs entirely on your local hardware. Ask me anything to begin.",
      { persist: false },
    );
    autoResizeTextarea();
    checkHealth();
  }

  formEl.addEventListener("submit", handleSubmit);
  inputEl.addEventListener("input", autoResizeTextarea);
  inputEl.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      handleSubmit(event);
    }
  });

  init();

  if (typeof module !== "undefined") {
    module.exports = {
      state,
      buildPayload,
      createMessageBubble,
      appendMessage,
      requestCompletionStream,
    };
  }
})();
