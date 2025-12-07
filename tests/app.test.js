/**
 * @jest-environment jsdom
 */

const { TextEncoder } = require("util");

describe("frontend helpers", () => {
  const dom = `
    <div id="conversation"></div>
    <form id="chat-form"></form>
    <textarea id="prompt-input"></textarea>
    <button id="send-button"></button>
    <div id="status-line"></div>
    <div id="status-pill"></div>
  `;

  beforeEach(() => {
    document.body.innerHTML = dom;
    jest.resetModules();
    jest.clearAllMocks();
  });

  test("appendMessage renders and optionally persists", () => {
    const app = require("../src/frontend/app.js");
    expect(app.state.conversation).toHaveLength(0);

    const bubble = app.appendMessage("assistant", "Hello", { persist: true });
    expect(bubble.classList.contains("assistant")).toBe(true);
    expect(app.state.conversation).toHaveLength(1);
    expect(document.querySelectorAll(".message").length).toBe(2); // includes initial welcome message
  });

  test("buildPayload copies conversation history", () => {
    const app = require("../src/frontend/app.js");
    app.state.conversation.push({ role: "user", content: "Hi" });
    const payload = app.buildPayload("next");

    expect(payload.history).toHaveLength(1);
    expect(payload.history[0]).toEqual({ role: "user", content: "Hi" });
    expect(payload.message).toBe("next");
  });

  function mockStreamResponse(chunks) {
    const encoded = chunks.map((chunk) => new TextEncoder().encode(chunk));
    let index = 0;
    return {
      ok: true,
      body: {
        getReader: () => ({
          read: async () => {
            if (index < encoded.length) {
              return { value: encoded[index++], done: false };
            }
            return { value: undefined, done: true };
          },
        }),
      },
    };
  }

  test("requestCompletionStream streams deltas and returns full text", async () => {
    const app = require("../src/frontend/app.js");
    const streamed = ['{"delta":"Hel"}\n', '{"delta":"lo"}\n', '{"done":true}\n'];
    global.fetch = jest.fn().mockResolvedValue(mockStreamResponse(streamed));

    const onDelta = jest.fn();
    const result = await app.requestCompletionStream("ping", onDelta);

    expect(result).toBe("Hello");
    expect(global.fetch).toHaveBeenCalledTimes(1);
    expect(onDelta).toHaveBeenCalled();

    const [, config] = global.fetch.mock.calls[0];
    expect(config.method).toBe("POST");
    expect(JSON.parse(config.body)).toMatchObject({ message: "ping" });
  });

  test("requestCompletionStream surfaces API errors", async () => {
    const app = require("../src/frontend/app.js");
    const streamed = ['{"error":"model offline"}\n'];
    global.fetch = jest.fn().mockResolvedValue(mockStreamResponse(streamed));

    await expect(app.requestCompletionStream("ping")).rejects.toThrow("model offline");
  });
});
