const { test, expect } = require("@playwright/test");

test("chat UI submits and renders assistant response", async ({ page }) => {
  // Mock health and chat endpoints to keep the test fast and offline.
  await page.route("**/api/health", (route) =>
    route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({ status: "ok", model_ready: true, error: null }),
    }),
  );

  await page.route("**/api/chat/stream", (route) => {
    route.fulfill({
      status: 200,
      contentType: "application/json",
      body: '{"delta":"Hello from the mocked model."}\n{"done":true}\n',
    });
  });

  await page.goto("/");

  await page.getByPlaceholder("Send a message. Shift+Enter for new line.").click();
  await page.keyboard.type("Who are you?");
  await page.getByRole("button", { name: "Send message" }).click();

  await expect(page.locator(".message.assistant").last()).toContainText("Hello from the mocked model.");
});
