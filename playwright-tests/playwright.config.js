const { defineConfig } = require("@playwright/test");

module.exports = defineConfig({
  testDir: "./playwright-tests",
  timeout: 30000,
  use: {
    baseURL: process.env.BASE_URL || "http://localhost:5000",
    headless: true,
  },
});
