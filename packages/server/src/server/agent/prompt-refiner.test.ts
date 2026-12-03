import { describe, expect, test, vi } from "vitest";
import type { AgentTimelineItem } from "./agent-sdk-types.js";
import {
  extractRecentConversationMessages,
  formatRefinedPromptResponse,
  parseRefineCommand,
  refinePrompt,
  resolveRefineProviderConfig,
} from "./prompt-refiner.js";

describe("parseRefineCommand", () => {
  test("matches bare /refine and /refine with extra input", () => {
    expect(parseRefineCommand("/refine")).toEqual({ matched: true, extraInput: "" });
    expect(parseRefineCommand("  /REFINE   focus on error handling  ")).toEqual({
      matched: true,
      extraInput: "focus on error handling",
    });
    expect(parseRefineCommand("/refine\nline 1\nline 2")).toEqual({
      matched: true,
      extraInput: "line 1\nline 2",
    });
  });

  test("does not match non-refine commands or normal prompts", () => {
    expect(parseRefineCommand("/refinement")).toEqual({ matched: false });
    expect(parseRefineCommand("/compact")).toEqual({ matched: false });
    expect(parseRefineCommand("please refine this")).toEqual({ matched: false });
  });
});

describe("extractRecentConversationMessages", () => {
  test("keeps only the last 4 user/assistant messages and skips /refine turns", () => {
    const timeline: AgentTimelineItem[] = [
      { type: "user_message", text: "msg 1" },
      { type: "assistant_message", text: "msg 2" },
      { type: "reasoning", text: "internal thought" },
      { type: "user_message", text: "msg 3" },
      { type: "assistant_message", text: "msg 4" },
      { type: "user_message", text: "/refine old" },
      { type: "user_message", text: "msg 5" },
      { type: "assistant_message", text: "msg 6" },
    ];
    expect(extractRecentConversationMessages(timeline, 4)).toEqual([
      { role: "user", text: "msg 3" },
      { role: "assistant", text: "msg 4" },
      { role: "user", text: "msg 5" },
      { role: "assistant", text: "msg 6" },
    ]);
  });
});

describe("resolveRefineProviderConfig", () => {
  test("prefers PASEO_REFINE_API_KEY, then GROQ_API_KEY, OPENROUTER_API_KEY, GEMINI_API_KEY", () => {
    expect(resolveRefineProviderConfig({})).toBeNull();
    expect(resolveRefineProviderConfig({ GROQ_API_KEY: "gsk_123" })).toEqual({
      kind: "openai",
      baseUrl: "https://api.groq.com/openai/v1",
      apiKey: "gsk_123",
      model: "openai/gpt-oss-20b",
    });
    expect(resolveRefineProviderConfig({ OPENROUTER_API_KEY: "or_123" })).toEqual({
      kind: "openai",
      baseUrl: "https://openrouter.ai/api/v1",
      apiKey: "or_123",
      model: "meta-llama/llama-3.3-70b-instruct:free",
    });
    expect(resolveRefineProviderConfig({ GEMINI_API_KEY: "gem_123" })).toEqual({
      kind: "gemini",
      apiKey: "gem_123",
      model: "gemini-2.5-flash",
    });
    expect(
      resolveRefineProviderConfig({
        PASEO_REFINE_API_KEY: "custom_123",
        PASEO_REFINE_BASE_URL: "https://example.com/v1/",
        PASEO_REFINE_MODEL: "custom-model",
        GROQ_API_KEY: "gsk_ignored",
      }),
    ).toEqual({
      kind: "openai",
      baseUrl: "https://example.com/v1",
      apiKey: "custom_123",
      model: "custom-model",
    });
  });
});

describe("formatRefinedPromptResponse", () => {
  test("wraps plain text in a markdown code block, strips fences in plain mode, and throws on empty", () => {
    expect(formatRefinedPromptResponse("Implement X with Y")).toBe(
      "```markdown\nImplement X with Y\n```",
    );
    const fenced = "```markdown\nImplement X\n```\n\nClarification: which DB?";
    expect(formatRefinedPromptResponse(fenced)).toBe(fenced);
    expect(formatRefinedPromptResponse(fenced, "plain")).toBe(
      "Implement X\n\nClarification: which DB?",
    );
    expect(() => formatRefinedPromptResponse("   ")).toThrow("empty response");
  });
});

describe("refinePrompt", () => {
  test("throws guidance error when there is no history or draft", async () => {
    await expect(refinePrompt({ timeline: [], extraInput: "" })).rejects.toThrow(
      "No prior conversation messages",
    );
  });

  test("throws when no API key is configured", async () => {
    await expect(
      refinePrompt({
        timeline: [{ type: "user_message", text: "build auth" }],
        env: {},
      }),
    ).rejects.toThrow("Prompt refinement requires an API key");
  });

  test("sends last 4 messages and extraInput to OpenAI-compatible provider and formats output", async () => {
    const fetchMock = vi.fn(async (_url: string | URL | Request, init?: RequestInit) => {
      const body = JSON.parse(String(init?.body)) as {
        model: string;
        messages: Array<{ role: string; content: string }>;
      };
      expect(body.model).toBe("openai/gpt-oss-20b");
      const userMsg = body.messages[1]?.content ?? "";
      expect(userMsg).not.toContain("oldest");
      expect(userMsg).toContain("m2");
      expect(userMsg).toContain("m5");
      expect(userMsg).toContain("add tests");
      return new Response(
        JSON.stringify({
          choices: [{ message: { content: "Refined prompt content" } }],
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    }) as unknown as typeof fetch;

    const result = await refinePrompt({
      timeline: [
        { type: "user_message", text: "oldest" },
        { type: "assistant_message", text: "m2" },
        { type: "user_message", text: "m3" },
        { type: "assistant_message", text: "m4" },
        { type: "user_message", text: "m5" },
      ],
      extraInput: "add tests",
      env: { GROQ_API_KEY: "gsk_test" },
      fetchFn: fetchMock,
    });

    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(result).toBe("```markdown\nRefined prompt content\n```");
  });
});
