import type { AgentSlashCommand, AgentTimelineItem } from "./agent-sdk-types.js";

export const REFINE_SLASH_COMMAND: AgentSlashCommand = {
  name: "refine",
  description: "Refine the last 4 conversation messages into a clear, self-contained prompt",
  argumentHint: "[optional focus or draft]",
  kind: "command",
};

export interface ConversationMessage {
  role: "user" | "assistant";
  text: string;
}

export type RefineProviderConfig =
  | {
      kind: "openai";
      baseUrl: string;
      apiKey: string;
      model: string;
    }
  | {
      kind: "gemini";
      apiKey: string;
      model: string;
    };

const REFINE_TIMEOUT_MS = 15_000;
const DEFAULT_GROQ_BASE_URL = "https://api.groq.com/openai/v1";
const DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b";
const DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1";
const DEFAULT_OPENROUTER_MODEL = "meta-llama/llama-3.3-70b-instruct:free";
const DEFAULT_GEMINI_MODEL = "gemini-2.5-flash";

const REFINE_SYSTEM_PROMPT = [
  "You are an expert prompt engineer.",
  "Your task is to transform the provided conversation context (and optional user draft/focus) into a clear, structured, self-contained prompt.",
  "",
  "Rules:",
  "- Preserve all important requirements, constraints, technical details, and decisions.",
  "- Remove ambiguity, repetition, and irrelevant information.",
  "- Do NOT invent missing requirements or unstated assumptions.",
  "- Return the refined prompt inside a single Markdown fenced code block (```markdown ... ```).",
  "- Ask concise clarification questions ONLY when genuinely necessary; if needed, place them briefly after the code block.",
].join("\n");

export function parseRefineCommand(
  text: string,
): { matched: true; extraInput: string } | { matched: false } {
  const match = text.trim().match(/^\/refine(?:\s+([\s\S]*))?$/i);
  if (!match) return { matched: false };
  return { matched: true, extraInput: (match[1] ?? "").trim() };
}

export function extractRecentConversationMessages(
  timeline: readonly AgentTimelineItem[],
  limit = 4,
): ConversationMessage[] {
  if (limit <= 0) return [];
  const messages: ConversationMessage[] = [];
  for (const item of timeline) {
    if (item.type === "user_message" && item.text.trim()) {
      if (parseRefineCommand(item.text).matched) continue;
      messages.push({ role: "user", text: item.text.trim() });
    } else if (item.type === "assistant_message" && item.text.trim()) {
      messages.push({ role: "assistant", text: item.text.trim() });
    }
  }
  return messages.slice(-limit);
}

/**
 * Note: For now, Groq (GROQ_API_KEY) is the primary configured refinement provider
 * and is used directly without an explicit opt-in flag or destination disclosure.
 * Revisit explicit opt-in / provider visibility before broadening provider defaults.
 */
export function resolveRefineProviderConfig(
  env: NodeJS.ProcessEnv = process.env,
): RefineProviderConfig | null {
  const customModel = env.PASEO_REFINE_MODEL?.trim();
  const customKey = env.PASEO_REFINE_API_KEY?.trim();
  if (customKey) {
    if (env.PASEO_REFINE_PROVIDER?.trim().toLowerCase() === "gemini") {
      return {
        kind: "gemini",
        apiKey: customKey,
        model: customModel || DEFAULT_GEMINI_MODEL,
      };
    }
    return {
      kind: "openai",
      baseUrl: (env.PASEO_REFINE_BASE_URL?.trim() || DEFAULT_GROQ_BASE_URL).replace(/\/+$/, ""),
      apiKey: customKey,
      model: customModel || DEFAULT_GROQ_MODEL,
    };
  }

  const groqKey = env.GROQ_API_KEY?.trim();
  if (groqKey) {
    return {
      kind: "openai",
      baseUrl: DEFAULT_GROQ_BASE_URL,
      apiKey: groqKey,
      model: customModel || DEFAULT_GROQ_MODEL,
    };
  }

  const openRouterKey = env.OPENROUTER_API_KEY?.trim();
  if (openRouterKey) {
    return {
      kind: "openai",
      baseUrl: DEFAULT_OPENROUTER_BASE_URL,
      apiKey: openRouterKey,
      model: customModel || DEFAULT_OPENROUTER_MODEL,
    };
  }

  const geminiKey = env.GEMINI_API_KEY?.trim();
  if (geminiKey) {
    return {
      kind: "gemini",
      apiKey: geminiKey,
      model: customModel || DEFAULT_GEMINI_MODEL,
    };
  }

  return null;
}

export function formatRefinedPromptResponse(
  raw: string,
  format: "markdown" | "plain" = "markdown",
): string {
  const trimmed = raw.trim();
  if (!trimmed) {
    throw new Error("Unable to refine prompt: the refinement model returned an empty response.");
  }
  if (format === "plain") {
    const fenced = trimmed.match(/^```[^\n]*\n([\s\S]*?)\n```(?:\s*\n([\s\S]*))?$/);
    if (fenced) {
      const promptBody = (fenced[1] ?? "").trim();
      const trailing = (fenced[2] ?? "").trim();
      return trailing ? `${promptBody}\n\n${trailing}` : promptBody;
    }
    return trimmed;
  }
  if (/```[\s\S]*```/.test(trimmed)) {
    return trimmed;
  }
  return `\`\`\`markdown\n${trimmed}\n\`\`\``;
}

function buildRefinementUserPayload(
  recentMessages: readonly ConversationMessage[],
  extraInput?: string,
): string {
  const sections: string[] = [];
  if (recentMessages.length > 0) {
    const formatted = recentMessages
      .map((m, idx) => `[${idx + 1}] ${m.role.toUpperCase()}:\n${m.text}`)
      .join("\n\n");
    sections.push(`Last ${recentMessages.length} conversation message(s):\n${formatted}`);
  }
  if (extraInput?.trim()) {
    sections.push(`Additional user draft or focus:\n${extraInput.trim()}`);
  }
  return sections.join("\n\n---\n\n");
}

async function callOpenAiCompatible(
  config: Extract<RefineProviderConfig, { kind: "openai" }>,
  userContent: string,
  fetchFn: typeof fetch,
): Promise<string> {
  const response = await fetchFn(`${config.baseUrl}/chat/completions`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${config.apiKey}`,
      "User-Agent": "paseo-prompt-refiner/1.0",
    },
    body: JSON.stringify({
      model: config.model,
      temperature: 0.2,
      messages: [
        { role: "system", content: REFINE_SYSTEM_PROMPT },
        { role: "user", content: userContent },
      ],
    }),
    signal: AbortSignal.timeout(REFINE_TIMEOUT_MS),
  });
  if (!response.ok) {
    throw new Error(`Prompt refinement request failed (${response.status} ${response.statusText})`);
  }
  const data = (await response.json()) as {
    choices?: Array<{ message?: { content?: string | null } }>;
  };
  return data.choices?.[0]?.message?.content ?? "";
}

async function callGemini(
  config: Extract<RefineProviderConfig, { kind: "gemini" }>,
  userContent: string,
  fetchFn: typeof fetch,
): Promise<string> {
  const url = `https://generativelanguage.googleapis.com/v1beta/models/${encodeURIComponent(config.model)}:generateContent?key=${encodeURIComponent(config.apiKey)}`;
  const response = await fetchFn(url, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "User-Agent": "paseo-prompt-refiner/1.0",
    },
    body: JSON.stringify({
      systemInstruction: { parts: [{ text: REFINE_SYSTEM_PROMPT }] },
      contents: [{ role: "user", parts: [{ text: userContent }] }],
      generationConfig: { temperature: 0.2 },
    }),
    signal: AbortSignal.timeout(REFINE_TIMEOUT_MS),
  });
  if (!response.ok) {
    throw new Error(`Prompt refinement request failed (${response.status} ${response.statusText})`);
  }
  const data = (await response.json()) as {
    candidates?: Array<{ content?: { parts?: Array<{ text?: string }> } }>;
  };
  return data.candidates?.[0]?.content?.parts?.[0]?.text ?? "";
}

export async function refinePrompt(input: {
  timeline: readonly AgentTimelineItem[];
  extraInput?: string;
  format?: "markdown" | "plain";
  env?: NodeJS.ProcessEnv;
  fetchFn?: typeof fetch;
}): Promise<string> {
  const recentMessages = extractRecentConversationMessages(input.timeline, 4);
  if (recentMessages.length === 0 && !input.extraInput?.trim()) {
    throw new Error(
      "No prior conversation messages or draft text were found to refine. Provide a draft after `/refine` or send a message first.",
    );
  }

  const config = resolveRefineProviderConfig(input.env);
  if (!config) {
    throw new Error(
      "Prompt refinement requires an API key. Set GROQ_API_KEY, OPENROUTER_API_KEY, GEMINI_API_KEY, or PASEO_REFINE_API_KEY.",
    );
  }

  const userContent = buildRefinementUserPayload(recentMessages, input.extraInput);
  const fetchFn = input.fetchFn ?? fetch;
  const raw =
    config.kind === "openai"
      ? await callOpenAiCompatible(config, userContent, fetchFn)
      : await callGemini(config, userContent, fetchFn);

  return formatRefinedPromptResponse(raw, input.format ?? "markdown");
}
