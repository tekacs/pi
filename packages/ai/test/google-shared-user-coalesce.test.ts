import { describe, expect, it } from "vitest";
import { convertMessages } from "../src/api/google-shared.ts";
import type { Context, Model } from "../src/types.ts";
import { normalizeContext } from "../src/utils/transcript.ts";

function makeModel(id = "gemini-4-neon"): Model<"google-vertex"> {
	return {
		id,
		name: id,
		api: "google-vertex",
		provider: "google-vertex",
		baseUrl: "https://example.com",
		reasoning: true,
		input: ["text"],
		cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
		contextWindow: 1_000_000,
		maxTokens: 65536,
	};
}

describe("google-shared convertMessages — user turn coalescing", () => {
	it("coalesces consecutive user messages into one user Content entry", () => {
		const model = makeModel();
		const now = Date.now();
		const context: Context = {
			messages: [
				{ role: "user", content: "<SYSTEM_MESSAGE>inbox 1</SYSTEM_MESSAGE>", timestamp: now },
				{ role: "user", content: "<EPHEMERAL_MESSAGE>posture update</EPHEMERAL_MESSAGE>", timestamp: now + 1 },
				{ role: "user", content: "actual user prompt", timestamp: now + 2 },
			],
		};

		const contents = convertMessages(model, normalizeContext(context));
		expect(contents).toHaveLength(1);
		expect(contents[0]?.role).toBe("user");
		expect(contents[0]?.parts).toEqual([
			{ text: "<SYSTEM_MESSAGE>inbox 1</SYSTEM_MESSAGE>" },
			{ text: "<EPHEMERAL_MESSAGE>posture update</EPHEMERAL_MESSAGE>" },
			{ text: "actual user prompt" },
		]);
	});

	it("keeps a trailing user message separate from a preceding toolResult functionResponse turn", () => {
		const model = makeModel();
		const now = Date.now();
		const context: Context = {
			messages: [
				{ role: "user", content: "run ls", timestamp: now },
				{
					role: "assistant",
					content: [{ type: "toolCall", id: "call_1", name: "bash", arguments: { command: "ls" } }],
					api: model.api,
					provider: model.provider,
					model: model.id,
					usage: {
						input: 0,
						output: 0,
						cacheRead: 0,
						cacheWrite: 0,
						totalTokens: 0,
						cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
					},
					stopReason: "toolUse",
					timestamp: now + 1,
				},
				{
					role: "toolResult",
					toolCallId: "call_1",
					toolName: "bash",
					content: [{ type: "text", text: "ok" }],
					isError: false,
					timestamp: now + 2,
				},
				{ role: "user", content: "<EPHEMERAL_MESSAGE>file changed</EPHEMERAL_MESSAGE>", timestamp: now + 3 },
				{ role: "user", content: "next prompt", timestamp: now + 4 },
			],
		};

		const contents = convertMessages(model, normalizeContext(context));
		expect(contents).toHaveLength(4);
		expect(contents.map((c) => c.role)).toEqual(["user", "model", "user", "user"]);
		expect(contents[2]?.parts).toHaveLength(1);
		expect(contents[2]?.parts?.[0]?.functionResponse?.name).toBe("bash");
		expect(contents[3]?.parts).toEqual([
			{ text: "<EPHEMERAL_MESSAGE>file changed</EPHEMERAL_MESSAGE>" },
			{ text: "next prompt" },
		]);
	});
});
