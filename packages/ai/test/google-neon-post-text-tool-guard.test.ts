import { beforeEach, describe, expect, it, vi } from "vitest";

const googleGenAiMock = vi.hoisted(() => ({
	streamChunks: [] as Array<Record<string, unknown>>,
}));

vi.mock("@google/genai", () => {
	class GoogleGenAI {
		models = {
			generateContentStream: async function* () {
				yield* googleGenAiMock.streamChunks;
			},
		};
	}

	return {
		FinishReason: {
			STOP: "STOP",
			MAX_TOKENS: "MAX_TOKENS",
			BLOCKLIST: "BLOCKLIST",
			PROHIBITED_CONTENT: "PROHIBITED_CONTENT",
			SPII: "SPII",
			SAFETY: "SAFETY",
			IMAGE_SAFETY: "IMAGE_SAFETY",
			IMAGE_PROHIBITED_CONTENT: "IMAGE_PROHIBITED_CONTENT",
			IMAGE_RECITATION: "IMAGE_RECITATION",
			IMAGE_OTHER: "IMAGE_OTHER",
			RECITATION: "RECITATION",
			FINISH_REASON_UNSPECIFIED: "FINISH_REASON_UNSPECIFIED",
			OTHER: "OTHER",
			LANGUAGE: "LANGUAGE",
			MALFORMED_FUNCTION_CALL: "MALFORMED_FUNCTION_CALL",
			UNEXPECTED_TOOL_CALL: "UNEXPECTED_TOOL_CALL",
			TOO_MANY_TOOL_CALLS: "TOO_MANY_TOOL_CALLS",
			NO_IMAGE: "NO_IMAGE",
			CONTINUATION: "CONTINUATION",
		},
		FunctionCallingConfigMode: {
			AUTO: "AUTO",
			NONE: "NONE",
			ANY: "ANY",
			VALIDATED: "VALIDATED",
		},
		GoogleGenAI,
		ResourceScope: {
			COLLECTION: "COLLECTION",
		},
		ThinkingLevel: {
			THINKING_LEVEL_UNSPECIFIED: "THINKING_LEVEL_UNSPECIFIED",
			MINIMAL: "MINIMAL",
			LOW: "LOW",
			MEDIUM: "MEDIUM",
			HIGH: "HIGH",
		},
	};
});

import { stream as streamGoogleGenerativeAi } from "../src/api/google-generative-ai.ts";
import { stream as streamGoogleVertex } from "../src/api/google-vertex.ts";
import { normalizeContext } from "../src/compat.ts";
import type { AssistantMessage, AssistantMessageEvent, Model } from "../src/types.ts";
import { isRetryableAssistantError } from "../src/utils/retry.ts";

function makeVertexModel(id: string): Model<"google-vertex"> {
	return {
		id,
		name: id,
		api: "google-vertex",
		provider: "google-vertex",
		baseUrl: "",
		reasoning: true,
		input: ["text"],
		cost: { input: 3, output: 15, cacheRead: 0.15, cacheWrite: 0 },
		contextWindow: 1_048_576,
		maxTokens: 65536,
	};
}

function makeGenerativeAiModel(id: string): Model<"google-generative-ai"> {
	return {
		id,
		name: id,
		api: "google-generative-ai",
		provider: "google",
		baseUrl: "https://generativelanguage.googleapis.com/v1beta",
		reasoning: true,
		input: ["text"],
		cost: { input: 3, output: 15, cacheRead: 0.15, cacheWrite: 0 },
		contextWindow: 1_048_576,
		maxTokens: 65536,
	};
}

const context = normalizeContext({
	messages: [{ role: "user", content: "status?", timestamp: Date.now() }],
});

beforeEach(() => {
	googleGenAiMock.streamChunks = [];
});

describe("Gemini 4 Neon post-text tool-call and MALFORMED_FUNCTION_CALL guard", () => {
	it("drops trailing functionCall parts after visible text on gemini-4-neon while draining usageMetadata", async () => {
		googleGenAiMock.streamChunks = [
			{
				responseId: "resp-1",
				candidates: [
					{
						content: {
							parts: [
								{ thought: true, text: "Checking status", thoughtSignature: "AAAAAAAAAAAAAAAAAAAAAA==" },
								{ text: "All lanes healthy. Parked.", thoughtSignature: "BBBBBBBBBBBBBBBBBBBBBB==" },
							],
						},
					},
				],
			},
			{
				candidates: [
					{
						content: {
							parts: [
								{
									functionCall: {
										id: "call_bad",
										name: "bash",
										args: { command: "af session kill worker" },
									},
									thoughtSignature: "CCCCCCCCCCCCCCCCCCCCCC==",
								},
								{ text: "hallucinated post-tool text" },
							],
						},
					},
				],
			},
			{
				candidates: [{ finishReason: "STOP" }],
				usageMetadata: {
					promptTokenCount: 400_000,
					cachedContentTokenCount: 395_000,
					candidatesTokenCount: 50,
					thoughtsTokenCount: 200,
					totalTokenCount: 400_250,
				},
			},
		];

		const events: AssistantMessageEvent[] = [];
		const s = streamGoogleVertex(makeVertexModel("gemini-4-neon"), context, {
			project: "test-proj",
			location: "global",
		});
		for await (const ev of s) {
			events.push(ev);
		}
		const msg = await s.result();

		expect(msg.stopReason).toBe("stop");
		expect(msg.content.filter((b) => b.type === "toolCall")).toHaveLength(0);
		expect(events.some((e) => e.type.startsWith("toolcall_"))).toBe(false);
		const textBlocks = msg.content.filter((b) => b.type === "text");
		expect(textBlocks).toHaveLength(1);
		expect(textBlocks[0]?.text).toBe("All lanes healthy. Parked.");
		// Partial signatures are stripped when a trailing functionCall was excised
		expect(textBlocks[0]?.textSignature).toBeUndefined();
		expect(msg.content.find((b) => b.type === "thinking")?.thinkingSignature).toBeUndefined();
		// Tail usageMetadata was still drained accurately
		expect(msg.usage.cacheRead).toBe(395_000);
		expect(msg.usage.input).toBe(5_000);
		expect(msg.usage.reasoning).toBe(200);
	});

	it("keeps pure [thinking, functionCall] turns intact on gemini-4-neon", async () => {
		googleGenAiMock.streamChunks = [
			{
				candidates: [
					{
						content: {
							parts: [
								{ thought: true, text: "Need to run ls" },
								{
									functionCall: { id: "call_ok", name: "bash", args: { command: "ls" } },
									thoughtSignature: "AAAAAAAAAAAAAAAAAAAAAA==",
								},
							],
						},
						finishReason: "STOP",
					},
				],
				usageMetadata: { promptTokenCount: 100, candidatesTokenCount: 10, totalTokenCount: 110 },
			},
		];

		const msg = await streamGoogleVertex(makeVertexModel("gemini-4-neon"), context, {
			project: "test-proj",
			location: "global",
		}).result();

		expect(msg.stopReason).toBe("toolUse");
		const calls = msg.content.filter((b) => b.type === "toolCall");
		expect(calls).toHaveLength(1);
		expect(calls[0]?.name).toBe("bash");
		expect(calls[0]?.thoughtSignature).toBe("AAAAAAAAAAAAAAAAAAAAAA==");
	});

	it("leaves non-Neon models untouched when emitting [text, functionCall]", async () => {
		googleGenAiMock.streamChunks = [
			{
				candidates: [
					{
						content: {
							parts: [
								{ text: "Checking directory:" },
								{ functionCall: { id: "call_ok", name: "bash", args: { command: "ls" } } },
							],
						},
						finishReason: "STOP",
					},
				],
				usageMetadata: { promptTokenCount: 100, candidatesTokenCount: 10, totalTokenCount: 110 },
			},
		];

		const msg = await streamGoogleVertex(makeVertexModel("gemini-4-carbon"), context, {
			project: "test-proj",
			location: "global",
		}).result();

		expect(msg.stopReason).toBe("toolUse");
		expect(msg.content.filter((b) => b.type === "toolCall")).toHaveLength(1);
	});

	it("settles post-text MALFORMED_FUNCTION_CALL as stop on gemini-4-neon across both Google adapters, but still errors when empty", async () => {
		googleGenAiMock.streamChunks = [
			{
				candidates: [
					{
						content: { parts: [{ text: "Parked.\nWaiting on active lanes." }] },
						finishReason: "MALFORMED_FUNCTION_CALL",
					},
				],
				usageMetadata: { promptTokenCount: 1000, candidatesTokenCount: 12, totalTokenCount: 1012 },
			},
		];

		const vertexMsg = await streamGoogleVertex(makeVertexModel("gemini-4-neon"), context, {
			project: "test-proj",
			location: "global",
		}).result();
		expect(vertexMsg.stopReason).toBe("stop");
		expect(vertexMsg.rawStopReason).toBe("MALFORMED_FUNCTION_CALL");
		expect(vertexMsg.errorMessage).toBeUndefined();

		const ggaMsg = await streamGoogleGenerativeAi(makeGenerativeAiModel("gemini-4-neon"), context, {
			apiKey: "test-key",
		}).result();
		expect(ggaMsg.stopReason).toBe("stop");
		expect(ggaMsg.rawStopReason).toBe("MALFORMED_FUNCTION_CALL");

		// Empty response with MALFORMED_FUNCTION_CALL still surfaces as error
		googleGenAiMock.streamChunks = [
			{
				candidates: [{ content: { parts: [] }, finishReason: "MALFORMED_FUNCTION_CALL" }],
				usageMetadata: { promptTokenCount: 1000, candidatesTokenCount: 0, totalTokenCount: 1000 },
			},
		];
		const emptyErr = await streamGoogleVertex(makeVertexModel("gemini-4-neon"), context, {
			project: "test-proj",
			location: "global",
		}).result();
		expect(emptyErr.stopReason).toBe("error");
		expect(emptyErr.errorMessage).toBe("Provider stopped with: MALFORMED_FUNCTION_CALL");
	});

	it("classifies incomplete function call stream drops as retryable", () => {
		const failed: AssistantMessage = {
			role: "assistant",
			content: [],
			api: "google-vertex",
			provider: "google-vertex",
			model: "gemini-4-carbon",
			usage: {
				input: 0,
				output: 0,
				cacheRead: 0,
				cacheWrite: 0,
				totalTokens: 0,
				cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
			},
			stopReason: "error",
			errorMessage: "Google Vertex stream ended with an incomplete function call",
			timestamp: Date.now(),
		};
		expect(isRetryableAssistantError(failed)).toBe(true);
	});
});
