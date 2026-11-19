import { describe, expect, it } from "vitest";
import { convertMessages as convertGoogleMessages } from "../src/api/google-shared.ts";
import { convertResponsesMessages } from "../src/api/openai-responses-shared.ts";
import { transformMessages } from "../src/api/transform-messages.ts";
import type { Api, AssistantMessage, Message, Model } from "../src/types.ts";
import { normalizeContext } from "../src/utils/transcript.ts";

const googleModel: Model<"google-vertex"> = {
	id: "gemini-4-neon",
	name: "gemini-4-neon",
	api: "google-vertex",
	provider: "google-vertex",
	baseUrl: "https://example.com",
	reasoning: true,
	input: ["text"],
	cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
	contextWindow: 1_000_000,
	maxTokens: 65536,
};

const responsesModel: Model<"openai-responses"> = {
	id: "gpt-6.2-sol",
	name: "GPT-6.2 Sol",
	api: "openai-responses",
	provider: "openai",
	baseUrl: "https://api.openai.com/v1",
	reasoning: true,
	input: ["text"],
	cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0 },
	contextWindow: 272000,
	maxTokens: 128000,
};

function makeAssistant<TApi extends Api>(
	model: Model<TApi>,
	content: AssistantMessage["content"],
	stopReason: AssistantMessage["stopReason"],
	timestamp = 2,
): AssistantMessage {
	return {
		role: "assistant",
		content,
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
		stopReason,
		timestamp,
	};
}

describe("transformMessages — aborted and errored assistant turns", () => {
	it.each(["aborted", "error"] as const)(
		"keeps visible text from %s turns while stripping thinking, toolCalls, and signatures",
		(stopReason) => {
			const messages: Message[] = [
				{ role: "user", content: "Question 1", timestamp: 1 },
				makeAssistant(
					googleModel,
					[
						{
							type: "thinking",
							thinking: "Private partial thought",
							thinkingSignature: "AAAAAAAAAAAAAAAAAAAAAA==",
						},
						{ type: "text", text: "   ", textSignature: "AAAAAAAAAAAAAAAAAAAAAA==" },
						{
							type: "text",
							text: "\u001b[1mAnswer 1\u001b[0m",
							textSignature: "AAAAAAAAAAAAAAAAAAAAAA==",
						},
						{
							type: "toolCall",
							id: "call_unexecuted",
							name: "bash",
							arguments: { command: "echo hi" },
							thoughtSignature: "AAAAAAAAAAAAAAAAAAAAAA==",
						},
					],
					stopReason,
				),
				{ role: "user", content: "Question 2", timestamp: 3 },
			];

			const result = transformMessages(messages, googleModel);
			expect(result).toHaveLength(3);
			expect(result.map((m) => m.role)).toEqual(["user", "assistant", "user"]);
			const assistant = result[1] as AssistantMessage;
			expect(assistant.content).toEqual([{ type: "text", text: "\\e[1mAnswer 1\\e[0m" }]);
		},
	);

	it.each(["aborted", "error"] as const)(
		"still skips %s turns that have no visible text (empty, thinking-only, whitespace-only, or toolCall-only)",
		(stopReason) => {
			const emptyCases: AssistantMessage["content"][] = [
				[],
				[
					{
						type: "thinking",
						thinking: "Aborted mid-thought",
						thinkingSignature: JSON.stringify({ type: "reasoning", id: "rs_123", summary: [] }),
					},
				],
				[{ type: "text", text: " \n\t ", textSignature: "msg_123" }],
				[{ type: "toolCall", id: "call_1|fc_1", name: "bash", arguments: { command: "ls" } }],
			];

			for (const content of emptyCases) {
				const messages: Message[] = [
					{ role: "user", content: "Question 1", timestamp: 1 },
					makeAssistant(responsesModel, content, stopReason),
					{ role: "user", content: "Question 2", timestamp: 3 },
				];

				const result = transformMessages(messages, responsesModel);
				expect(result.map((m) => m.role)).toEqual(["user", "user"]);
			}
		},
	);

	it("still closes pending orphaned tool calls from an earlier assistant before a skipped interrupted turn", () => {
		const messages: Message[] = [
			{ role: "user", content: "Run tool", timestamp: 1 },
			makeAssistant(
				googleModel,
				[{ type: "toolCall", id: "call_prev", name: "bash", arguments: { command: "pwd" } }],
				"toolUse",
				2,
			),
			makeAssistant(googleModel, [], "error", 3),
			{ role: "user", content: "Next", timestamp: 4 },
		];

		const result = transformMessages(messages, googleModel);
		expect(result.map((m) => m.role)).toEqual(["user", "assistant", "toolResult", "user"]);
		expect(result[2]).toMatchObject({
			role: "toolResult",
			toolCallId: "call_prev",
			toolName: "bash",
			isError: true,
		});
	});

	it("replays interrupted OpenAI Responses text without orphaned reasoning items or stale server message IDs", () => {
		const messages: Message[] = [
			{ role: "user", content: "Explain this", timestamp: 1 },
			makeAssistant(
				responsesModel,
				[
					{
						type: "thinking",
						thinking: "Reasoning before abort",
						thinkingSignature: JSON.stringify({ type: "reasoning", id: "rs_orphaned", summary: [] }),
					},
					{
						type: "text",
						text: "Partial streamed explanation",
						textSignature: JSON.stringify({ v: 1, id: "msg_server_partial", phase: "final_answer" }),
					},
					{
						type: "toolCall",
						id: "call_1|fc_partial",
						name: "bash",
						arguments: { command: "ls" },
					},
				],
				"aborted",
			),
			{ role: "user", content: "Keep going", timestamp: 3 },
		];

		const input = convertResponsesMessages(responsesModel, normalizeContext({ messages }), new Set(["openai"]));
		expect(input.some((item) => "type" in item && item.type === "reasoning")).toBe(false);
		expect(input.some((item) => "type" in item && item.type === "function_call")).toBe(false);
		expect(input).toContainEqual({
			type: "message",
			role: "assistant",
			content: [{ type: "output_text", text: "Partial streamed explanation", annotations: [] }],
			status: "completed",
			id: "msg_pi_1",
			phase: undefined,
		});
		expect(JSON.stringify(input)).not.toContain("rs_orphaned");
		expect(JSON.stringify(input)).not.toContain("msg_server_partial");
	});

	it("replays Google MALFORMED_FUNCTION_CALL error replies without dropping prior text or emitting broken functionCalls", () => {
		const messages: Message[] = [
			{ role: "user", content: "Deploy status?", timestamp: 1 },
			makeAssistant(
				googleModel,
				[
					{ type: "thinking", thinking: "Checking status" },
					{
						type: "text",
						text: "Release passed tests; waiting on publish.",
						textSignature: "AAAAAAAAAAAAAAAAAAAAAA==",
					},
				],
				"error",
			),
			{ role: "user", content: "Did publish finish?", timestamp: 3 },
		];

		const contents = convertGoogleMessages(googleModel, normalizeContext({ messages }));
		expect(contents).toEqual([
			{ role: "user", parts: [{ text: "Deploy status?" }] },
			{ role: "model", parts: [{ text: "Release passed tests; waiting on publish." }] },
			{ role: "user", parts: [{ text: "Did publish finish?" }] },
		]);
	});

	it("keeps user1 and user2 separate in Google convertMessages when an aborted assistant streamed visible text", () => {
		const validSig = "AAAAAAAAAAAAAAAAAAAAAA==";
		const messages: Message[] = [
			{ role: "user", content: "Can I use the Duxtop?", timestamp: 1 },
			makeAssistant(
				googleModel,
				[
					{ type: "thinking", thinking: "Internal reasoning", thinkingSignature: validSig },
					{ type: "text", text: "Yes — move it to the Duxtop.", textSignature: validSig },
					{ type: "toolCall", id: "call_stray", name: "bash", arguments: { command: "ls" } },
				],
				"aborted",
			),
			{ role: "user", content: "You failed to end your turn.", timestamp: 3 },
		];

		const contents = convertGoogleMessages(googleModel, normalizeContext({ messages }));
		expect(contents).toEqual([
			{ role: "user", parts: [{ text: "Can I use the Duxtop?" }] },
			{ role: "model", parts: [{ text: "Yes — move it to the Duxtop." }] },
			{ role: "user", parts: [{ text: "You failed to end your turn." }] },
		]);
	});
});
