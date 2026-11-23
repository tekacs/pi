/**
 * Shared utilities for Google Generative AI and Google Vertex providers.
 */

import {
	type Content,
	FinishReason,
	FunctionCallingConfigMode,
	type GenerateContentResponsePromptFeedback,
	GoogleGenAI,
	type GoogleGenAIOptions,
	ThinkingLevel as GoogleSdkThinkingLevel,
	type Part,
	type PartialArg,
	type ThinkingConfig,
} from "@google/genai";
import { clampThinkingLevel } from "../models.ts";
import type {
	Api,
	AssistantMessage,
	ImageContent,
	Model,
	StopReason,
	StreamOptions,
	TextContent,
	ThinkingBudgets,
	ThinkingLevel,
	Tool,
	TranscriptContext,
	Usage,
} from "../types.ts";
import { normalizeOutputAnsi, OutputAnsiNormalizer } from "../utils/ansi-sgr.ts";
import { retryProviderRequest } from "../utils/provider-retry.ts";
import { sanitizeSurrogates } from "../utils/sanitize-unicode.ts";
import { collapseSystemMessages, withoutInitialSystemMessage } from "../utils/transcript.ts";
import { getJsonSchemaToolParameters, resolveJsonSchemaStrictSampling } from "./constrained-sampling.ts";
import { transformMessages } from "./transform-messages.ts";

type GoogleApiType = "google-generative-ai" | "google-vertex";

/**
 * Thinking level for Gemini models that use `thinkingLevel` instead of `thinkingBudget`.
 * Mirrors Google's ThinkingLevel enum values.
 */
export type GoogleApiThinkingLevel = "THINKING_LEVEL_UNSPECIFIED" | "MINIMAL" | "LOW" | "MEDIUM" | "HIGH" | "XHIGH";
export type ResolvedGoogleThinkingLevel = Exclude<ThinkingLevel, "max">;

const GOOGLE_SDK_THINKING_LEVEL_MAP: Record<GoogleApiThinkingLevel, GoogleSdkThinkingLevel> = {
	THINKING_LEVEL_UNSPECIFIED: GoogleSdkThinkingLevel.THINKING_LEVEL_UNSPECIFIED,
	MINIMAL: GoogleSdkThinkingLevel.MINIMAL,
	LOW: GoogleSdkThinkingLevel.LOW,
	MEDIUM: GoogleSdkThinkingLevel.MEDIUM,
	HIGH: GoogleSdkThinkingLevel.HIGH,
	XHIGH: GoogleSdkThinkingLevel.XHIGH,
};

const noop = () => {};

/**
 * Construct `GoogleGenAI` without letting its synchronous constructor write
 * env-precedence diagnostics to stdout/stderr (`console.debug` / `console.warn`)
 * when ambient `GOOGLE_API_KEY` or `GEMINI_API_KEY` variables are present.
 */
export function createGoogleGenAI(options: GoogleGenAIOptions): GoogleGenAI {
	const originalDebug = console.debug;
	const originalWarn = console.warn;
	console.debug = noop;
	console.warn = noop;
	try {
		return new GoogleGenAI(options);
	} finally {
		console.debug = originalDebug;
		console.warn = originalWarn;
	}
}

/** Resolve a supported pi level or model-specific Google mapping to a standard Google level. */
export function resolveGoogleThinkingLevel<T extends GoogleApiType>(
	model: Model<T>,
	level: ThinkingLevel,
): ResolvedGoogleThinkingLevel {
	const mapped = model.thinkingLevelMap?.[level];
	const resolvedLevel = typeof mapped === "string" ? mapped.toLowerCase() : level;
	switch (resolvedLevel) {
		case "minimal":
		case "low":
		case "medium":
		case "high":
		case "xhigh":
			return resolvedLevel;
		default:
			throw new Error(
				`Unsupported Google thinking level mapping for ${model.provider}/${model.id}: ${level} -> ${String(mapped)}`,
			);
	}
}

/**
 * Whether this model uses Gemini's discrete `thinkingLevel` control instead of
 * the token-based `thinkingBudget` control. Supported levels come from the
 * model's `thinkingLevelMap`; this only selects the Google wire format.
 */
export function usesGoogleThinkingLevel<T extends GoogleApiType>(model: Model<T>): boolean {
	const id = model.id.toLowerCase();
	const geminiMajorVersion = getGeminiMajorVersion(id);
	return (
		// Match Gemini 3 Pro/Flash IDs with or without a minor version, such as
		// gemini-3-flash-preview, gemini-3.1-pro-preview, and gemini-3.8-flash.
		/gemini-3(?:\.\d+)?-(?:pro|flash)/.test(id) ||
		// Match Gemini 4 and later, such as gemini-4-argon (#10890).
		(geminiMajorVersion !== undefined && geminiMajorVersion >= 3) ||
		id === "gemini-flash-latest" ||
		id === "gemini-flash-lite-latest" ||
		// Match both hosted Gemma 4 naming forms: gemma-4-* and gemma4-*.
		/gemma-?4/.test(id)
	);
}

export function toGoogleThinkingLevel(level: ResolvedGoogleThinkingLevel): GoogleApiThinkingLevel {
	switch (level) {
		case "minimal":
			return "MINIMAL";
		case "low":
			return "LOW";
		case "medium":
			return "MEDIUM";
		case "high":
			return "HIGH";
		case "xhigh":
			return "XHIGH";
	}
}

/** Token budget for Gemini models that use `thinkingBudget`: custom budgets first, then per-model defaults, else -1 (dynamic). */
export function getGoogleBudget<T extends GoogleApiType>(
	model: Model<T>,
	resolvedLevel: ResolvedGoogleThinkingLevel,
	customBudgets?: ThinkingBudgets,
): number {
	// Budgets stop at high, so xhigh uses the high budget.
	const level = resolvedLevel === "xhigh" ? "high" : resolvedLevel;
	const customBudget = customBudgets?.[level];
	if (customBudget !== undefined) return customBudget;

	if (model.id.includes("2.5-pro")) {
		const budgets: Record<keyof ThinkingBudgets, number> = {
			minimal: 128,
			low: 2048,
			medium: 8192,
			high: 32768,
		};
		return budgets[level];
	}

	if (model.id.includes("2.5-flash-lite")) {
		const budgets: Record<keyof ThinkingBudgets, number> = {
			minimal: 512,
			low: 2048,
			medium: 8192,
			high: 24576,
		};
		return budgets[level];
	}

	if (model.id.includes("2.5-flash")) {
		const budgets: Record<keyof ThinkingBudgets, number> = {
			minimal: 128,
			low: 2048,
			medium: 8192,
			high: 24576,
		};
		return budgets[level];
	}

	return -1;
}

export function toGoogleSdkThinkingLevel(level: GoogleApiThinkingLevel): GoogleSdkThinkingLevel {
	return GOOGLE_SDK_THINKING_LEVEL_MAP[level];
}

export function getDisabledGoogleThinkingConfig<T extends GoogleApiType>(model: Model<T>): ThinkingConfig {
	if (!usesGoogleThinkingLevel(model)) return { thinkingBudget: 0 };

	const fallback = clampThinkingLevel(model, "off");
	if (fallback === "off") return { thinkingBudget: 0 };

	const resolvedLevel = resolveGoogleThinkingLevel(model, fallback);
	const apiLevel = toGoogleThinkingLevel(resolvedLevel);
	return { thinkingLevel: toGoogleSdkThinkingLevel(apiLevel) };
}

/**
 * Determines whether a streamed Gemini `Part` should be treated as "thinking".
 *
 * Protocol note (Gemini / Vertex AI thought signatures):
 * - `thought: true` is the definitive marker for thinking content (thought summaries).
 * - `thoughtSignature` is an encrypted representation of the model's internal thought process
 *   used to preserve reasoning context across multi-turn interactions.
 * - `thoughtSignature` can appear on ANY part type (text, functionCall, etc.) - it does NOT
 *   indicate the part itself is thinking content.
 * - For non-functionCall responses, the signature appears on the last part for context replay.
 * - When persisting/replaying model outputs, signature-bearing parts must be preserved as-is;
 *   do not merge/move signatures across parts.
 *
 * See: https://ai.google.dev/gemini-api/docs/thought-signatures
 */
export function isThinkingPart(part: Pick<Part, "thought" | "thoughtSignature">): boolean {
	return part.thought === true;
}

/**
 * Retain thought signatures during streaming.
 *
 * Some backends only send `thoughtSignature` on the first delta for a given part/block; later deltas may omit it.
 * This helper preserves the last non-empty signature for the current block.
 *
 * Note: this does NOT merge or move signatures across distinct response parts. It only prevents
 * a signature from being overwritten with `undefined` within the same streamed block.
 */
export function retainThoughtSignature(existing: string | undefined, incoming: string | undefined): string | undefined {
	if (typeof incoming === "string" && incoming.length > 0) return incoming;
	return existing;
}

// Thought signatures must be base64 for Google APIs (TYPE_BYTES).
const base64SignaturePattern = /^[A-Za-z0-9+/]+={0,2}$/;

// Google's Gemini API input preprocessor replaces raw ESC (0x1B) bytes in replayed
// conversation history and tool outputs with ASCII spaces (0x20), leaving broken
// "[1;38;2;...m" skeletons in context that the model then imitates on later turns.
// Assistant SGR sequences are already normalized to printable `\e[...m` in transformMessages,
// so this strips only raw ESC/CSI control bytes, `<0x1B>` remnants, and bare broken SGR
// skeletons while preserving printable `\e[...m` and literal `\x1b[...]` in code/tool output.
const googleHistoryAnsiPattern =
	/(?:\u001b+(?:<0x1[bB]>| )*|\u009b|<0x1[bB]>)\[[0-9;:]*[A-Za-z]|(?<=^|[\s(])\[(?:0|[12](?:;[0-9;:]+)?|[34]8;2;[0-9;]+)m/gm;

function sanitizeGoogleHistoryText(text: string): string {
	return sanitizeSurrogates(text).replace(googleHistoryAnsiPattern, "");
}

export { OutputAnsiNormalizer };

/**
 * Normalize Google/Gemini text output: translates printable `\e[...m` outside code
 * fences and inline backticks to `\x1b[...m` and heals malformed raw-ESC / SentencePiece
 * SGR glitches without doubling `<ESC><ESC>[`.
 *
 * Streaming callers should prefer a per-block {@link OutputAnsiNormalizer} so sequences
 * and code fences split across chunks are buffered cleanly.
 */
export function normalizeGoogleOutputAnsi(delta: string, previousText = ""): string {
	if (previousText.endsWith("\u001b")) {
		const normalized = normalizeOutputAnsi(`\u001b${delta}`, { healBareSgr: true });
		return normalized.startsWith("\u001b") ? normalized.slice(1) : normalized;
	}
	return normalizeOutputAnsi(delta, { healBareSgr: true });
}

function isValidThoughtSignature(signature: string | undefined): boolean {
	if (!signature) return false;
	if (signature.length % 4 !== 0) return false;
	return base64SignaturePattern.test(signature);
}

/**
 * Only keep signatures from the same provider/model and with valid base64.
 */
function resolveThoughtSignature(isSameProviderAndModel: boolean, signature: string | undefined): string | undefined {
	return isSameProviderAndModel && isValidThoughtSignature(signature) ? signature : undefined;
}

/**
 * Models via Google APIs that require explicit tool call IDs in function calls/responses.
 */
export function requiresToolCallId(modelId: string): boolean {
	const geminiMajorVersion = getGeminiMajorVersion(modelId);
	return (
		modelId.startsWith("claude-") ||
		modelId.startsWith("gpt-oss-") ||
		(geminiMajorVersion !== undefined && geminiMajorVersion >= 3)
	);
}

function getGeminiMajorVersion(modelId: string): number | undefined {
	// Unanchored like usesGoogleThinkingLevel: some hosts prefix the ID, e.g. randomprefix-gemini-4-argon (#12321).
	const match = modelId.toLowerCase().match(/gemini(?:-live)?-(\d+)/);
	if (!match) return undefined;
	return Number.parseInt(match[1], 10);
}

function supportsMultimodalFunctionResponse(modelId: string): boolean {
	const lower = modelId.toLowerCase();
	if (lower.includes("gemini-3") || lower.includes("gemini-4")) {
		return true;
	}
	const geminiMajorVersion = getGeminiMajorVersion(modelId);
	if (geminiMajorVersion !== undefined) {
		return geminiMajorVersion >= 3;
	}
	return true;
}

/**
 * Convert internal messages to Gemini Content[] format.
 */
export function convertMessages<T extends GoogleApiType>(model: Model<T>, context: TranscriptContext): Content[] {
	// Gemini has no mid-conversation system messages; the leading prompt is sent as systemInstruction.
	const conversation = withoutInitialSystemMessage(collapseSystemMessages(context).messages);
	const contents: Content[] = [];
	const normalizeToolCallId = (id: string): string => {
		if (!requiresToolCallId(model.id)) return id;
		return id.replace(/[^a-zA-Z0-9_-]/g, "_").slice(0, 64);
	};

	const transformedMessages = transformMessages(conversation, model, normalizeToolCallId);

	for (const msg of transformedMessages) {
		if (msg.role === "user") {
			const parts: Part[] =
				typeof msg.content === "string"
					? [{ text: sanitizeGoogleHistoryText(msg.content) }]
					: msg.content.map((item) => {
							if (item.type === "text") {
								return { text: sanitizeGoogleHistoryText(item.text) };
							}
							return {
								inlineData: {
									mimeType: item.mimeType,
									data: item.data,
								},
							};
						});
			if (parts.length === 0) continue;
			// Coalesce consecutive non-toolResult user turns (e.g. grounding + system/ephemeral notices + user chat)
			// into one role:"user" Content entry. Never merge text into a functionResponse turn: Vertex rejects
			// mixed [functionResponse, text] user turns with 400 "Requests ending with a model turn are not supported."
			const lastContent = contents[contents.length - 1];
			if (lastContent?.role === "user" && lastContent.parts && !lastContent.parts.some((p) => p.functionResponse)) {
				lastContent.parts.push(...parts);
			} else {
				contents.push({
					role: "user",
					parts,
				});
			}
		} else if (msg.role === "assistant") {
			const parts: Part[] = [];
			// Check if message is from same provider and model - only then keep thinking blocks
			const isSameProviderAndModel = msg.provider === model.provider && msg.model === model.id;

			for (const block of msg.content) {
				if (block.type === "text") {
					const thoughtSignature = resolveThoughtSignature(isSameProviderAndModel, block.textSignature);
					// Skip empty text blocks — unless they carry a thought signature. Gemini can attach
					// the signature to a part whose visible text is empty and requires it echoed back;
					// dropping it breaks the reasoning chain and the model intermittently ends mid-task
					// turns with a thought-only STOP (empty completion, no tool call).
					if ((!block.text || block.text.trim() === "") && !thoughtSignature) continue;
					parts.push({
						text: sanitizeGoogleHistoryText(block.text),
						...(thoughtSignature && { thoughtSignature }),
					});
				} else if (block.type === "thinking") {
					// Strip historical thought-summary text on same-provider/same-model turns (matching
					// gemini-cli's stripThoughts) so prior turns do not replay stale reasoning prose.
					// Keep an empty thought part only when the thinking block itself carries a valid
					// thoughtSignature that Gemini requires echoed back.
					if (isSameProviderAndModel) {
						const thoughtSignature = resolveThoughtSignature(isSameProviderAndModel, block.thinkingSignature);
						if (!thoughtSignature) continue;
						parts.push({
							thought: true,
							text: "",
							thoughtSignature,
						});
					} else {
						// Cross-provider/model: the signature is unusable, empty blocks stay dropped.
						if (!block.thinking || block.thinking.trim() === "") continue;
						parts.push({
							text: sanitizeGoogleHistoryText(block.thinking),
						});
					}
				} else if (block.type === "toolCall") {
					const thoughtSignature = resolveThoughtSignature(isSameProviderAndModel, block.thoughtSignature);
					const part: Part = {
						functionCall: {
							name: block.name,
							args: block.arguments ?? {},
							...(requiresToolCallId(model.id) ? { id: block.id } : {}),
						},
						...(thoughtSignature && { thoughtSignature }),
					};
					parts.push(part);
				}
			}

			if (parts.length === 0) continue;
			contents.push({
				role: "model",
				parts,
			});
		} else if (msg.role === "toolResult") {
			// Extract text and image content
			const textContent = msg.content.filter((c): c is TextContent => c.type === "text");
			const textResult = textContent.map((c) => c.text).join("\n");
			const imageContent = model.input.includes("image")
				? msg.content.filter((c): c is ImageContent => c.type === "image")
				: [];

			const hasText = textResult.trim().length > 0;
			const hasImages = imageContent.length > 0;

			// Gemini 3+ models support multimodal function responses with images nested inside
			// functionResponse.parts. Claude and other non-Gemini models behind Cloud Code Assist /
			// Gemini < 3 still needs a separate user image turn.
			const modelSupportsMultimodalFunctionResponse = supportsMultimodalFunctionResponse(model.id);

			// Use "output" key for success, "error" key for errors as per SDK documentation
			const responseValue = hasText
				? sanitizeGoogleHistoryText(textResult)
				: hasImages
					? "(see attached image)"
					: "";

			const imageParts: Part[] = imageContent.map((imageBlock) => ({
				inlineData: {
					mimeType: imageBlock.mimeType,
					data: imageBlock.data,
				},
			}));

			const includeId = requiresToolCallId(model.id);
			const functionResponsePart: Part = {
				functionResponse: {
					name: msg.toolName,
					response: msg.isError ? { error: responseValue } : { output: responseValue },
					...(hasImages && modelSupportsMultimodalFunctionResponse && { parts: imageParts }),
					...(includeId ? { id: msg.toolCallId } : {}),
				},
			};

			// Cloud Code Assist API requires all function responses to be in a single user turn.
			// Check if the last content is already a user turn with function responses and merge.
			const lastContent = contents[contents.length - 1];
			if (lastContent?.role === "user" && lastContent.parts?.some((p) => p.functionResponse)) {
				lastContent.parts.push(functionResponsePart);
			} else {
				contents.push({
					role: "user",
					parts: [functionResponsePart],
				});
			}

			// For Gemini < 3, add images in a separate user message
			if (hasImages && !modelSupportsMultimodalFunctionResponse) {
				contents.push({
					role: "user",
					parts: [{ text: "Tool result image:" }, ...imageParts],
				});
			}
		}
	}

	return contents;
}

const JSON_SCHEMA_META_DECLARATIONS = new Set([
	"$schema",
	"$id",
	"$anchor",
	"$dynamicAnchor",
	"$vocabulary",
	"$comment",
	"$defs",
	"definitions", // pre-draft-2019-09 equivalent of $defs
]);

/**
 * Strip meta-declarations from a schema obj
 */
function sanitizeForOpenApi(schema: unknown): unknown {
	if (typeof schema !== "object" || schema === null || Array.isArray(schema)) {
		return schema;
	}

	const result: Record<string, unknown> = {};
	for (const [key, value] of Object.entries(schema)) {
		if (JSON_SCHEMA_META_DECLARATIONS.has(key)) continue;
		result[key] = sanitizeForOpenApi(value);
	}
	return result;
}

/** Schema keywords whose values map names to subschemas, so their keys are not schema keywords. */
const JSON_SCHEMA_NAME_MAPS = new Set([
	"properties",
	"patternProperties",
	"$defs",
	"definitions",
	"dependentSchemas",
	"dependencies",
]);

/** Keywords containing a subschema or an array of subschemas, not literal data. */
const JSON_SCHEMA_SUBSCHEMAS = new Set([
	"additionalProperties",
	"unevaluatedProperties",
	"propertyNames",
	"items",
	"prefixItems",
	"additionalItems",
	"unevaluatedItems",
	"contains",
	"allOf",
	"anyOf",
	"oneOf",
	"not",
	"if",
	"then",
	"else",
	"contentSchema",
]);

/**
 * Rewrite string and number `const` values to single-value `enum`s.
 * Gemini ignores `const` in `parametersJsonSchema` but honors `enum`.
 */
function rewriteConstAsEnum(schema: unknown, isNameMap = false): unknown {
	if (Array.isArray(schema)) return schema.map((item) => rewriteConstAsEnum(item));
	if (typeof schema !== "object" || schema === null) return schema;

	// fromEntries preserves names such as __proto__ as own properties.
	const result: Record<string, unknown> = Object.fromEntries(
		Object.entries(schema).map(([key, value]) => {
			if (isNameMap || JSON_SCHEMA_SUBSCHEMAS.has(key)) return [key, rewriteConstAsEnum(value)];
			if (JSON_SCHEMA_NAME_MAPS.has(key)) return [key, rewriteConstAsEnum(value, true)];
			return [key, value];
		}),
	);
	if (!isNameMap && "const" in result && result.enum === undefined) {
		const value = result.const;
		if (typeof value === "string" || typeof value === "number") {
			delete result.const;
			result.enum = [value];
		}
	}
	return result;
}

/**
 * Convert tools to Gemini function declarations format.
 *
 * By default uses `parametersJsonSchema` which supports full JSON Schema (including
 * anyOf, oneOf, etc.). Gemini ignores `const` there, so string and number `const`
 * values are sent as single-value `enum`s. Set `useParameters` to true to use the legacy `parameters`
 * field instead (OpenAPI 3.03 Schema). This is needed for Cloud Code Assist with Claude
 * models, where the API translates `parameters` into Anthropic's `input_schema`.
 */
export function convertTools(
	tools: Tool[],
	useParameters = false,
	supportsStrictMode = true,
): { functionDeclarations: Record<string, unknown>[] }[] | undefined {
	if (tools.length === 0) return undefined;
	return [
		{
			functionDeclarations: tools.map((tool) => {
				const strict = resolveJsonSchemaStrictSampling(tool, supportsStrictMode);
				const parameters = getJsonSchemaToolParameters(tool, strict);
				return {
					name: tool.name,
					description: tool.description,
					...(useParameters
						? { parameters: sanitizeForOpenApi(parameters as unknown) }
						: { parametersJsonSchema: rewriteConstAsEnum(parameters) }),
				};
			}),
		},
	];
}

/**
 * Gemini 3+ enforces required function parameters in validated tool-calling modes.
 * `compat.supportsStrictMode` overrides the model ID detection, e.g. for Gemini models served under IDs without the version.
 */
export function supportsGoogleStrictToolSampling<T extends GoogleApiType>(model: Model<T>): boolean {
	const majorVersion = getGeminiMajorVersion(model.id);
	return model.compat?.supportsStrictMode ?? (majorVersion !== undefined && majorVersion >= 3);
}

/**
 * Gemini 4 Neon puts legitimate pre-tool reasoning inside `thought: true` blocks
 * (`[thinking, toolCall, ...]`), and only emits `functionCall` (or `MALFORMED_FUNCTION_CALL`)
 * after non-empty visible `text` when it misses `<end_of_turn>` at the end of a reply.
 */
export function suppressesPostTextToolCalls(modelId: string): boolean {
	return modelId.toLowerCase().includes("gemini-4-neon");
}

export function hasVisibleAssistantText(content: AssistantMessage["content"]): boolean {
	return content.some((block) => block.type === "text" && block.text.trim().length > 0);
}

export function stripAssistantTurnSignatures(content: AssistantMessage["content"]): void {
	for (const block of content) {
		if (block.type === "text") {
			delete block.textSignature;
		} else if (block.type === "thinking") {
			delete block.thinkingSignature;
		}
	}
}

export function isRecoverablePostTextToolFinishReason(reason: FinishReason): boolean {
	return reason === FinishReason.MALFORMED_FUNCTION_CALL || reason === FinishReason.UNEXPECTED_TOOL_CALL;
}

/** Map tool choice string to Gemini FunctionCallingConfigMode. */
export function mapToolChoice(choice: string): FunctionCallingConfigMode {
	switch (choice) {
		case "auto":
			return FunctionCallingConfigMode.AUTO;
		case "none":
			return FunctionCallingConfigMode.NONE;
		case "any":
			return FunctionCallingConfigMode.ANY;
		default:
			return FunctionCallingConfigMode.AUTO;
	}
}

export function resolveGoogleFunctionCallingMode(
	tools: Tool[],
	toolChoice: string | undefined,
	supportsStrictMode: boolean,
): FunctionCallingConfigMode | undefined {
	const useStrictMode = tools.some((tool) => resolveJsonSchemaStrictSampling(tool, supportsStrictMode) === true);
	if (toolChoice === "none" || toolChoice === "any") {
		return mapToolChoice(toolChoice);
	}
	if (useStrictMode) {
		return FunctionCallingConfigMode.VALIDATED;
	}
	return toolChoice ? mapToolChoice(toolChoice) : undefined;
}

/** Format prompt-block metadata returned instead of response candidates. */
export function formatGooglePromptBlockError(
	providerName: string,
	feedback: GenerateContentResponsePromptFeedback,
): string {
	const details = [`${providerName} prompt blocked: ${feedback.blockReason ?? "unknown reason"}`];
	if (feedback.blockReasonMessage) details.push(feedback.blockReasonMessage);
	if (feedback.safetyRatings?.length) {
		const ratings = feedback.safetyRatings.flatMap((rating) =>
			rating.category ? [`${rating.category}${rating.probability ? ` (${rating.probability})` : ""}`] : [],
		);
		if (ratings.length > 0) {
			details.push(`Safety rating${ratings.length === 1 ? "" : "s"}: ${ratings.join(", ")}`);
		}
	}
	return details.join(". ");
}

/**
 * Map Gemini FinishReason to our StopReason.
 */
export function mapStopReason(reason: FinishReason): StopReason {
	switch (reason) {
		case FinishReason.STOP:
			return "stop";
		case FinishReason.MAX_TOKENS:
		// Per-request token limit reached before generation completed; pi does not resume with the continuation token.
		case FinishReason.CONTINUATION:
			return "length";
		case FinishReason.BLOCKLIST:
		case FinishReason.PROHIBITED_CONTENT:
		case FinishReason.SPII:
		case FinishReason.SAFETY:
		case FinishReason.IMAGE_SAFETY:
		case FinishReason.IMAGE_PROHIBITED_CONTENT:
		case FinishReason.IMAGE_RECITATION:
		case FinishReason.IMAGE_OTHER:
		case FinishReason.RECITATION:
		case FinishReason.FINISH_REASON_UNSPECIFIED:
		case FinishReason.OTHER:
		case FinishReason.LANGUAGE:
		case FinishReason.MALFORMED_FUNCTION_CALL:
		case FinishReason.UNEXPECTED_TOOL_CALL:
		case FinishReason.TOO_MANY_TOOL_CALLS:
		case FinishReason.NO_IMAGE:
		case FinishReason.MISSING_THOUGHT_SIGNATURE:
		case FinishReason.MALFORMED_RESPONSE:
		case FinishReason.ESCALATION:
		case FinishReason.PUP_LIMITED_DISABLED:
		case FinishReason.MODEL_ARMOR:
			return "error";
		default: {
			const _exhaustive: never = reason;
			throw new Error(`Unhandled stop reason: ${_exhaustive}`);
		}
	}
}

/**
 * Run a Google GenAI SDK request with the shared provider retry policy
 * (408/409/429/5xx with backoff, honoring retry-after), mirroring how the
 * Anthropic and OpenAI adapters wrap their initial request in
 * retryProviderRequest. The SDK's ApiError has a `status` property but no
 * `headers` property, and retryProviderRequest only retries errors that carry
 * both, so normalize the error by adding the missing `headers` before
 * rethrowing. Failed attempts reach `onResponse` with their status and no
 * headers.
 */
export function retryGoogleRequest<T>(
	request: () => Promise<T>,
	model: Model<Api>,
	options?: Pick<StreamOptions, "maxRetries" | "maxRetryDelayMs" | "signal" | "onResponse">,
): Promise<T> {
	return retryProviderRequest(
		async () => {
			try {
				return await request();
			} catch (error) {
				if (error instanceof Error && "status" in error && !("headers" in error)) {
					(error as { headers?: Headers }).headers = undefined;
				}
				throw error;
			}
		},
		{
			maxRetries: options?.maxRetries,
			maxRetryDelayMs: options?.maxRetryDelayMs,
			signal: options?.signal,
			onErrorResponse: (errorResponse) => options?.onResponse?.(errorResponse, model),
		},
	);
}

export type GooglePartialArgPathSegment =
	| { readonly kind: "member"; readonly key: string }
	| { readonly kind: "element"; readonly index: number };

export interface ParsedGooglePartialArgPath {
	readonly segments: readonly GooglePartialArgPathSegment[];
	readonly containerHint?: "array" | "object";
}

function isPlainRecord(value: unknown): value is Record<string, unknown> {
	return typeof value === "object" && value !== null && !Array.isArray(value);
}

function setRecordMember(target: Record<string, unknown>, key: string, value: unknown): void {
	if (key === "__proto__") {
		Object.defineProperty(target, key, {
			value,
			writable: true,
			enumerable: true,
			configurable: true,
		});
	} else {
		target[key] = value;
	}
}

function samePathSegment(
	a: GooglePartialArgPathSegment | undefined,
	b: GooglePartialArgPathSegment | undefined,
): boolean {
	if (!a || !b || a.kind !== b.kind) return false;
	return a.kind === "member" ? a.key === (b as { key: string }).key : a.index === (b as { index: number }).index;
}

/**
 * Parse a Vertex RFC 9535 `PartialArg.jsonPath` (such as `$.edits[0].newText`,
 * `$.edits[0]{}`, or `$.tags[]`) into path segments and an optional container
 * completion marker. Consulting `rootSchema` lets dotted property names in the
 * tool's schema (such as `"a.b"`) stay a single member key instead of splitting.
 */
export function parseGooglePartialArgPath(
	rawPath: string | undefined,
	rootSchema?: unknown,
): ParsedGooglePartialArgPath | undefined {
	if (!rawPath || !rawPath.startsWith("$")) return undefined;
	let path = rawPath.slice(1);
	let containerHint: "array" | "object" | undefined;
	if (path.endsWith("[]")) {
		containerHint = "array";
		path = path.slice(0, -2);
	} else if (path.endsWith("{}")) {
		containerHint = "object";
		path = path.slice(0, -2);
	}

	const segments: GooglePartialArgPathSegment[] = [];
	let currentSchema: unknown = rootSchema;
	let i = 0;

	const advanceMemberSchema = (key: string) => {
		if (isPlainRecord(currentSchema) && isPlainRecord(currentSchema.properties)) {
			currentSchema = currentSchema.properties[key];
		} else if (isPlainRecord(currentSchema) && isPlainRecord(currentSchema.additionalProperties)) {
			currentSchema = currentSchema.additionalProperties;
		} else {
			currentSchema = undefined;
		}
	};

	const advanceElementSchema = () => {
		if (isPlainRecord(currentSchema) && isPlainRecord(currentSchema.items)) {
			currentSchema = currentSchema.items;
		} else {
			currentSchema = undefined;
		}
	};

	while (i < path.length) {
		const ch = path[i];
		if (ch === ".") {
			i++;
			let matchedSchemaKey: string | undefined;
			if (isPlainRecord(currentSchema) && isPlainRecord(currentSchema.properties)) {
				for (const candidate of Object.keys(currentSchema.properties)) {
					if (
						(candidate.includes(".") || candidate.includes("[") || candidate.includes("{")) &&
						path.startsWith(candidate, i)
					) {
						const after = i + candidate.length;
						if (after === path.length || path[after] === "." || path[after] === "[" || path[after] === "{") {
							if (!matchedSchemaKey || candidate.length > matchedSchemaKey.length) {
								matchedSchemaKey = candidate;
							}
						}
					}
				}
			}
			if (matchedSchemaKey !== undefined) {
				i += matchedSchemaKey.length;
				segments.push({ kind: "member", key: matchedSchemaKey });
				advanceMemberSchema(matchedSchemaKey);
				continue;
			}
			const start = i;
			while (i < path.length && path[i] !== "." && path[i] !== "[" && path[i] !== "{") {
				i++;
			}
			const key = path.slice(start, i);
			if (key.length > 0) {
				segments.push({ kind: "member", key });
				advanceMemberSchema(key);
			}
		} else if (ch === "[") {
			i++;
			if (path[i] === '"' || path[i] === "'") {
				const quote = path[i++];
				let key = "";
				while (i < path.length && path[i] !== quote) {
					if (path[i] === "\\" && i + 1 < path.length) {
						i++;
					}
					key += path[i++];
				}
				if (path[i] === quote) i++;
				if (path[i] === "]") i++;
				segments.push({ kind: "member", key });
				advanceMemberSchema(key);
			} else {
				const start = i;
				while (i < path.length && path[i] !== "]") i++;
				const indexStr = path.slice(start, i);
				if (path[i] === "]") i++;
				const index = Number.parseInt(indexStr, 10);
				if (Number.isInteger(index) && index >= 0) {
					segments.push({ kind: "element", index });
					advanceElementSchema();
				}
			}
		} else {
			const start = i;
			while (i < path.length && path[i] !== "." && path[i] !== "[" && path[i] !== "{") {
				i++;
			}
			const key = path.slice(start, i);
			if (key.length > 0) {
				segments.push({ kind: "member", key });
				advanceMemberSchema(key);
			}
		}
	}

	return { segments, containerHint };
}

/**
 * Incremental accumulator for Vertex `streamFunctionCallArguments` (`PartialArg[]`).
 *
 * Updates a spine-cloned `arguments` snapshot in O(depth + delta) time per chunk
 * (never re-parsing the accumulated string) while emitting compatible JSON
 * `toolcall_delta` text chunks.
 */
export class GooglePartialArgsStream {
	#schema: unknown;
	#root: Record<string, any>;
	#openStringPaths = new Set<string>();
	#stack: Array<{ kind: "object" | "array"; segment?: GooglePartialArgPathSegment; hasEntries: boolean }> = [];
	#openStringPath: string | undefined;
	#started = false;

	constructor(schema?: unknown, initialArgs?: Record<string, any>) {
		this.#schema = schema;
		this.#root = initialArgs && isPlainRecord(initialArgs) ? { ...initialArgs } : {};
	}

	setSchema(schema: unknown): void {
		this.#schema = schema;
	}

	get arguments(): Record<string, any> {
		return this.#root;
	}

	append(partialArgs: readonly PartialArg[]): { delta: string; arguments: Record<string, any> } {
		let delta = "";
		let nextRoot = this.#root;

		for (const arg of partialArgs) {
			const rawPath = typeof arg?.jsonPath === "string" ? arg.jsonPath : undefined;
			const parsed = parseGooglePartialArgPath(rawPath, this.#schema);
			if (!parsed || parsed.segments.length === 0) continue;
			const { segments, containerHint } = parsed;

			nextRoot = this.#applyToTree(nextRoot, rawPath, segments, containerHint, arg);
			delta += this.#emitDelta(rawPath, segments, containerHint, arg);
		}

		this.#root = nextRoot;
		return { delta, arguments: this.#root };
	}

	finish(): { delta: string; arguments: Record<string, any> } {
		let delta = "";
		if (this.#openStringPath !== undefined) {
			delta += '"';
			this.#openStringPath = undefined;
		}
		if (!this.#started) {
			delta = JSON.stringify(this.#root);
			this.#started = true;
		} else {
			while (this.#stack.length > 0) {
				const popped = this.#stack.pop()!;
				delta += popped.kind === "array" ? "]" : "}";
			}
		}
		this.#openStringPaths.clear();
		return { delta, arguments: this.#root };
	}

	#applyToTree(
		root: Record<string, any>,
		rawPath: string | undefined,
		segments: readonly GooglePartialArgPathSegment[],
		containerHint: "array" | "object" | undefined,
		arg: PartialArg,
	): Record<string, any> {
		const clonedRoot: Record<string, any> = { ...root };
		let curr: any = clonedRoot;

		for (let d = 0; d < segments.length - 1; d++) {
			const seg = segments[d]!;
			const nextSeg = segments[d + 1]!;
			const existing =
				seg.kind === "member" ? (Object.hasOwn(curr, seg.key) ? curr[seg.key] : undefined) : curr[seg.index];
			const child =
				nextSeg.kind === "element"
					? Array.isArray(existing)
						? existing.slice()
						: []
					: isPlainRecord(existing)
						? { ...existing }
						: {};
			if (seg.kind === "member") {
				setRecordMember(curr, seg.key, child);
			} else {
				curr[seg.index] = child;
			}
			curr = child;
		}

		const last = segments[segments.length - 1]!;
		const existing =
			last.kind === "member" ? (Object.hasOwn(curr, last.key) ? curr[last.key] : undefined) : curr[last.index];

		let nextValue: unknown;
		if (containerHint === "array") {
			nextValue = Array.isArray(existing) ? existing : [];
		} else if (containerHint === "object") {
			nextValue = isPlainRecord(existing) ? existing : {};
		} else if (typeof arg.stringValue === "string") {
			const continuing = rawPath !== undefined && this.#openStringPaths.has(rawPath) && typeof existing === "string";
			nextValue = continuing ? existing + arg.stringValue : arg.stringValue;
			if (rawPath !== undefined) {
				if (arg.willContinue === true) {
					this.#openStringPaths.add(rawPath);
				} else {
					this.#openStringPaths.delete(rawPath);
				}
			}
		} else if (typeof arg.numberValue === "number") {
			nextValue = arg.numberValue;
		} else if (typeof arg.boolValue === "boolean") {
			nextValue = arg.boolValue;
		} else if ("nullValue" in arg && arg.nullValue !== undefined) {
			nextValue = null;
		} else {
			if (rawPath !== undefined) {
				this.#openStringPaths.delete(rawPath);
			}
			nextValue = existing !== undefined ? existing : "";
		}

		if (last.kind === "member") {
			setRecordMember(curr, last.key, nextValue);
		} else {
			curr[last.index] = nextValue;
		}

		return clonedRoot;
	}

	#emitDelta(
		rawPath: string | undefined,
		segments: readonly GooglePartialArgPathSegment[],
		containerHint: "array" | "object" | undefined,
		arg: PartialArg,
	): string {
		let delta = "";
		const hasValue =
			typeof arg.stringValue === "string" ||
			typeof arg.numberValue === "number" ||
			typeof arg.boolValue === "boolean" ||
			("nullValue" in arg && arg.nullValue !== undefined);

		if (this.#openStringPath !== undefined) {
			if (this.#openStringPath === rawPath && !containerHint && (typeof arg.stringValue === "string" || !hasValue)) {
				if (typeof arg.stringValue === "string" && arg.stringValue.length > 0) {
					delta += JSON.stringify(arg.stringValue).slice(1, -1);
				}
				if (!arg.willContinue) {
					delta += '"';
					this.#openStringPath = undefined;
				}
				return delta;
			}
			delta += '"';
			this.#openStringPath = undefined;
		}

		if (!this.#started) {
			delta += "{";
			this.#stack.push({ kind: "object", hasEntries: false });
			this.#started = true;
		}

		if (containerHint) {
			let matchesOpenContainer = this.#stack.length >= segments.length + 1;
			if (matchesOpenContainer) {
				for (let d = 0; d < segments.length; d++) {
					if (!samePathSegment(this.#stack[d + 1]?.segment, segments[d])) {
						matchesOpenContainer = false;
						break;
					}
				}
			}
			if (matchesOpenContainer) {
				while (this.#stack.length > segments.length) {
					const popped = this.#stack.pop()!;
					delta += popped.kind === "array" ? "]" : "}";
				}
				return delta;
			}
		}

		let commonDepth = 0;
		const parentDepth = segments.length - 1;
		while (
			commonDepth < parentDepth &&
			commonDepth + 1 < this.#stack.length &&
			samePathSegment(this.#stack[commonDepth + 1]?.segment, segments[commonDepth])
		) {
			commonDepth++;
		}
		while (this.#stack.length - 1 > commonDepth) {
			const popped = this.#stack.pop()!;
			delta += popped.kind === "array" ? "]" : "}";
		}

		for (let d = commonDepth; d < parentDepth; d++) {
			const seg = segments[d]!;
			const nextSeg = segments[d + 1]!;
			const parent = this.#stack[this.#stack.length - 1]!;
			if (parent.hasEntries) delta += ",";
			parent.hasEntries = true;
			if (seg.kind === "member") {
				delta += `${JSON.stringify(seg.key)}:`;
			}
			const childKind = nextSeg.kind === "element" ? "array" : "object";
			delta += childKind === "array" ? "[" : "{";
			this.#stack.push({ kind: childKind, segment: seg, hasEntries: false });
		}

		const last = segments[parentDepth]!;
		const parent = this.#stack[this.#stack.length - 1]!;
		if (parent.hasEntries) delta += ",";
		parent.hasEntries = true;
		if (last.kind === "member") {
			delta += `${JSON.stringify(last.key)}:`;
		}

		if (containerHint === "array") {
			delta += "[]";
		} else if (containerHint === "object") {
			delta += "{}";
		} else if (typeof arg.stringValue === "string") {
			if (arg.willContinue) {
				delta += `"${JSON.stringify(arg.stringValue).slice(1, -1)}`;
				this.#openStringPath = rawPath;
			} else {
				delta += JSON.stringify(arg.stringValue);
			}
		} else if (typeof arg.numberValue === "number") {
			delta += String(arg.numberValue);
		} else if (typeof arg.boolValue === "boolean") {
			delta += String(arg.boolValue);
		} else if ("nullValue" in arg && arg.nullValue !== undefined) {
			delta += "null";
		} else {
			delta += '""';
		}

		return delta;
	}
}

function scaleGoogleCost(value: number, multiplier: number): number {
	return Math.round(value * multiplier * 1e12) / 1e12;
}

/**
 * Scale catalog-derived usage cost for Google Priority (1.8x) and Flex (0.5x) PayGo tiers.
 * Vertex reports the served tier in usageMetadata.trafficType; AI Studio omits trafficType
 * and follows config.serviceTier. Marks usage.serviceTier so extensions do not re-apply it.
 */
export function applyGoogleServiceTierPricing(usage: Usage, usageMetadata: unknown, requestConfig?: unknown): void {
	const trafficType =
		usageMetadata && typeof usageMetadata === "object"
			? (usageMetadata as { trafficType?: unknown }).trafficType
			: undefined;
	let multiplier = 1;
	let tier: string | undefined;
	if (trafficType === "ON_DEMAND_PRIORITY") {
		multiplier = 1.8;
		tier = "priority";
	} else if (trafficType === "ON_DEMAND_FLEX") {
		multiplier = 0.5;
		tier = "flex";
	} else if (trafficType === "ON_DEMAND") {
		tier = "standard";
	} else if (
		requestConfig &&
		typeof requestConfig === "object" &&
		(requestConfig as { serviceTier?: unknown }).serviceTier === "priority"
	) {
		multiplier = 1.8;
		tier = "priority";
	}
	if (tier) {
		usage.serviceTier = tier;
	}
	if (multiplier === 1) return;
	usage.cost = {
		...usage.cost,
		input: scaleGoogleCost(usage.cost.input, multiplier),
		output: scaleGoogleCost(usage.cost.output, multiplier),
		cacheRead: scaleGoogleCost(usage.cost.cacheRead, multiplier),
		cacheWrite: scaleGoogleCost(usage.cost.cacheWrite, multiplier),
		total: scaleGoogleCost(usage.cost.total, multiplier),
	};
}
