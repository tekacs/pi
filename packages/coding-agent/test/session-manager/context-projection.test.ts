import { CACHE_CHECKPOINT, getCurrentSystemPrompt, getCurrentTools, type SystemMessage } from "@earendil-works/pi-ai";
import { describe, expect, it } from "vitest";
import {
	buildContextEntries,
	buildSessionContext,
	buildSessionProjection,
	type ContextProjection,
	type ContextProjectionFrame,
	type CustomEntry,
	PROJECTION_TYPE,
	type SessionEntry,
	SessionManager,
	type SessionMessageEntry,
	sessionEntryToContextMessages,
} from "../../src/core/session-manager.ts";

function msg(id: string, parentId: string | null, role: "user" | "assistant", text: string): SessionMessageEntry {
	const base = { type: "message" as const, id, parentId, timestamp: "2025-01-01T00:00:00Z" };
	if (role === "user") return { ...base, message: { role, content: text, timestamp: 1 } };
	return {
		...base,
		message: {
			role,
			content: [{ type: "text", text }],
			api: "anthropic-messages",
			provider: "anthropic",
			model: "claude-test",
			usage: {
				input: 1,
				output: 1,
				cacheRead: 0,
				cacheWrite: 0,
				totalTokens: 2,
				cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
			},
			stopReason: "stop",
			timestamp: 1,
		},
	};
}

function assistantCall(id: string, parentId: string | null, callId: string): SessionMessageEntry {
	const entry = msg(id, parentId, "assistant", "");
	if (entry.message.role !== "assistant") throw new Error("expected assistant message");
	entry.message.content = [{ type: "toolCall", id: callId, name: "read", arguments: { path: "file" } }];
	entry.message.stopReason = "toolUse";
	return entry;
}

function toolResult(id: string, parentId: string | null, callId: string, text: string): SessionMessageEntry {
	return {
		type: "message",
		id,
		parentId,
		timestamp: "2025-01-01T00:00:00Z",
		message: {
			role: "toolResult",
			toolCallId: callId,
			toolName: "read",
			content: [{ type: "text", text }],
			isError: false,
			timestamp: 1,
		},
	};
}

function custom(id: string, parentId: string | null, customType: string, data?: unknown): CustomEntry {
	return { type: "custom", id, parentId, timestamp: "2025-01-01T00:00:00Z", customType, data };
}

function projection(id: string, parentId: string | null, data: ContextProjection): CustomEntry<ContextProjection> {
	return custom(id, parentId, PROJECTION_TYPE, data) as CustomEntry<ContextProjection>;
}

function projectionFrame(
	id: string,
	parentId: string | null,
	data: ContextProjectionFrame,
): CustomEntry<ContextProjectionFrame> {
	return custom(id, parentId, PROJECTION_TYPE, data) as CustomEntry<ContextProjectionFrame>;
}

describe("with projections", () => {
	it.each([false, true])("preserves system control when suppressing a checkpoint (compacted=%s)", (compacted) => {
		const system: SystemMessage = {
			role: "system",
			content: "Keep these instructions",
			timestamp: 1,
			toolsAdded: ["read", "bash"].map((name) => ({
				name,
				description: name,
				parameters: { type: "object", properties: {} },
			})),
		};
		const entries: SessionEntry[] = [
			{ type: "message", id: "head", parentId: null, timestamp: "2025-01-01T00:00:00Z", message: system },
			msg("work", "head", "user", "kept work"),
		];
		if (compacted)
			entries.push({
				type: "compaction",
				id: "checkpoint",
				parentId: "work",
				timestamp: "2025-01-01T00:00:01Z",
				firstKeptEntryId: "work",
				summary: "old summary",
				tokensBefore: 100,
				systemMessage: system,
			});
		entries.push({
			type: "message",
			id: "patch",
			parentId: entries.at(-1)!.id,
			timestamp: "2025-01-01T00:00:02Z",
			message: { role: "system", content: "Later instructions", toolsRemoved: [{ name: "bash" }], timestamp: 2 },
		});
		entries.push(
			projection("fold", "patch", {
				key: "fold",
				sourceEntryIds: [compacted ? "checkpoint" : "head", "patch"],
				replacement: { messages: [] },
			}),
		);
		const folded = buildSessionContext(entries).messages;
		expect(getCurrentTools(folded).map((tool) => tool.name)).toEqual(["read"]);
		expect(getCurrentSystemPrompt(folded)).toContain("Keep these instructions");
		expect(getCurrentSystemPrompt(folded)).toContain("Later instructions");
		expect(folded.filter((m) => m.role === "system")).toHaveLength(2);
		expect(folded.some((m) => m.role === "compactionSummary")).toBe(false);
		entries.push(projection("expand", "fold", { key: "fold", sourceEntryIds: [], replacement: null }));
		const expanded = buildSessionContext(entries).messages;
		expect(getCurrentTools(expanded)).toEqual(getCurrentTools(folded));
		expect(expanded.filter((m) => m.role === "system")).toHaveLength(2);
		expect(expanded.some((m) => m.role === "compactionSummary")).toBe(compacted);
		// Historical source objects remain intact, and branch rollback selects the old view.
		expect(buildSessionContext(entries, "fold").messages).toEqual(folded);
		expect(system.toolsAdded).toHaveLength(2);
	});

	it("replaces arbitrary source entries at their first position", () => {
		const entries: SessionEntry[] = [
			msg("1", null, "user", "search attempt"),
			msg("2", "1", "assistant", "raw output"),
			msg("3", "2", "user", "retained work"),
			projection("4", "3", {
				key: "test:archive",
				sourceEntryIds: ["1", "2"],
				replacement: {
					customType: "test-archive",
					content: "The search established the final location.",
					display: true,
					details: { sourceCount: 2 },
				},
			}),
			msg("5", "4", "user", "current work"),
		];

		const projected = buildContextEntries(entries);
		expect(projected.map((entry) => entry.id)).toEqual(["4", "3", "5"]);
		expect(projected[0]).toMatchObject({
			type: "custom_message",
			customType: "test-archive",
			content: "The search established the final location.",
			display: true,
		});
		expect(buildSessionContext(entries).messages.map((message) => message.role)).toEqual(["custom", "user", "user"]);
	});

	it("inserts an ordered replacement message sequence", () => {
		const bridgeResult = toolResult("bridge-result", null, "prior-call", "Result archived in summary.").message;
		const bridgeCall = assistantCall("bridge-call", null, "later-call").message;
		const entries: SessionEntry[] = [
			msg("1", null, "user", "before"),
			msg("2", "1", "assistant", "replace me"),
			projection("3", "2", {
				key: "test:sequence",
				sourceEntryIds: ["2"],
				replacement: {
					messages: [
						bridgeResult,
						{
							role: "custom",
							customType: "test-archive",
							content: "summary",
							display: true,
							timestamp: 2,
						},
						bridgeCall,
					],
				},
			}),
			msg("4", "3", "user", "after"),
		];

		const projected = buildContextEntries(entries);
		expect(projected.map((entry) => entry.id)).toEqual(["1", "3", "3:1", "3:2", "4"]);
		expect(projected.slice(1, 4).map((entry) => entry.type)).toEqual(["message", "custom_message", "message"]);
		expect(buildSessionContext(entries).messages.map((message) => message.role)).toEqual([
			"user",
			"toolResult",
			"custom",
			"assistant",
			"user",
		]);
	});

	it("applies many disjoint directives from one frame", () => {
		const entries: SessionEntry[] = [
			msg("1", null, "user", "first raw"),
			msg("2", "1", "assistant", "second raw"),
			msg("3", "2", "user", "middle raw"),
			msg("4", "3", "assistant", "fourth raw"),
			projectionFrame("5", "4", {
				version: 2,
				key: "test:frame",
				generation: 1,
				fingerprint: "frame-1",
				directives: [
					{
						key: "first-pair",
						sourceEntryIds: ["1", "2"],
						replacement: { customType: "summary", content: "first summary", display: true },
					},
					{
						key: "last",
						sourceEntryIds: ["4"],
						replacement: { customType: "summary", content: "last summary", display: true },
					},
				],
			}),
			msg("6", "5", "user", "current"),
		];

		const projected = buildContextEntries(entries);
		expect(projected.map((entry) => entry.id)).toEqual(["5", "3", "5:d1", "6"]);
		expect(
			projected
				.flatMap(sessionEntryToContextMessages)
				.map((message) => ("content" in message ? message.content : undefined)),
		).toEqual(["first summary", "middle raw", "last summary", "current"]);
	});

	it("places a replacement at its explicit historical anchor", () => {
		const entries: SessionEntry[] = [
			msg("1", null, "user", "first raw"),
			msg("2", "1", "assistant", "middle raw"),
			msg("3", "2", "user", "last raw"),
			projectionFrame("4", "3", {
				version: 2,
				key: "test:placement",
				generation: 1,
				fingerprint: "placement-1",
				directives: [
					{
						key: "placed",
						sourceEntryIds: ["1", "3"],
						anchorEntryId: "3",
						replacement: { customType: "summary", content: "placed summary", display: true },
					},
				],
			}),
		];

		expect(buildContextEntries(entries).map((entry) => entry.id)).toEqual(["2", "4"]);
	});

	it("preserves every replacement sharing one unsuppressed anchor", () => {
		const entries: SessionEntry[] = [
			msg("1", null, "user", "first raw"),
			msg("2", "1", "assistant", "shared anchor"),
			msg("3", "2", "user", "last raw"),
			projectionFrame("4", "3", {
				version: 2,
				key: "test:shared-anchor",
				generation: 1,
				fingerprint: "shared-anchor-1",
				directives: [
					{
						key: "first",
						sourceEntryIds: ["1"],
						anchorEntryId: "2",
						replacement: { customType: "summary", content: "first summary", display: true },
					},
					{
						key: "last",
						sourceEntryIds: ["3"],
						anchorEntryId: "2",
						replacement: { customType: "summary", content: "last summary", display: true },
					},
				],
			}),
		];

		expect(buildContextEntries(entries).map((entry) => entry.id)).toEqual(["4", "4:d1", "2"]);
	});

	it("separates source suppression from independently placed summaries", () => {
		const entries: SessionEntry[] = [
			msg("1", null, "user", "first raw"),
			msg("2", "1", "assistant", "middle raw"),
			msg("3", "2", "user", "last raw"),
			projectionFrame("4", "3", {
				version: 2,
				key: "test:independent-placement",
				generation: 1,
				fingerprint: "independent-placement-1",
				directives: [
					{
						key: "suppress",
						sourceEntryIds: ["1", "3"],
						replacement: { messages: [] },
					},
					{
						key: "first-summary",
						sourceEntryIds: [],
						anchorEntryId: "1",
						replacement: { customType: "summary", content: "first summary", display: true },
					},
					{
						key: "last-summary",
						sourceEntryIds: [],
						anchorEntryId: "3",
						replacement: { customType: "summary", content: "last summary", display: true },
					},
				],
			}),
		];

		expect(buildContextEntries(entries).map((entry) => entry.id)).toEqual(["4:d1", "2", "4:d2"]);
	});

	it("mounts replacement context at a non-message semantic-state entry", () => {
		const entries: SessionEntry[] = [
			msg("1", null, "user", "before scope"),
			custom("2", "1", "posture.transaction", { schema: 4 }),
			msg("3", "2", "assistant", "after scope"),
			projectionFrame("4", "3", {
				version: 2,
				key: "test:semantic-anchor",
				generation: 1,
				fingerprint: "semantic-anchor-1",
				directives: [
					{
						key: "description",
						sourceEntryIds: [],
						anchorEntryId: "2",
						replacement: { customType: "scope-description", content: "stable scope", display: false },
					},
				],
			}),
		];

		const projected = buildContextEntries(entries);
		expect(projected.map((entry) => entry.id)).toEqual(["1", "4", "2", "3"]);
		expect(projected[1]).toMatchObject({
			type: "custom_message",
			customType: "scope-description",
			content: "stable scope",
		});
	});

	it("replaces an owned frame as a whole", () => {
		const entries: SessionEntry[] = [
			msg("1", null, "user", "first raw"),
			msg("2", "1", "assistant", "second raw"),
			msg("3", "2", "user", "third raw"),
			projectionFrame("4", "3", {
				version: 2,
				key: "test:frame",
				generation: 1,
				fingerprint: "frame-1",
				directives: [
					{
						key: "first",
						sourceEntryIds: ["1"],
						replacement: { customType: "summary", content: "old first", display: true },
					},
					{
						key: "third",
						sourceEntryIds: ["3"],
						replacement: { customType: "summary", content: "old third", display: true },
					},
				],
			}),
			projectionFrame("5", "4", {
				version: 2,
				key: "test:frame",
				generation: 2,
				fingerprint: "frame-2",
				directives: [
					{
						key: "third",
						sourceEntryIds: ["3"],
						replacement: { customType: "summary", content: "new third", display: true },
					},
				],
			}),
		];

		expect(buildContextEntries(entries).map((entry) => entry.id)).toEqual(["1", "2", "5"]);
		expect(buildContextEntries(entries, "4").map((entry) => entry.id)).toEqual(["4", "2", "4:d1"]);
	});

	it("marks the stable prefix before the union of old and new projection ranges", () => {
		const entries: SessionEntry[] = [
			msg("1", null, "user", "stable prefix"),
			msg("2", "1", "assistant", "old source"),
			msg("3", "2", "user", "new source"),
			projectionFrame("4", "3", {
				version: 2,
				key: "test:checkpoint",
				generation: 1,
				fingerprint: "checkpoint-1",
				directives: [
					{
						key: "old",
						sourceEntryIds: ["2"],
						replacement: { customType: "summary", content: "old summary", display: true },
					},
				],
			}),
			msg("5", "4", "assistant", "unchanged tail"),
			projectionFrame("6", "5", {
				version: 2,
				key: "test:checkpoint",
				generation: 2,
				fingerprint: "checkpoint-2",
				directives: [
					{
						key: "new",
						sourceEntryIds: ["3"],
						replacement: { customType: "summary", content: "new summary", display: true },
					},
				],
			}),
			msg("7", "6", "user", "current"),
		];

		const projected = buildContextEntries(entries);
		expect(projected.find((entry) => entry.id === "1")?.[CACHE_CHECKPOINT]).toBe(true);
		expect(projected.filter((entry) => entry[CACHE_CHECKPOINT])).toHaveLength(1);
		const checkpoint = buildSessionContext(entries).messages[0];
		expect(checkpoint).toMatchObject({ role: "user", content: "stable prefix" });
		expect((checkpoint as typeof checkpoint & { [CACHE_CHECKPOINT]?: true })[CACHE_CHECKPOINT]).toBe(true);
		expect(entries[0][CACHE_CHECKPOINT]).toBeUndefined();
	});

	it("marks the stable prefix when a replacement frame clears its prior range", () => {
		const entries: SessionEntry[] = [
			msg("1", null, "user", "stable prefix"),
			msg("2", "1", "assistant", "restored source"),
			projectionFrame("3", "2", {
				version: 2,
				key: "test:clear-checkpoint",
				generation: 1,
				fingerprint: "clear-checkpoint-1",
				directives: [
					{
						key: "old",
						sourceEntryIds: ["2"],
						replacement: { customType: "summary", content: "old summary", display: true },
					},
				],
			}),
			projectionFrame("4", "3", {
				version: 2,
				key: "test:clear-checkpoint",
				generation: 2,
				fingerprint: "clear-checkpoint-2",
				directives: [],
			}),
			msg("5", "4", "user", "current"),
		];

		const projected = buildContextEntries(entries);
		expect(projected.map((entry) => entry.id)).toEqual(["1", "2", "5"]);
		expect(projected[0][CACHE_CHECKPOINT]).toBe(true);
	});

	it("rejects an internally overlapping frame without partially applying it", () => {
		const entries: SessionEntry[] = [
			msg("1", null, "user", "first"),
			msg("2", "1", "assistant", "second"),
			projectionFrame("3", "2", {
				version: 2,
				key: "test:invalid",
				generation: 1,
				fingerprint: "invalid",
				directives: [
					{
						key: "left",
						sourceEntryIds: ["1", "2"],
						replacement: { customType: "summary", content: "left", display: true },
					},
					{
						key: "right",
						sourceEntryIds: ["2"],
						replacement: { customType: "summary", content: "right", display: true },
					},
				],
			}),
		];

		expect(buildContextEntries(entries).map((entry) => entry.id)).toEqual(["1", "2", "3"]);
		expect(buildSessionContext(entries).messages).toMatchObject([
			{ role: "user", content: "first" },
			{ role: "assistant", content: [{ type: "text", text: "second" }] },
		]);
	});

	it("rejects an older overlapping frame as one atomic unit", () => {
		const entries: SessionEntry[] = [
			msg("1", null, "user", "first"),
			msg("2", "1", "assistant", "second"),
			msg("3", "2", "user", "third"),
			projectionFrame("4", "3", {
				version: 2,
				key: "test:older-frame",
				generation: 1,
				fingerprint: "older",
				directives: [
					{
						key: "first",
						sourceEntryIds: ["1"],
						replacement: { customType: "summary", content: "first summary", display: true },
					},
					{
						key: "third",
						sourceEntryIds: ["3"],
						replacement: { customType: "summary", content: "third summary", display: true },
					},
				],
			}),
			projectionFrame("5", "4", {
				version: 2,
				key: "test:newer-frame",
				generation: 1,
				fingerprint: "newer",
				directives: [
					{
						key: "third",
						sourceEntryIds: ["3"],
						replacement: { customType: "summary", content: "new third", display: true },
					},
				],
			}),
		];

		expect(buildContextEntries(entries).map((entry) => entry.id)).toEqual(["1", "2", "5"]);
	});

	it("lets a newer overlapping projection own the shared range", () => {
		const entries: SessionEntry[] = [
			msg("1", null, "user", "first"),
			msg("2", "1", "assistant", "second"),
			msg("3", "2", "user", "third"),
			projection("4", "3", {
				key: "test:older",
				sourceEntryIds: ["1", "2"],
				replacement: { customType: "older", content: "older summary", display: true },
			}),
			projection("5", "4", {
				key: "test:newer",
				sourceEntryIds: ["2", "3"],
				replacement: { customType: "newer", content: "newer summary", display: true },
			}),
		];

		expect(buildContextEntries(entries).map((entry) => entry.id)).toEqual(["1", "5"]);
	});

	it("restores sources when a later directive clears the projection", () => {
		const entries: SessionEntry[] = [
			msg("1", null, "user", "first"),
			msg("2", "1", "assistant", "second"),
			projection("3", "2", {
				key: "test:archive",
				sourceEntryIds: ["1", "2"],
				replacement: { customType: "test-archive", content: "summary", display: true },
			}),
			projection("4", "3", { key: "test:archive", sourceEntryIds: [], replacement: null }),
		];

		expect(buildContextEntries(entries).map((entry) => entry.id)).toEqual(["1", "2"]);
		expect(buildContextEntries(entries, "2").map((entry) => entry.id)).toEqual(["1", "2"]);
	});

	it("keeps SessionManager cached context entries and projection identical across appends, edits, projections, and branching", () => {
		const sm = SessionManager.inMemory();
		const assertMatchesStandalone = () => {
			const raw = sm.getEntries();
			const leaf = sm.getLeafId();
			expect(sm.buildContextEntries()).toEqual(buildContextEntries(raw, leaf));
			expect(sm.buildSessionProjection()).toEqual(buildSessionProjection(raw, leaf));
		};

		const u1 = sm.appendMessage({ role: "user", content: "first", timestamp: 1 });
		assertMatchesStandalone();

		// Mutating returned arrays must not poison the cache.
		sm.buildContextEntries().push(msg("fake", null, "user", "poison"));
		sm.buildSessionProjection().messages.push({ role: "user", content: "poison", timestamp: 2 });
		assertMatchesStandalone();

		sm.appendThinkingLevelChange("high");
		sm.appendModelChange("anthropic", "claude-1");
		const a1 = sm.appendMessage({
			role: "assistant",
			content: [{ type: "text", text: "reply-1" }],
			api: "anthropic-messages",
			provider: "anthropic",
			model: "claude-2",
			usage: {
				input: 10,
				output: 5,
				cacheRead: 0,
				cacheWrite: 0,
				totalTokens: 15,
				cost: { input: 0, output: 0, cacheRead: 0, cacheWrite: 0, total: 0 },
			},
			stopReason: "stop",
			timestamp: 2,
		});
		assertMatchesStandalone();

		sm.appendCustomEntry(PROJECTION_TYPE, {
			version: 2,
			key: "test:cache",
			generation: 1,
			fingerprint: "fp-1",
			directives: [
				{
					key: "fold-1",
					sourceEntryIds: [u1],
					replacement: { customType: "summary", content: "folded", display: true },
				},
			],
		});
		assertMatchesStandalone();

		const u2 = sm.appendMessage({ role: "user", content: "second", timestamp: 3 });
		sm.appendCustomMessageEntry("note", "aside", false);
		assertMatchesStandalone();

		sm.appendContextEdit(u2, { content: "edited second" });
		assertMatchesStandalone();

		sm.appendCompaction("compacted", u2, 100);
		assertMatchesStandalone();

		sm.appendMessage({ role: "user", content: "after compaction", timestamp: 4 });
		assertMatchesStandalone();

		sm.branch(a1);
		assertMatchesStandalone();

		sm.branchWithSummary(u1, "branched away");
		assertMatchesStandalone();

		sm.resetLeaf();
		assertMatchesStandalone();
	});
});
