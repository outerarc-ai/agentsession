// Unit test for pi_delta_bridge.js: mode transitions (full -> delta -> full on mutation),
// SSE lease capture, content normalization, and 409 transparent full-resync.
import assert from "node:assert";
import fs from "node:fs";

const LOG = "/tmp/p3_delta_bridge_unit.log";
fs.writeFileSync(LOG, "");
process.env.PI_DELTA_GATEWAY = "1";
process.env.PI_DELTA_LOG = LOG;
process.env.PI_DELTA_TTL_MS = "1234";

let calls = [];
let behavior = () => sseResponse("l_1");

function sseResponse(lease, status = 200) {
    const payload = [
        `data: ${JSON.stringify({ choices: [{ delta: { content: "ok" }, finish_reason: null }] })}`,
        `data: ${JSON.stringify({ choices: [], usage: { prompt_tokens: 10, completion_tokens: 1, total_tokens: 11 }, agent_session: { lease_id: lease, prompt_tokens: 10, cached_tokens: 8, fresh_tokens: 2 } })}`,
        "data: [DONE]",
        "",
    ].join("\n");
    return new Response(payload, { status, headers: { "content-type": "text/event-stream" } });
}

globalThis.fetch = async (url, init) => {
    const body = JSON.parse(init.body);
    calls.push({ url, body });
    return behavior(body, calls.length);
};

const bridge = await import("./pi_delta_bridge.js");
const model = { provider: "sglang", baseUrl: "http://127.0.0.1:31200/v1/agent" };
const opts = { sessionId: "ut-1" };
const url = "http://127.0.0.1:31200/v1/agent/chat/completions";
const tools = [{ type: "function", function: { name: "bash", parameters: { type: "object" } } }];
const base = {
    model: "qwen3-8b",
    temperature: 0,
    max_completion_tokens: 32,
    stream: true,
    tools,
    tool_choice: "auto",
};
const m1 = [{ role: "system", content: "sys" }, { role: "user", content: [{ type: "text", text: "hi" }] }];

// 1) first request -> full
let body1 = await bridge.applyDeltaPayload({ ...base, messages: m1 }, model, opts);
assert.equal(body1.mode, "full");
assert.equal(body1.session_id, "sglang|ut-1");
assert.equal(body1.messages[1].content, "hi");
assert.deepEqual(body1.tools, tools);
assert.deepEqual(body1.hints, { ttl_ms: 1234 });
assert.equal(body1.engine_input, "input_ids");
assert.equal(body1.engine_messages, "minimal");

const fetch1 = bridge.makeDeltaFetch(model, opts, "ut-1");
let resp = await fetch1(url, { method: "POST", body: JSON.stringify(body1) });
await resp.text();

// 2) append-only -> delta with lease
// 1b) engine protocol defaults configurable for Rust messages/full frontend
process.env.PI_DELTA_ENGINE_INPUT = "messages";
process.env.PI_DELTA_ENGINE_MESSAGES = "full";
const bodyMsg = await bridge.applyDeltaPayload({ ...base, messages: m1 }, model, { sessionId: "ut-msg" });
assert.equal(bodyMsg.engine_input, "messages");
assert.equal(bodyMsg.engine_messages, "full");
delete process.env.PI_DELTA_ENGINE_INPUT;
delete process.env.PI_DELTA_ENGINE_MESSAGES;

const m2 = [
    ...m1,
    { role: "assistant", content: "", tool_calls: [{ id: "c1", type: "function", function: { name: "bash", arguments: "{}" } }] },
    { role: "tool", content: "result", tool_call_id: "c1" },
];
let body2 = await bridge.applyDeltaPayload({ ...base, messages: m2 }, model, opts);
assert.equal(body2.mode, "delta");
assert.equal(body2.parent_lease, "l_1");
assert.equal(body2.messages.length, 2);
assert.equal("tools" in body2, false);
assert.equal(body2.tools, undefined);
behavior = () => sseResponse("l_2");
resp = await fetch1(url, { method: "POST", body: JSON.stringify(body2) });
await resp.text();

// 3) mutation (compaction/summary rewrites the prefix) -> full resend
const m3 = [{ role: "system", content: "sys" }, { role: "user", content: "summary" }, { role: "user", content: "continue" }];
let body3 = await bridge.applyDeltaPayload({ ...base, messages: m3 }, model, opts);
assert.equal(body3.mode, "full");
assert.equal(body3.messages.length, 3);
assert.equal(body3.parent_lease, undefined);
assert.equal(body3.tools.length, 1);

// 4) tools changed -> full resend even on append-only messages
const body4 = await bridge.applyDeltaPayload({ ...base, tools: [], messages: [...m1, { role: "user", content: "next" }] }, model, opts);
assert.equal(body4.mode, "full");
assert.equal(body4.messages.length, 3);

// 5) 409 on delta -> transparent full retry
const opts2 = { sessionId: "ut-2" };
const model2 = { ...model };
const fetch2 = bridge.makeDeltaFetch(model2, opts2, "ut-2");
behavior = () => sseResponse("l_a");
let b = await bridge.applyDeltaPayload({ ...base, messages: m1 }, model2, opts2);
assert.equal(b.mode, "full");
let r = await fetch2(url, { method: "POST", body: JSON.stringify(b) });
await r.text();
const d1 = [
    ...m1,
    { role: "assistant", content: "", tool_calls: [{ id: "c1", type: "function", function: { name: "bash", arguments: "{}" } }] },
    { role: "tool", content: "out", tool_call_id: "c1" },
];
b = await bridge.applyDeltaPayload({ ...base, messages: d1 }, model2, opts2);
assert.equal(b.mode, "delta");
assert.equal(b.parent_lease, "l_a");
let n = 0;
behavior = (body, idx) => {
    n += 1;
    if (n === 1) return new Response(JSON.stringify({ error: { message: "reclaimed", code: 409 } }), { status: 409, headers: { "content-type": "application/json" } });
    return sseResponse("l_b");
};
r = await fetch2(url, { method: "POST", body: JSON.stringify(b) });
assert.equal(r.status, 200);
const txt = await r.text();
assert.ok(txt.includes("agent_session"));
assert.equal(n, 2);
assert.equal(calls[calls.length - 1].body.mode, "full");
assert.equal(calls[calls.length - 1].body.messages.length, 4);

// 6) lease after retry is reused for the next delta
const d2 = [...d1, { role: "assistant", content: "done" }, { role: "user", content: "more" }];
const b2 = await bridge.applyDeltaPayload({ ...base, messages: d2 }, model2, opts2);
assert.equal(b2.mode, "delta");
assert.equal(b2.parent_lease, "l_b");

// 7) upstream_error in SSE meta clears lease so next request does full resync
const opts3 = { sessionId: "ut-err" };
const fetch3 = bridge.makeDeltaFetch(model, opts3, "ut-err");
behavior = () => sseResponse("l_err");
let e1 = await bridge.applyDeltaPayload({ ...base, messages: m1 }, model, opts3);
await (await fetch3(url, { method: "POST", body: JSON.stringify(e1) })).text();
behavior = () => new Response([
    `data: ${JSON.stringify({ choices: [{ delta: { content: "bad" }, finish_reason: "stop" }] })}`,
    `data: ${JSON.stringify({ choices: [], usage: { prompt_tokens: 9 }, agent_session: { state: "upstream_error", lease_id: null, reason: "prompt_tokens_mismatch", action: "full_resend" } })}`,
    "data: [DONE]", "",
].join("\n"), { status: 200, headers: { "content-type": "text/event-stream" } });
let e2 = await bridge.applyDeltaPayload({ ...base, messages: [...m1, { role: "user", content: "next" }] }, model, opts3);
assert.equal(e2.mode, "delta");
await (await fetch3(url, { method: "POST", body: JSON.stringify(e2) })).text();
let e3 = await bridge.applyDeltaPayload({ ...base, messages: [...m1, { role: "user", content: "next" }, { role: "assistant", content: "ok" }, { role: "user", content: "more" }] }, model, opts3);
assert.equal(e3.mode, "full");

// 8) compaction/truncation (negative message offset) -> full resync
const compacted = [m1[0] ?? { role: "system", content: "s" }, { role: "user", content: "summary of earlier work" }];
const e4 = await bridge.applyDeltaPayload({ ...base, messages: compacted }, model2, opts2);
assert.equal(e4.mode, "full");
assert.equal(e4.messages.length, compacted.length);

const logLines = fs.readFileSync(LOG, "utf8").trim().split("\n").map((l) => JSON.parse(l));
const events = logLines.map((x) => x.event);
assert.ok(events.includes("rewrite"));
assert.ok(events.includes("retry_full"));
console.log("PASS p3_delta_bridge_unit: full/delta/mutation/tools/409-fallback/lease-reuse");
