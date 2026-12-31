// pi delta client: chained ContextLease delta requests with transparent full resync.
import fs from "node:fs";

const nativeFetch = globalThis.fetch.bind(globalThis);
const sessions = new Map();
const SKIP = new Set(["messages", "tools", "tool_choice", "stream", "stream_options", "prompt_cache_key", "prompt_cache_retention", "store"]);

function stateFor(model, options) {
    const key = `${model?.provider || "p"}|${options?.sessionId || "default"}`;
    let st = sessions.get(key);
    if (st) {
        sessions.delete(key);
        sessions.set(key, st);
        return st;
    }
    st = { key, lease: null, committed: null, toolsJson: null, pending: null };
    sessions.set(key, st);
    while (sessions.size > 512) sessions.delete(sessions.keys().next().value);
    return st;
}

function logEvent(obj) {
    const p = process.env.PI_DELTA_LOG;
    if (!p) return;
    try {
        fs.appendFileSync(p, JSON.stringify({ ts: new Date().toISOString(), ...obj }) + "\n");
    } catch {
        /* ignore log errors */
    }
}

function normalizeContent(content) {
    if (typeof content === "string") return content;
    if (content == null) return "";
    if (Array.isArray(content)) {
        return content.filter((p) => p && typeof p === "object" && p.type === "text").map((p) => String(p.text ?? "")).join("\n");
    }
    return null;
}

function normalizeMessages(messages) {
    const out = [];
    for (const m of messages) {
        if (!m || typeof m !== "object") return null;
        const content = normalizeContent(m.content);
        if (content === null) return null;
        out.push({ ...m, content });
    }
    return out;
}

function isOkDelta(delta) {
    if (!Array.isArray(delta) || !delta.length) return false;
    const roles = new Set(["assistant", "user", "tool"]);
    if (delta.some((m) => !m || typeof m !== "object" || !roles.has(m.role))) return false;
    const first = delta[0]?.role;
    const last = delta[delta.length - 1]?.role;
    if ((first !== "assistant" && first !== "user") || (last !== "user" && last !== "tool")) return false;
    return !delta.some((m) => m?.role === "system" || m?.role === "developer");
}

function prefixMatch(full, prev) {
    if (!Array.isArray(prev) || prev.length > full.length) return false;
    for (let i = 0; i < prev.length; i++) {
        if (JSON.stringify(full[i]) !== JSON.stringify(prev[i])) return false;
    }
    return true;
}

function baseBody(params) {
    const body = {};
    for (const [k, v] of Object.entries(params)) {
        if (!SKIP.has(k) && v !== undefined && k !== "model_provider") body[k] = v;
    }
    body.model = params.model;
    body.stream = true;
    body.engine_input = process.env.PI_DELTA_ENGINE_INPUT || "input_ids";
    body.engine_messages = process.env.PI_DELTA_ENGINE_MESSAGES || "minimal";
    body.hints = { ttl_ms: parseInt(process.env.PI_DELTA_TTL_MS || "600000", 10) || 600000 };
    return body;
}

function fullBodyFrom(base, params, messages) {
    const fb = { ...base, mode: "full", messages };
    delete fb.parent_lease;
    delete fb.tools;
    if (params.tools !== undefined) fb.tools = params.tools;
    fb.tool_choice = params.tool_choice ?? "auto";
    return fb;
}

export async function applyDeltaPayload(params, model, options) {
    if (!process.env.PI_DELTA_GATEWAY) return params;
    if (!String(model?.baseUrl || "").replace(/\/$/, "").endsWith("/v1/agent")) return params;
    if (!Array.isArray(params?.messages) || !params.messages.length) return params;
    const messages = normalizeMessages(params.messages);
    if (!messages) return params;
    const st = stateFor(model, options);
    const toolsJson = JSON.stringify(params.tools ?? null);
    const delta = st.lease && st.committed && messages.length > st.committed.length && prefixMatch(messages, st.committed)
        && isOkDelta(messages.slice(st.committed.length)) && toolsJson === st.toolsJson ? messages.slice(st.committed.length) : null;
    const mode = delta ? "delta" : "full";
    const body = baseBody(params);
    body.session_id = st.key;
    body.mode = mode;
    if (delta) {
        body.parent_lease = st.lease;
        body.messages = delta;
    } else {
        body.messages = messages;
        if (params.tools !== undefined) body.tools = params.tools;
        body.tool_choice = params.tool_choice ?? "auto";
    }
    st.pending = { messages: messages.slice(), toolsJson, mode, fullBody: mode === "full" ? body : fullBodyFrom(baseBody(params), params, messages) };
    logEvent({ event: "rewrite", key: st.key, mode, n_messages: messages.length, n_delta: delta ? delta.length : 0,
        body_bytes: JSON.stringify(body).length, full_bytes: JSON.stringify(params).length });
    return body;
}

function wrapResponse(resp, st, meta) {
    if (!(resp.headers.get("content-type") || "").includes("text/event-stream") || !resp.body) return resp;
    const decoder = new TextDecoder();
    let buf = "", lease = null, metaObj = null, firstChunk = null, bytes = 0, finished = false;
    const t0 = meta.t0;
    const finalize = () => {
        if (finished) return;
        finished = true;
        const failed = !lease || !metaObj || (metaObj.state && metaObj.state !== "ok");
        if (lease && st.pending && !failed) {
            st.committed = st.pending.messages;
            st.toolsJson = st.pending.toolsJson;
            st.lease = lease;
        } else if (failed) {
            st.lease = null;
            st.committed = null;
            st.toolsJson = null;
        }
        logEvent({ ...meta, event: "delta_bridge", key: st.key, status: resp.status, wire_out_bytes: bytes,
            first_chunk_ms: firstChunk != null ? Math.round(firstChunk - t0) : null, total_ms: Math.round(performance.now() - t0),
            lease_ok: !!lease, meta_state: metaObj?.state ?? null,
            prompt_tokens: metaObj?.prompt_tokens ?? null, engine_body_bytes: metaObj?.gw_ms?.engine_body_bytes ?? null,
            gw_total_ms: metaObj?.gw_ms?.gw_total_ms ?? null, usage: meta.usage ?? null });
    };
    const stream = new ReadableStream({
        async start(controller) {
            const reader = resp.body.getReader();
            try {
                while (true) {
                    const { value, done } = await reader.read();
                    if (done) break;
                    bytes += value.byteLength;
                    if (firstChunk == null) firstChunk = performance.now();
                    buf += decoder.decode(value, { stream: true });
                    let idx;
                    while ((idx = buf.indexOf("\n")) >= 0) {
                        const line = buf.slice(0, idx).trim();
                        buf = buf.slice(idx + 1);
                        if (!line.startsWith("data:")) continue;
                        const p = line.slice(5).trim();
                        if (p === "[DONE]") continue;
                        try {
                            const o = JSON.parse(p);
                            if (o.agent_session && typeof o.agent_session === "object") {
                                if (o.agent_session.lease_id) lease = o.agent_session.lease_id;
                                metaObj = o.agent_session;
                                if (o.usage) meta.usage = o.usage;
                            }
                        } catch {
                            /* ignore partial JSON */
                        }
                    }
                    controller.enqueue(value);
                }
            } catch (e) {
                meta.stream_error = String(e);
            } finally {
                finalize();
                controller.close();
            }
        },
        cancel(reason) {
            meta.cancel = String(reason);
            finalize();
        },
    });
    return new Response(stream, { status: resp.status, headers: resp.headers });
}

export function makeDeltaFetch(model, options) {
    return async function deltaFetch(input, init) {
        const st = stateFor(model, options);
        let mode = "raw";
        try {
            mode = JSON.parse(init?.body)?.mode || "raw";
        } catch {
            mode = "raw";
        }
        const t0 = performance.now();
        const meta = { mode, wire_in_bytes: typeof init?.body === "string" ? init.body.length : 0, headers_ms: 0, t0 };
        let resp = await nativeFetch(input, init);
        meta.headers_ms = Math.round(performance.now() - t0);
        let retryStatus = resp.status === 409 || resp.status === 412 ? resp.status : null;
        if (!retryStatus && resp.status >= 400 && st.pending?.fullBody) {
            try {
                const err = await resp.clone().json();
                if (err?.agent_session?.action === "full_resend") retryStatus = resp.status;
            } catch {
                /* non-JSON error body */
            }
        }
        if (retryStatus && st.pending?.fullBody) {
            const statusBefore = retryStatus;
            try {
                await resp.text();
            } catch {
                /* ignore */
            }
            const fb = st.pending.fullBody;
            resp = await nativeFetch(input, { ...init, body: JSON.stringify(fb) });
            Object.assign(meta, { retried_after: mode, mode: "full_retry", headers_ms: Math.round(performance.now() - t0), wire_in_bytes: JSON.stringify(fb).length });
            logEvent({ event: "retry_full", key: st.key, status_before: statusBefore });
        }
        if (resp.status !== 200) {
            st.lease = null;
            st.committed = null;
            st.toolsJson = null;
            logEvent({ ...meta, event: "delta_bridge", key: st.key, status: resp.status });
        }
        return wrapResponse(resp, st, meta);
    };
}
