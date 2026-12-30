#!/usr/bin/env python3
"""Deterministic pi-like agent transcript workload for P1 gateway experiments."""

import copy
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

SYSTEM_PROMPT = """You are an expert coding assistant operating inside a terminal coding agent harness.

You have access to the tools listed below. Use them to inspect the repository, run commands, and edit files.
Work autonomously: keep going until the task is complete, then reply with a concise summary.

Guidelines:
- Read files before editing them.
- Prefer small, focused edits that preserve surrounding code style.
- Run tests after changes when a test command is discoverable.
- Never fabricate command output; always execute commands to verify.
- Keep the final answer short and factual.
"""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read",
            "description": "Read a file from the workspace. Supports optional offset and limit lines.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Path relative to the workspace root"},
                    "offset": {"type": "integer", "description": "1-based first line to read"},
                    "limit": {"type": "integer", "description": "Maximum number of lines to read"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Execute a bash command in the workspace root and return stdout/stderr.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "The command to run"},
                    "timeout": {"type": "integer", "description": "Timeout in seconds"},
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit",
            "description": "Replace an exact string inside a file with new text.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "oldText": {"type": "string"},
                    "newText": {"type": "string"},
                },
                "required": ["path", "oldText", "newText"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write",
            "description": "Create or overwrite a file with the given content.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
]

_TEMPLATE_LINES = [
    "    if isinstance(value, Mapping):",
    "        return {str(key): normalize(item) for key, item in value.items()}",
    "    if isinstance(value, (list, tuple, set)):",
    "        return [normalize(item) for item in value]",
    "    return value",
    "",
    "def test_dispatch_table_roundtrip(fixture):",
    "    table = fixture.build_dispatch_table()",
    "    assert table['version'] == 3",
    "    for name, entry in table['entries'].items():",
    "        assert isinstance(entry['weights'], list)",
]


def filler_text(seed: int, approx_tokens: int, tokenizer) -> str:
    """Deterministic code/log-like text close to approx_tokens tokens."""
    parts = []
    i = seed
    approx_chars = approx_tokens * 4  # ~4 chars/token for code-ish text
    while sum(len(p) for p in parts) < approx_chars:
        i += 1
        if i % 5 == 0:
            parts.append(
                f"INFO 2026-12-28T10:{i % 60:02d}:{(i * 7) % 60:02d} worker-{i % 8} "
                f"job=build_{i % 97} stage=compile status=ok elapsed_ms={i * 13 % 4000}"
            )
        else:
            parts.append(_TEMPLATE_LINES[i % len(_TEMPLATE_LINES)].replace("value", f"value_{i % 31}"))
    text = "\n".join(parts)
    # Trim to approx token budget
    toks = tokenizer.encode(text, add_special_tokens=False)
    if len(toks) > approx_tokens:
        text = tokenizer.decode(toks[:approx_tokens])
    return text




def make_pair(step: int, result_tokens: int, tokenizer, tool_name=None):
    """One assistant tool_call + one tool result (a typical agent delta turn)."""
    call_id = f"call_{step:05d}"
    if tool_name is None:
        tool_name = "bash" if step % 3 else "read"
    if tool_name == "bash":
        args = {"command": f"pytest tests/test_dispatch.py -k case_{step} -q"}
    elif tool_name == "read":
        args = {"path": f"src/dispatch_{step % 9}.py", "offset": (step % 5) * 40 + 1, "limit": 120}
    else:
        args = {"path": "src/dispatch.py"}
    assistant = {
        "role": "assistant",
        "content": "" if step % 2 else f"Checking step {step} before patching the dispatch table.",
        "tool_calls": [
            {
                "id": call_id,
                "type": "function",
                "function": {"name": tool_name, "arguments": json.dumps(args)},
            }
        ],
    }
    tool = {
        "role": "tool",
        "tool_call_id": call_id,
        "content": filler_text(step * 17 + 3, max(32, result_tokens), tokenizer),
    }
    return [assistant, tool]


def _render_len(tokenizer, messages, tools, template_kwargs):
    text = tokenizer.apply_chat_template(
        messages,
        tools=tools,
        tokenize=False,
        add_generation_prompt=False,
        return_dict=False,
        **template_kwargs,
    )
    return len(tokenizer.encode(text, add_special_tokens=False))


def build_initial_and_deltas(
    tokenizer,
    target_tokens: int,
    template_kwargs=None,
    tools=None,
    n_deltas: int = 4,
    delta_result_tokens: int = 400,
    system_prompt=None,
):
    """Build initial transcript (ends with a tool message => valid generation turn)
    whose closed render is ~target_tokens, plus `n_deltas` (assistant, tool) deltas.

    Returns (initial_messages, deltas, meta) where deltas[i] is a list of messages
    to append to the previous state.
    """
    template_kwargs = template_kwargs or {"enable_thinking": False}
    tools = TOOLS if tools is None else tools
    messages = [
        {"role": "system", "content": system_prompt if system_prompt is not None else SYSTEM_PROMPT},
        {"role": "user", "content": "Investigate the failing dispatch test and fix the regression."},
    ]
    header_len = _render_len(tokenizer, messages, tools, template_kwargs)
    budget = target_tokens - header_len
    # average pair cost: result tokens + ~55 frame tokens
    sizes = [250, 600, 1500, 300, 180]
    step = 0
    est_remaining = budget
    while est_remaining > 1200:
        result_tokens = sizes[step % len(sizes)]
        pair = make_pair(step + 1, result_tokens, tokenizer)
        messages.extend(pair)
        step += 1
        est_remaining -= result_tokens + 55
    if est_remaining > 80:
        pair = make_pair(step + 1, int(est_remaining - 40), tokenizer)
        messages.extend(pair)
        step += 1

    # one adjustment pass: measure and (if needed) append/trim roughly
    actual = _render_len(tokenizer, messages, tools, template_kwargs)
    if actual < target_tokens - 120:
        extra = max(60, target_tokens - actual - 50)
        messages.extend(make_pair(step + 1, extra, tokenizer))
        step += 1
        actual = _render_len(tokenizer, messages, tools, template_kwargs)

    deltas = []
    for i in range(n_deltas):
        deltas.append(make_pair(1000 + i, delta_result_tokens, tokenizer))
    meta = {
        "target_tokens": target_tokens,
        "initial_closed_tokens": actual,
        "initial_message_count": len(messages),
        "initial_steps": step,
        "n_deltas": n_deltas,
        "delta_result_tokens": delta_result_tokens,
    }
    return copy.deepcopy(messages), deltas, meta


def clone_messages(messages):
    return copy.deepcopy(messages)
