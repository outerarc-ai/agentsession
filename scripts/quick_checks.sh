#!/usr/bin/env bash
# Local CPU regression checks for AgentSession (no GPU required).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "[quick_checks] py_compile"
python3 -m py_compile src/*.py src/engine_ext/ags_session_ext.py

echo "[quick_checks] plugin guard unit tests"
python3 src/plugin_unit_test.py

echo "[quick_checks] pi bridge unit tests"
node src/p3_delta_bridge_unit.mjs

TOK="${AGENTSESSION_TOKENIZER:-$ROOT/scratch/tokenizer-qwen3-8b}"
if [ -d "$TOK" ]; then
  echo "[quick_checks] harness contract ($TOK)"
  python3 src/p12_harness_contract_test.py
  echo "[quick_checks] lifecycle / edge cases / encode fusion"
  python3 src/p2b_lifecycle_test.py --tokenizer "$TOK"
  python3 src/p5_edge_cases_test.py --tokenizer "$TOK"
  python3 src/p13_gateway_encode_fusion_bench.py "$TOK" /tmp/ags_session_p13_bench.json >/dev/null
  echo "[quick_checks] p13 token equality: $(python3 -c 'import json; print(json.load(open("/tmp/ags_session_p13_bench.json"))["token_equality"])')"
else
  echo "[quick_checks] tokenizer not found at $TOK; skipping p12/p2b/p5/p13"
  echo "               set AGENTSESSION_TOKENIZER or fetch tokenizer files into scratch/tokenizer-qwen3-8b"
fi
echo "[quick_checks] done"
