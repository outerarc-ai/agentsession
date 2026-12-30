#!/usr/bin/env python3
"""Pure-Python unit guards for the out-of-tree SGLang plugin (no GPU/SGLang needed)."""
import dataclasses
import os
import sys
import types
from array import array

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "engine_ext"))
import ags_session_ext as ext  # noqa: E402


class FakeRadixKey:
    def __init__(self, token_ids, extra_key=None, is_bigram=False, limit=None, cache_salt=None,
                 request_cache_salt=None, media_identity=None):
        self.token_ids = token_ids
        self.extra_key = extra_key
        self.is_bigram = is_bigram
        self.limit = limit
        self.cache_salt = cache_salt
        self.request_cache_salt = cache_salt if request_cache_salt is None else request_cache_salt
        self.media_identity = media_identity

    def __len__(self):
        n = len(self.token_ids)
        if self.limit is not None and self.limit < n:
            return self.limit
        return n if not self.is_bigram else max(0, n - 1)


def install_fake_sglang():
    mods = {
        "sglang": types.ModuleType("sglang"),
        "sglang.srt": types.ModuleType("sglang.srt"),
        "sglang.srt.mem_cache": types.ModuleType("sglang.srt.mem_cache"),
        "sglang.srt.mem_cache.radix_cache": types.ModuleType("sglang.srt.mem_cache.radix_cache"),
    }
    mods["sglang.srt.mem_cache.radix_cache"].RadixKey = FakeRadixKey
    mods["sglang.srt.mem_cache"].radix_cache = mods["sglang.srt.mem_cache.radix_cache"]
    sys.modules.update(mods)


@dataclasses.dataclass
class Params:
    key: object
    req: object


class SP:
    def __init__(self, **kw):
        self.offset = kw.get("offset", 8)
        self.rid = kw.get("rid", "r1")
        self.share_history = kw.get("share_history", False)
        self.replace = kw.get("replace", False)
        self.drop_previous_output = kw.get("drop_previous_output", False)


class Req:
    def __init__(self, sp):
        self.session_params = sp
        self.token_indices_to_pool = None
        self.multi_item_delimiter_indices = None
        self.mm_inputs = None


class LastReq:
    def __init__(self, n=10, unpadded_len=None):
        self.origin_input_ids = array("q", range(n))
        self.origin_input_ids_unpadded = (
            self.origin_input_ids if unpadded_len is None else array("q", range(unpadded_len))
        )
        self.output_ids = array("q", [99])
        self.full_untruncated_fill_ids = None
        self.multimodal_inputs = None


class Tree:
    def __init__(self, doc_reuse=None):
        self.uocr_doc_reuse = doc_reuse


class Session:
    def __init__(self, last=None, doc_reuse=None, streaming=True, eviction_state=None):
        self.streaming = streaming
        self.eviction_state = eviction_state
        self._tree_cache = Tree(doc_reuse)
        self.uocr_doc_reuse = doc_reuse
        self.turns = {"r1": last or LastReq()}
        self._inflight = False
        self.committed_origin_len = 10
        self.committed_unpadded_len = 10
        self.committed_fill_len = 0
        self._turn_outputs = {"r1": (1, 2)}

    def _visible_output_ids(self, last):
        return array("q")


class NewReq:
    def __init__(self, session):
        self.session = session


def make_orig(observed):
    def orig(session, req, *args, **kwargs):
        observed.append({"offset": req.session_params.offset})
        return NewReq(session)
    return orig


def main():
    install_fake_sglang()
    checks = []

    def check(name, cond):
        checks.append((name, bool(cond)))
        if not cond:
            raise AssertionError(name)

    # happy path, including temporary truncation/restore + rewrite cap
    s = Session()
    sp = SP(offset=8)
    req = Req(sp)
    seen = []
    new = ext._angs_create_req(make_orig(seen), s, req)
    check("happy_offset_zero_during_core", seen == [{"offset": 0}])
    check("happy_offset_restored", sp.offset == 8)
    check("happy_cap_tagged", getattr(new, "_ags_rewrite_cap", None) == 8)
    check("happy_arrays_restored", len(s.turns["r1"].origin_input_ids) == 10)
    check("happy_output_restored", list(s.turns["r1"].output_ids) == [99])

    # rid=None allowed for single streaming turn
    s = Session()
    sp = SP(offset=5, rid=None)
    new = ext._angs_create_req(make_orig([]), s, Req(sp))
    check("rid_none_allowed", getattr(new, "_ags_rewrite_cap", None) == 5)

    # exception restores state
    s = Session()
    sp = SP(offset=8)
    req = Req(sp)
    def boom(*a, **k):
        raise RuntimeError("boom")
    try:
        ext._angs_create_req(boom, s, req)
        raise AssertionError("expected boom")
    except RuntimeError:
        pass
    check("exception_offset_restored", sp.offset == 8)
    check("exception_array_restored", len(s.turns["r1"].origin_input_ids) == 10)

    # share_history is now forwarded: the temporarily truncated turn publishes
    # history through the same validated core path (remote combined gate covers it).
    s = Session()
    sp = SP(offset=8, share_history=True)
    seen = []
    new = ext._angs_create_req(make_orig(seen), s, Req(sp))
    check("share_history_accepted", seen == [{"offset": 0}] and getattr(new, "_ags_rewrite_cap", None) == 8)

    # unsupported guard fallbacks (original called unchanged, no cap)
    cases = []
    s = Session(doc_reuse=object()); sp = SP(offset=8); cases.append(("uocr_doc_reuse", s, Req(sp)))
    s = Session(); sp = SP(offset=8, rid="bad"); cases.append(("bad_rid", s, Req(sp)))
    s = Session(); sp = SP(offset=8, replace=True); cases.append(("replace", s, Req(sp)))
    s = Session(); sp = SP(offset=8, drop_previous_output=True); cases.append(("drop_output", s, Req(sp)))
    s = Session(last=LastReq(n=10, unpadded_len=9)); sp = SP(offset=8); cases.append(("padded_mismatch", s, Req(sp)))
    s = Session(); sp = SP(offset=99); cases.append(("offset_beyond_committed", s, Req(sp)))
    s = Session(); sp = SP(offset=8); r = Req(sp); r.mm_inputs = object(); cases.append(("mm_inputs", s, r))
    s = Session(eviction_state=object()); sp = SP(offset=8); cases.append(("eviction", s, Req(sp)))
    for name, sess, rq in cases:
        seen = []
        n = ext._angs_create_req(make_orig(seen), sess, rq)
        check(f"fallback_{name}", seen == [{"offset": rq.session_params.offset}] and not getattr(n, "_ags_rewrite_cap", 0))

    # try_match_prefix caps via RadixKey.limit; refuses doc reuse / bigram
    s = Session()
    req = Req(SP())
    req._ags_rewrite_cap = 6
    key = FakeRadixKey(array("q", range(12)))
    captured = {}
    def orig_match(session, params):
        captured["key"] = params.key
        return ("match", len(params.key), getattr(params.key, "limit", None))
    res = ext._angs_try_match_prefix(orig_match, s, Params(key=key, req=req))
    check("cap_limit_6", captured.get("key").limit == 6 and res == ("match", 6, 6))
    check("cap_original_key_untouched", key.limit is None)
    s2 = Session(doc_reuse=object())
    res2 = ext._angs_try_match_prefix(orig_match, s2, Params(key=key, req=req))
    check("cap_refuses_uocr", res2 is None)
    bigram = FakeRadixKey(array("q", range(12)), is_bigram=True)
    res3 = ext._angs_try_match_prefix(orig_match, s, Params(key=bigram, req=req))
    check("cap_refuses_bigram", res3 is None)
    # cap >= len leaves key unchanged
    req._ags_rewrite_cap = 99
    res4 = ext._angs_try_match_prefix(orig_match, s, Params(key=key, req=req))
    check("cap_large_keeps_key", captured.get("key") is key and res4[0] == "match")

    rep = ext.snapshot_report()
    check("snapshot_report_graceful_off_snapshot",
          rep.get("ok") is False and bool(rep.get("error") or rep.get("missing")))

    for name, ok in checks:
        print(("PASS " if ok else "FAIL ") + name)
    failed = sum(1 for _, ok in checks if not ok)
    print(f"{len(checks)} plugin checks done, failed={failed}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
