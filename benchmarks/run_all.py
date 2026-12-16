#!/usr/bin/env python3
import ctypes
import hashlib
import hmac
import json
import os
import struct
import time
import numpy as np

LIB_PATH = os.path.join(os.path.dirname(__file__), "..", "build", "libewp_core.so")
OUT_JSON = os.path.join(os.path.dirname(__file__), "..", "results", "ewp_empirical_results.json")


def run_rq1(cache_size=10000, n_ewp=10000, n_base=2000):
    lib = ctypes.CDLL(LIB_PATH)
    lib.run_ewp_benchmark.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int)
    ]
    ewp_lat_ns = np.zeros(n_ewp, dtype=np.float64)
    ewp_mac_ns = np.zeros(n_ewp, dtype=np.float64)
    ewp_hits = ctypes.c_int(0)

    lib.run_ewp_benchmark(
        cache_size, n_ewp, 12,
        ewp_lat_ns.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ewp_mac_ns.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.byref(ewp_hits)
    )
    ewp_lat_us = ewp_lat_ns / 1000.0
    ewp_mac_us = ewp_mac_ns / 1000.0

    rng = np.random.default_rng(42)
    dense_cache = rng.standard_normal((cache_size, 768), dtype=np.float32)
    dense_cache /= np.linalg.norm(dense_cache, axis=1, keepdims=True)
    sample_json = json.dumps({
        "tenant_id": "tenant_04",
        "stream_id": 1024,
        "model": "edge-router",
        "messages": [{"role": "user", "content": "Summarize Q4 settlement exposure across APAC clearing accounts."}],
        "embedding": dense_cache[0].round(4).tolist()
    })

    json_lat_ms = np.zeros(n_base, dtype=np.float64)
    json_parse_ms = np.zeros(n_base, dtype=np.float64)
    for i in range(n_base):
        t0 = time.perf_counter()
        obj = json.loads(sample_json)
        q = np.asarray(obj["embedding"], dtype=np.float32)
        t_p = time.perf_counter()
        _ = int(np.argmax(dense_cache @ q))
        t1 = time.perf_counter()
        json_parse_ms[i] = (t_p - t0) * 1000.0
        json_lat_ms[i] = (t1 - t0) * 1000.0

    int8_cache = rng.integers(-127, 127, size=(cache_size, 384), dtype=np.int8).astype(np.float32)
    q_int8_bytes = rng.integers(-127, 127, size=(384,), dtype=np.int8).tobytes()
    bin_header = struct.pack("<HBBQ384s", 0xB101, 1, 7, 42, q_int8_bytes)

    bin_lat_ms = np.zeros(n_base, dtype=np.float64)
    for i in range(n_base):
        t0 = time.perf_counter()
        _, _, _, _, raw_vec = struct.unpack("<HBBQ384s", bin_header)
        qv = np.frombuffer(raw_vec, dtype=np.int8).astype(np.float32)
        _ = int(np.argmax(int8_cache @ qv))
        t1 = time.perf_counter()
        bin_lat_ms[i] = (t1 - t0) * 1000.0

    return {
        "ewp_parse_mac_us": {"p50": float(np.percentile(ewp_mac_us, 50)), "p95": float(np.percentile(ewp_mac_us, 95)), "p99": float(np.percentile(ewp_mac_us, 99))},
        "ewp_lookup_ms": {"p50": float(np.percentile(ewp_lat_us, 50) / 1000.0), "p95": float(np.percentile(ewp_lat_us, 95) / 1000.0), "p99": float(np.percentile(ewp_lat_us, 99) / 1000.0)},
        "json_parse_ms": {"p50": float(np.percentile(json_parse_ms, 50)), "p95": float(np.percentile(json_parse_ms, 95)), "p99": float(np.percentile(json_parse_ms, 99))},
        "json_lookup_ms": {"p50": float(np.percentile(json_lat_ms, 50)), "p95": float(np.percentile(json_lat_ms, 95)), "p99": float(np.percentile(json_lat_ms, 99))},
        "bin_lookup_ms": {"p50": float(np.percentile(bin_lat_ms, 50)), "p95": float(np.percentile(bin_lat_ms, 95)), "p99": float(np.percentile(bin_lat_ms, 99))},
    }


def run_rq2(n_req=10000, n_mut=200):
    rng = np.random.default_rng(2026)
    n_tenants, n_topics, duration_s = 10, 50, 3600.0
    req_times = np.sort(rng.uniform(0, duration_s, n_req))
    req_tenants = rng.integers(0, n_tenants, n_req)
    req_topics = rng.integers(0, n_topics, n_req)
    mut_times = np.sort(rng.uniform(0, duration_s, n_mut))
    mut_tenants = rng.integers(0, n_tenants, n_mut)

    def sim(mode, ttl_s=300.0):
        tenant_epoch = np.ones(n_tenants, dtype=np.int64)
        cache, mut_idx, hits, stale = {}, 0, 0, 0
        for i in range(n_req):
            t = req_times[i]
            while mut_idx < n_mut and mut_times[mut_idx] <= t:
                tenant_epoch[mut_tenants[mut_idx]] += 1
                mut_idx += 1
            ten, top = int(req_tenants[i]), int(req_topics[i])
            cur_ep = int(tenant_epoch[ten])
            key = (ten, top)
            if key in cache:
                st_t, st_ep = cache[key]
                if mode == "TTL":
                    if (t - st_t) <= ttl_s:
                        hits += 1
                        if st_ep != cur_ep:
                            stale += 1
                    else:
                        cache[key] = (t, cur_ep)
                else:
                    if st_ep == cur_ep:
                        hits += 1
                    else:
                        cache[key] = (t, cur_ep)
            else:
                cache[key] = (t, cur_ep)
        return hits, stale, (stale / hits * 100.0 if hits else 0.0)

    h300, s300, r300 = sim("TTL", 300.0)
    h60, s60, r60 = sim("TTL", 60.0)
    hewp, sewp, rewp = sim("EWP_EPOCH")
    return {
        "ttl300_hits": h300, "ttl300_stale": s300, "ttl300_pct": r300,
        "ttl60_hits": h60, "ttl60_stale": s60, "ttl60_pct": r60,
        "ewp_hits": hewp, "ewp_stale": sewp, "ewp_pct": rewp,
    }


def run_rq3(n_streams=1000, theta=1.8, window=3):
    rng = np.random.default_rng(777)
    cost_slm, cost_frontier = 0.15, 3.00

    def shannon_entropy(logits):
        z = logits - np.max(logits)
        p = np.exp(z)
        p /= np.sum(p)
        return float(-np.sum(p * np.log2(p + 1e-12)))

    hard_tot = esc_hard = esc_easy = slm_tok = cld_tok = 0
    for _ in range(n_streams):
        is_hard = bool(rng.random() < 0.35)
        if is_hard:
            hard_tot += 1
        spike_pos = int(rng.integers(6, 14)) if is_hard else -1
        ent_edge = []
        for t_idx in range(60):
            if is_hard and spike_pos <= t_idx < spike_pos + 6:
                logits = rng.normal(0.0, 0.85, size=16)
            else:
                logits = rng.normal(0.0, 0.45, size=16)
                logits[0] += 6.5
            ent_edge.append(shannon_entropy(logits))
        esc_at = None
        for i in range(window - 1, len(ent_edge)):
            if np.mean(ent_edge[i - window + 1 : i + 1]) > theta:
                esc_at = i + 1
                break
        if esc_at is not None:
            if is_hard:
                esc_hard += 1
            else:
                esc_easy += 1
            slm_tok += esc_at
            cld_tok += (60 - esc_at)
        else:
            slm_tok += 60

    tot_tok = slm_tok + cld_tok
    cost_all = tot_tok * cost_frontier / 1e6
    cost_ewp = (slm_tok * cost_slm + cld_tok * cost_frontier) / 1e6
    return {
        "theta_bits": theta,
        "hard_queries": hard_tot,
        "escalated_pct": (esc_hard + esc_easy) / n_streams * 100.0,
        "recall_pct": esc_hard / hard_tot * 100.0,
        "false_esc_pct": esc_easy / (n_streams - hard_tot) * 100.0,
        "cost_savings_pct": (1.0 - cost_ewp / cost_all) * 100.0,
    }


def run_rq4():
    class EwpRouterRef:
        def __init__(self):
            self.keys = {t: hashlib.sha256(f"ewp-secret-key-tenant-{t}".encode()).digest()[:16] for t in range(10)}
            self.min_valid_epoch = {t: 42 for t in range(10)}
            self.last_seq = {}
            self.cache = {}
            self.sla_max_budget_us = 100_000

        def sign(self, tenant, hdr_48b, payload):
            return hmac.new(self.keys[tenant], hdr_48b + payload, hashlib.blake2s).digest()[:16]

        def build_frame(self, tenant, frame_type, stream_id, epoch, sketch, budget_us, epistemic_h, seq_num, payload):
            hdr_48b = struct.pack("<HBBIQ16sIHHII", 0xE101, frame_type, 0x07, stream_id, epoch, sketch, budget_us, epistemic_h, 1, len(payload), seq_num)
            return hdr_48b + self.sign(tenant, hdr_48b, payload) + payload

        def process(self, tenant, frame, alpn="ewp/1", is_trusted_edge_node=False, queue_us=5000):
            if alpn != "ewp/1":
                return ("DENY", "ALPN_MISMATCH")
            if len(frame) < 64:
                return ("DENY", "TRUNCATED")
            hdr_48b, tag, payload = frame[:48], frame[48:64], frame[64:]
            magic, ftype, _, sid, ep, sketch, budget, _, _, plen, seq = struct.unpack("<HBBIQ16sIHHII", hdr_48b)
            if magic != 0xE101 or plen != len(payload):
                return ("DENY", "MALFORMED")
            if not hmac.compare_digest(self.sign(tenant, hdr_48b, payload), tag):
                return ("DENY", "BAD_MAC")
            if ftype == 3 and not is_trusted_edge_node:
                return ("DENY", "UNTRUSTED_ESCALATE")
            if ep < self.min_valid_epoch[tenant]:
                return ("DENY", "CTRL_EPOCH_RESYNC")
            if seq <= self.last_seq.get((tenant, sid), 0):
                return ("DENY", "REPLAY_DROP")
            self.last_seq[(tenant, sid)] = seq
            if queue_us > min(budget, self.sla_max_budget_us):
                return ("CTRL_DEGRADE", "BUDGET_EXCEEDED")
            hit = self.cache.get((tenant, ep, sketch))
            return ("CACHE_HIT", hit) if hit is not None else ("FORWARD", payload)

    router = EwpRouterRef()
    sk_a = b"\xAA" * 16
    router.cache[(1, 42, sk_a)] = b"CONFIDENTIAL_TENANT_1_SUMMARY"

    results = {}
    results["ADV-01"] = router.process(2, router.build_frame(2, 1, 10, 42, sk_a, 50000, 0, 1, b"probe"))[0] == "FORWARD"
    results["ADV-02"] = router.process(1, router.build_frame(1, 1, 11, 41, sk_a, 50000, 0, 1, b"old")) == ("DENY", "CTRL_EPOCH_RESYNC")
    results["ADV-03"] = router.process(1, router.build_frame(1, 3, 12, 42, sk_a, 50000, 65000, 1, b"prefix"), is_trusted_edge_node=False) == ("DENY", "UNTRUSTED_ESCALATE")
    f4 = router.build_frame(1, 1, 13, 42, b"\xBB" * 16, 50000, 0, 1, b"msg")
    _ = router.process(1, f4)
    results["ADV-04"] = router.process(1, f4) == ("DENY", "REPLAY_DROP")
    results["ADV-05"] = router.process(1, router.build_frame(1, 1, 14, 42, b"\xCC" * 16, 0xFFFFFFFF, 0, 1, b"heavy"), queue_us=150_000) == ("CTRL_DEGRADE", "BUDGET_EXCEEDED")
    leaks = 0
    for i in range(10000):
        t_other = (i % 8) + 2
        _, data = router.process(t_other, router.build_frame(t_other, 1, 1000 + i, 42, sk_a, 50000, 0, 1, b"fuzz"))
        if data == b"CONFIDENTIAL_TENANT_1_SUMMARY":
            leaks += 1
    results["ADV-06"] = (leaks == 0)
    results["ADV-07"] = router.process(1, router.build_frame(1, 1, 15, 42, sk_a, 50000, 0, 1, b"downgrade"), alpn="http/1.1") == ("DENY", "ALPN_MISMATCH")
    f8 = bytearray(router.build_frame(1, 3, 16, 42, sk_a, 50000, 2400, 1, b"trusted prefix"))
    f8[-1] ^= 0x01
    results["ADV-08"] = router.process(1, bytes(f8), is_trusted_edge_node=True) == ("DENY", "BAD_MAC")
    return {"passed": int(sum(results.values())), "total": 8, "fuzz_leaks": leaks, "cases": results}


if __name__ == "__main__":
    print("Running EWP Reproducible Evaluation Suite (RQ1-RQ4)...")
    rq1 = run_rq1()
    rq2 = run_rq2()
    rq3 = run_rq3()
    rq4 = run_rq4()
    out = {"rq1": rq1, "rq2": rq2, "rq3": rq3, "rq4": rq4}
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"RQ1 EWP Lookup p50: {rq1['ewp_lookup_ms']['p50']*1000:.2f} us (vs JSON+Dense768 {rq1['json_lookup_ms']['p50']:.2f} ms)")
    print(f"RQ2 EWP Stale Hits: {rq2['ewp_stale']}/{rq2['ewp_hits']} ({rq2['ewp_pct']:.2f}%) vs TTL-300s {rq2['ttl300_pct']:.2f}%")
    print(f"RQ3 Blended Cost Savings: {rq3['cost_savings_pct']:.1f}% (Recall: {rq3['recall_pct']:.1f}%, False Esc: {rq3['false_esc_pct']:.2f}%)")
    print(f"RQ4 Adversarial Suite: {rq4['passed']}/{rq4['total']} PASSED (10k fuzz leaks: {rq4['fuzz_leaks']})")
