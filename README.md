# Epistemic Wire Protocol (EWP)

[![SSRN Preprint](https://img.shields.io/badge/SSRN-7832538-blue)](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7832538) [![ORCID](https://img.shields.io/badge/ORCID-0009--0000--0805--3631-A6CE39)](https://orcid.org/0009-0000-0805-3631) [![Standard: C11](https://img.shields.io/badge/C-C11-00599C?logo=c&logoColor=white)](#scope--future-work) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## What Is This Project? (In Plain Terms)

Most AI applications—multi-agent systems, Retrieval-Augmented Generation (RAG), and streaming inference—still send traffic over **HTTP/REST, JSON, and text/SSE**. Those formats were built for standard CRUD web requests, not low-latency token streams where routing, cache freshness, and model confidence matter on every frame.

**Epistemic Wire Protocol (EWP)** is a compact **64-byte binary header** (aligned to a single 64-byte CPU L1 cache line) designed to run over **QUIC or binary WebSockets (Opcode `0x2`)** with **Protocol Buffers** payloads. Instead of forcing edge proxies to parse JSON or query a vector store before acting on a request, EWP carries key signals directly in the header:

1. **Zero-Parse Semantic Routing (`128-bit SimHash + SIMD`):** Evaluates a 128-bit semantic sketch using fast CPU instructions (`XOR` + `POPCNT`) without decoding JSON payloads.
2. **Causal Cache Invalidation (`64-bit state_epoch`):** Ties cached entries to a monotonic `state_epoch` counter so mutations invalidate stale responses atomically instead of relying solely on blind TTL timers.
3. **Mid-Stream Entropy Handoff (`CTRL_ESCALATE`):** Tracks sliding-window token-logit Shannon entropy on a fast edge model and signals a handoff to a stronger model mid-stream when uncertainty crosses threshold `theta`.
4. **Latency Budget & Integrity (`budget_us` + 128-bit MAC):** Carries a per-frame latency budget protected by a keyed 128-bit MAC so proxies can enforce deadlines and guard frame integrity.

---

## Architecture Overview

```text
+-------------------------------------------------------------------------+
| Client / Agent / Edge Gateway                                           |
|  - Builds 64-byte L1-aligned EWP header + Protobuf payload              |
|  - Sets 128-bit SimHash, state_epoch, budget_us, and 128-bit MAC        |
+------------------------------------+------------------------------------+
                                     | QUIC / Binary WebSocket (0x2)
                                     v
+-------------------------------------------------------------------------+
| EWP Edge Router / Proxy (C11 Reference Engine)                          |
|  +---------------------------+      +---------------------------------+ |
|  | 1. Frame & MAC Check      | ---> | 2. Semantic Cache & Epoch Check | |
|  |    (~0.031 us p50)        |      |    XOR+POPCNT + state_epoch     | |
|  +---------------------------+      +----------------+----------------+ |
|                                                      |                  |
|                 Cache Hit?                           | Cache Miss       |
|                 +-- Yes --> Return cached response   v                  |
|                 +-- No  --> Route request & track budget_us             |
+------------------------------------------------------+------------------+
                                                       |
                         +-----------------------------+-----------------------------+
                         |                                                           |
                         v                                                           v
          +------------------------------+                              +------------------------------+
          | Fast Edge SLM (Streaming)    |                              | Frontier / Heavy Model       |
          | Monitors token entropy H(x)  | --- H(x) > theta ----------> | Takes over via CTRL_ESCALATE |
          +------------------------------+     (Mid-Stream Handoff)     +------------------------------+
```

---

## Benchmark Highlights

* **Frame integrity check:** `0.031 us` (`p50`) in the reference engine.
* **10,000-entry semantic cache scan:** `4.86 us` (`p50`) / `6.79 us` (`p99`)—`291x` faster than in-memory JSON + dense-768 cosine lookup in the benchmark suite.
* **Stale cache protection:** `0.00%` stale hits across `10,000` requests and `200` mutations (vs. `46.98%` under a `300s` TTL baseline).
* **Mixed-difficulty streaming cost:** `69.5%` blended token cost reduction across evaluated workloads.
* **Adversarial testing:** Passes `8/8` STRIDE test classes with zero cross-tenant leaks across `10,000` fuzzing requests.

---

## Scope & Future Work

This repository and working paper focus on the core 64-byte wire format, SIMD/SimHash semantic matching, `state_epoch` cache invalidation, entropy-based `CTRL_ESCALATE` handoff, `budget_us` propagation with 128-bit MAC verification, and reference benchmarks. Broader multi-region deployments, additional transport bindings, and production hardening remain active areas for future work.

---

## Author & Preprint

* **Author:** Roger Costa de Oliveira (Independent Researcher)
* **ORCID:** `0009-0000-0805-3631`
* **SSRN Preprint:** Abstract ID `7832538` — <https://papers.ssrn.com/sol3/papers.cfm?abstract_id=7832538>

> Independent systems engineering work. All designs, benchmarks, and opinions are solely the author's own and do not represent any employer.