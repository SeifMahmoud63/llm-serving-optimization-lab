# 🚀 High-Throughput LLM Serving & Optimization Lab
> **Real-world benchmarks, memory bottlenecks, and optimization breakthroughs on cloud GPUs with vLLM.**

[![Engine](https://img.shields.io/badge/Engine-vLLM%20v1-blue.svg)](https://github.com/vllm-project/vllm)
[![Target Model](https://img.shields.io/badge/Target-Qwen3--8B--AWQ-green.svg)](https://huggingface.co/Qwen/Qwen3-8B-AWQ)
[![Draft Model](https://img.shields.io/badge/Draft-Qwen2.5--0.5B-orange.svg)](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
[![Hardware](https://img.shields.io/badge/GPU-NVIDIA%20Tesla%20T4%20(15GB)-76B900.svg)](https://www.nvidia.com)

---

## ⚡ The Big Breakthroughs (TL;DR)

What happens when you push an 8B model to its physical limits on a budget cloud GPU? Here are the numbers from our live tests:

* ⚡ **95.9% Faster First Token:** TTFT dropped from **23.5s** down to **0.95s** using **Automatic Prefix Caching**.
* 🚀 **+33.8% Pure Generation Speed:** Decoding jumped from **37.5 to 50.1 tokens/sec** per user using **Speculative Decoding**.
* 👥 **7x More Concurrent Users:** Server capacity expanded from **19 to 143+ simultaneous users** on the exact same 15GB GPU.
* 📈 **5.8x Higher System Throughput:** Batching scaled throughput from **28.5 to 165.0 tokens/sec** with minimal latency cost.
* 🛡️ **Tamed Latency Spikes:** Chunked prefill cut the worst-case streaming pause from **192.5ms to 160.8ms**.

---

## 🔍 The Core Challenge

Running an LLM is a game of two opposing bottlenecks:

1. **The Prefill Phase (Reading the prompt):** Compute-bound. The GPU crunches massive matrix multiplications (GEMM) across all prompt tokens at once.
2. **The Decode Phase (Generating tokens):** Memory-bandwidth-bound. The GPU must read all **5.7 GB of model weights from VRAM** just to generate **a single token**.

This project investigates how modern serving techniques (Continuous Batching, Chunking, Speculation, and Radix Caching) bridge this gap.



---

## 🔬 The 5 Experiments

### 1. Batching & Concurrency (1 vs. 8 Users)
> **Question:** What happens to user latency when 8 people use the model at the exact same moment?

| Metric | Single User (C = 1) | 8 Users (C = 8) | What Changed? |
| :--- | :--- | :--- | :--- |
| **System Throughput** | 28.5 tok/s | **165.0 tok/s** | **+480% (5.8x jump)** |
| **Time Per Token (TPOT)**| **26.7 ms** | 40.1 ms | Only +13.4 ms latency penalty |
| **GPU Compute Efficiency (MFU)**| 0.94% | **4.10%** | **4.3x more active compute** |
| **Memory Bandwidth (MBU)** | **66.7%** | 44.4% | DRAM bus fully utilized |

* **The Takeaway:** Autoregressive decode for 1 user leaves the GPU Tensor Cores **99% idle**. Batching allows the GPU to reuse weight reads across multiple users, multiplying total throughput by nearly 6x!

---

### 2. Chunked Prefill: Taming Tail Spikes
> **Question:** When a new user sends a long document, why does everyone else's stream freeze?

Incoming long prompts normally seize the entire GPU to run prefill, starving existing streams. We divided incoming prompts into chunks (`max_num_batched_tokens`).

| Strategy | Worst-Case ITL Spike | Tail Latency (P95) | System Throughput |
| :--- | :--- | :--- | :--- |
| **Default (Unchunked Prefill)**| **192.5 ms spike** | 44.6 ms | 165.0 tok/s |
| **Chunk Budget = 512** | 454.8 ms (Too small!) | 52.1 ms | 130.2 tok/s |
| **Chunk Budget = 2,048** | **160.8 ms (-16.4%)** | 48.3 ms | 134.3 tok/s |

* **The Takeaway:** Chunk budgets must not be set too small (512 caused kernel overhead on Turing GPUs). A balanced **2,048-token chunk** smoothed out the stream and reduced worst-case pauses by **16.4%**.

---

### 3. VRAM Saturation & Live Preemption
> **Question:** What actually happens when memory runs out under 24 concurrent users?

We flooded the GPU with 24 concurrent requests (~2,030 tokens each). Total demand was **48,720 tokens**, but physical KV cache capacity was capped at **39,424 tokens** (6.02 GB).

| Measurement | Observed Result | Why It Matters |
| :--- | :--- | :--- |
| **Active Running Requests** | **19 users max** | Exact saturation point: 19 * 2,030 = 38,570 tokens |
| **Queued Requests** | 20 users waiting | Held in host memory queue |
| **Total Preemptions** | **1 Eviction observed** | vLLM dumped a running request to avoid OOM crash |
| **Normal Request Time** | **67.1 seconds** | Completed smoothly without eviction |
| **Evicted Victim Request Time**| **93.2 seconds (+38.9%)** | Paid a heavy 26-second penalty to recompute evicted tokens |

* **The Takeaway:** When KV Cache runs out, vLLM saves the server from crashing by evicting requests. But the evicted victim suffers a **massive 39% latency penalty** because its tokens must be recomputed from scratch.

---

### 4. Speculative Decoding: Speeding Up the Target Model
> **Question:** Can a tiny 0.5B model make an 8B model generate text 30% faster?

We paired `Qwen3-8B-AWQ` with `Qwen2.5-0.5B-Instruct` (drafting 3 tokens ahead). Both were compiled with `torch.compile` and unified CUDA graphs.

| Metric | Without Speculation | With Speculative Decoding | Improvement |
| :--- | :--- | :--- | :--- |
| **Per-Token Latency (TPOT)**| 26.69 ms | **20.08 ms** | **24.8% faster per token** |
| **Generation Speed** | 37.47 tok/s | **50.14 tok/s** | **+33.8% tokens per second** |
| **Peak Throughput (8 Users)** | 164.97 tok/s | **180.97 tok/s** | **+9.7% overall system peak** |
| **Draft Acceptance Rate** | N/A | **45.8% (88 / 192 tokens)** | ~2.34 tokens produced per step |

* **The Takeaway:** The draft model is so small that it guesses 3 tokens in milliseconds. The 8B target model reads its weights once and verifies all 3 tokens simultaneously. Because **45.8% of guesses were correct**, decode speed jumped from **37.5 to 50.1 tokens/sec**!

---

### 5. Automatic Prefix Caching
> **Question:** If 100 users share the same prompt or document, do we need to recompute it 100 times?

We sent a ~2,250-token shared document twice: first as a fresh prompt (Cache Miss), then with a new question (Cache Hit).

| Test Phase | Time to First Token (TTFT) | Evaluated Prompt Tokens | Cache Status |
| :--- | :--- | :--- | :--- |
| **First Request (Cold)** | **23,523 ms (23.5s)** | 2,250 tokens | Cache MISS (Calculated from scratch) |
| **Second Request (Warm)** | **956 ms (0.95s)** | **~10 tokens** | **Cache HIT (95.9% faster!)** |
| **Server Concurrency Limit** | **19 users** | **143+ users** | **+630% capacity expansion** |

* **The Golden Discovery:** In Prefix Caching, tokens must match from **Token 0 (the very beginning)**. If you place a unique user ID at the start (`Doc 1: ...`), caching breaks completely! Always put static system instructions at the **top**, and dynamic questions at the **bottom**.

---

## 💡 The 5 Golden Rules of LLM Serving

1. **Decoding is Memory-Bound:** Single-user speed depends on memory bandwidth (GB/s), not TFLOPS. Use AWQ or GPTQ quantization to shrink weights and speed up transfers.
2. **Batching Multiplies Compute Efficiency:** Increasing concurrency from 1 to 8 boosted GPU compute efficiency (MFU) by 4.3x with barely noticeable latency difference.
3. **Chunked Prefill Protects Tail Latency:** Never allow unchunked prefill in multi-user production. A 2,048 chunk budget keeps streaming silky smooth.
4. **Speculative Decoding is for Low-to-Medium Concurrency:** Speculation delivers huge gains for single users (+34% speedup). In heavy traffic (32+ users), standard batching naturally saturates the GPU.
5. **Architect Prompts for the Prefix Cache:** Place fixed system prompts, background documents, and rules at the **very start** of the prompt. Keep user inputs, timestamps, and questions at the **end**.

---

## 📁 Repository Structure

* `docker-compose.yml`: Production container setup (vLLM v1 Engine + Cloudflare Tunnel).
* `benchmark_metrics.py`: High-precision streaming profiler for TTFT, TPOT, ITL, and throughput.
* `preemption_benchmark.py`: Stress-testing tool that monitors VRAM saturation and evictions via Prometheus.
* `prefix_cache_benchmark.py`: Automated harness verifying cache hits, TTFT drops, and token reuse.
* `README.md`: Complete empirical benchmark report and systems analysis.

---

## 🛠️ Stack & Infrastructure
* **Target Model:** Qwen/Qwen3-8B-AWQ (8.2B params, 4-bit)
* **Draft Model:** Qwen/Qwen2.5-0.5B-Instruct (490M params, FP16)
* **GPU Hardware:** NVIDIA Tesla T4 (15GB GDDR6, 320 GB/s, 65 TFLOPS)
* **Serving Framework:** vLLM v1 Engine (PagedAttention, Radix Caching, PyTorch Inductor)
* **Deployment:** Docker, Docker Compose, Cloudflare Quick Tunnel
