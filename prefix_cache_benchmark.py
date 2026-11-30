import os
import time
import json
import urllib.request

URL = os.environ.get("VLLM_URL", "https://assessments-receptor-sitting-viewer.trycloudflare.com/v1/chat/completions")
KEY = os.environ.get("VLLM_API_KEY", "sk-seif-secret-123")
MODEL = os.environ.get("MODEL_NAME", "Qwen/Qwen3-8B-AWQ")

# Large shared context (~2,200 tokens)
SHARED_SYSTEM_DOCUMENT = """
System Overview: Distributed Systems and High Performance Computing Architecture.
Modern cloud infrastructure relies heavily on distributed consensus algorithms, distributed hash tables,
non-blocking asynchronous input/output, and hardware-accelerated matrix multiplication engines.
In traditional server architectures, memory bandwidth (DRAM/HBM) often acts as the primary bottleneck
for autoregressive token generation, whereas tensor compute capability limits dense matrix prefill operations.
Prefill operations process batches of tokens concurrently using GEMM (General Matrix Multiply), fully saturating
tensor cores with high arithmetic intensity. In contrast, decoding operations compute one token per step per sequence,
rendering execution memory-bandwidth-bound due to repeated weight reads and KV cache lookups.
""" * 45  # Repeats to create ~2,200 tokens of exact identical prefix

def query_prometheus_cache_hits():
    """Reads current prefix cache hits directly from vLLM Prometheus metrics if accessible."""
    metrics_url = URL.replace("/v1/chat/completions", "/metrics")
    try:
        req = urllib.request.Request(metrics_url, headers={"Authorization": f"Bearer {KEY}"})
        with urllib.request.urlopen(req, timeout=5) as res:
            for line in res:
                line_str = line.decode("utf-8")
                if "vllm:prefix_cache_hits_total" in line_str and not line_str.startswith("#"):
                    return float(line_str.split()[-1])
    except Exception:
        return None

def send_request(label: str, question: str):
    full_prompt = f"{SHARED_SYSTEM_DOCUMENT}\n\nUser Question: {question}"

    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": full_prompt}],
        "max_tokens": 50,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False}
    }

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {KEY}"
    }

    req = urllib.request.Request(URL, data=json.dumps(body).encode("utf-8"), headers=headers)

    print(f"\n-------------------------------------------------------------")
    print(f"🚀 Running: {label}")
    print(f"Question: \"{question}\"")
    print(f"Prompt Size: ~2,250 tokens")
    print(f"-------------------------------------------------------------")

    t_start = time.perf_counter()
    first_token_time = None
    chunks_count = 0
    generated_text = []
    completion_tokens = 0
    prompt_tokens = 0

    with urllib.request.urlopen(req, timeout=120) as response:
        for line in response:
            line_str = line.decode("utf-8").strip()
            if not line_str or line_str.startswith(":"):
                continue
            if line_str == "data: [DONE]":
                break
            if line_str.startswith("data: "):
                data_json = json.loads(line_str[6:])
                if "usage" in data_json and data_json["usage"]:
                    completion_tokens = data_json["usage"].get("completion_tokens", 0)
                    prompt_tokens = data_json["usage"].get("prompt_tokens", 0)
                choices = data_json.get("choices", [])
                if choices:
                    delta = choices[0].get("delta", {})
                    content = delta.get("content", "")
                    if content:
                        if first_token_time is None:
                            first_token_time = time.perf_counter()
                        chunks_count += 1
                        generated_text.append(content)

    t_end = time.perf_counter()

    ttft_ms = (first_token_time - t_start) * 1000 if first_token_time else 0
    total_time_s = t_end - t_start

    print(f"🔹 Prompt Tokens Processed   : {prompt_tokens}")
    print(f"🔹 Output Tokens Generated   : {completion_tokens}")
    print(f"🔹 TTFT (Time to First Token): {ttft_ms:.2f} ms")
    print(f"🔹 Total Request Time        : {total_time_s:.2f} s")
    print(f"🔹 Generated Snippet         : {''.join(generated_text)[:80]}...")

    return {
        "label": label,
        "ttft_ms": ttft_ms,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_time_s": total_time_s
    }

def main():
    print("=============================================================")
    print("🧠 Benchmark: Automatic Prefix Caching (Prompt Caching)")
    print(f"Target: {URL}")
    print(f"Model : {MODEL}")
    print("=============================================================")

    # Request 1: Cache MISS (Cold)
    res_cold = send_request("Request 1 [Cold - Cache MISS]", "Explain the primary bottleneck in distributed LLM decoding.")

    # Small pause to allow vLLM to retain the blocks in Radix Tree
    time.sleep(1.0)

    # Request 2: Cache HIT (Warm)
    res_warm = send_request("Request 2 [Warm - Cache HIT (Same Prefix)]", "Summarize how GEMM saturates tensor cores during prefill.")

    print("\n=============================================================")
    print("🏆 --- Prefix Caching Impact Analysis ---")
    print(f"🔹 Request 1 (Cache MISS) TTFT : {res_cold['ttft_ms']:.2f} ms")
    print(f"🔹 Request 2 (Cache HIT)  TTFT : {res_warm['ttft_ms']:.2f} ms")

    if res_cold['ttft_ms'] > 0:
        reduction = ((res_cold['ttft_ms'] - res_warm['ttft_ms']) / res_cold['ttft_ms']) * 100
        print(f"🔹 TTFT Latency Reduction      : {reduction:.1f}% faster!")
    print("=============================================================\n")

if __name__ == "__main__":
    main()
