import json
import os
import time
import urllib.request
import statistics
import concurrent.futures

# Configuration
URL = os.environ.get("VLLM_URL", "https://assessments-receptor-sitting-viewer.trycloudflare.com/v1/chat/completions")
# If using SSH tunnel (localhost:8000), you can change URL to: "http://localhost:8000/v1/chat/completions"
KEY = os.environ.get("VLLM_API_KEY", "sk-seif-secret-123")
MODEL = os.environ.get("MODEL_NAME", "Qwen/Qwen3-8B-AWQ")

def run_single_request(req_id: int, prompt_tokens_padding: int = 100, max_tokens: int = 150):
    """
    Sends a streaming request and records fine-grained timestamps for every token.
    """
    # Create prompt with controlled length to simulate context
    context = "Artificial intelligence and machine learning are revolutionizing computation. " * prompt_tokens_padding
    prompt = f"{context}\n\nTask: Explain the difference between memory bandwidth and compute latency in simple terms."

    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": True,
        "temperature": 0.0,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False}
    }

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {KEY}"
    }

    req = urllib.request.Request(URL, data=json.dumps(body).encode("utf-8"), headers=headers)

    t_start = time.perf_counter()
    token_timestamps = []
    generated_text = []

    completion_tokens = None

    try:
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
                        completion_tokens = data_json["usage"].get("completion_tokens")
                    choices = data_json.get("choices", [])
                    if choices:
                        delta = choices[0].get("delta", {})
                        content = delta.get("content", "")
                        if content:
                            token_timestamps.append(time.perf_counter())
                            generated_text.append(content)

        t_end = time.perf_counter()

        if len(token_timestamps) < 2:
            return {"error": "Too few tokens generated to calculate metrics"}

        # 1. TTFT: Time To First Token
        ttft_ms = (token_timestamps[0] - t_start) * 1000

        # 2. Total Output Tokens and Decode Duration
        num_tokens = completion_tokens if completion_tokens is not None else len(token_timestamps)
        num_steps = len(token_timestamps)
        decode_duration_s = max(token_timestamps[-1] - token_timestamps[0], 0.0001)

        # 3. TPOT: Real Time Per Output Token
        tpot_ms = (decode_duration_s / max(num_tokens - 1, 1)) * 1000

        # 4. ITL: Inter-Step Latency (time per engine step / speculation round)
        itls_ms = [(token_timestamps[i] - token_timestamps[i-1]) * 1000 for i in range(1, len(token_timestamps))]

        total_time_s = t_end - t_start
        tokens_per_sec = num_tokens / total_time_s
        decode_tokens_per_sec = num_tokens / decode_duration_s

        return {
            "req_id": req_id,
            "ttft_ms": ttft_ms,
            "tpot_ms": tpot_ms,
            "itl_p50_ms": statistics.median(itls_ms),
            "itl_p95_ms": sorted(itls_ms)[int(len(itls_ms) * 0.95)],
            "itl_max_ms": max(itls_ms),
            "num_tokens": num_tokens,
            "num_steps": num_steps,
            "total_time_s": total_time_s,
            "tokens_per_sec": tokens_per_sec,
            "decode_tok_per_sec": decode_tokens_per_sec
        }

    except Exception as e:
        return {"req_id": req_id, "error": str(e)}

def run_benchmark(concurrency: int = 1, prompt_padding: int = 50, max_tokens: int = 150):
    print(f"\n==================================================================")
    print(f"🚀 Starting Benchmark: Concurrency = {concurrency} | Max Tokens = {max_tokens}")
    print(f"Target URL: {URL}")
    print(f"Model: {MODEL}")
    print(f"==================================================================")

    start_bench = time.perf_counter()
    results = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = [executor.submit(run_single_request, i, prompt_padding, max_tokens) for i in range(concurrency)]
        for future in concurrent.futures.as_completed(futures):
            results.append(future.result())

    total_bench_time = time.perf_counter() - start_bench

    valid_results = [r for r in results if "error" not in r]
    errors = [r for r in results if "error" in r]

    if not valid_results:
        print(f"❌ All requests failed! Errors: {errors}")
        return

    print("\n📊 --- Individual Results ---")
    print(f"{'Req ID':<8} | {'TTFT (ms)':<10} | {'TPOT (ms)':<10} | {'P50 ITL (ms)':<12} | {'Decode tok/s':<12} | {'Total Tok':<10}")
    print("-" * 80)
    for r in valid_results:
        print(f"{r['req_id']:<8} | {r['ttft_ms']:<10.1f} | {r['tpot_ms']:<10.1f} | {r['itl_p50_ms']:<12.1f} | {r['decode_tok_per_sec']:<12.1f} | {r['num_tokens']:<10}")

    print("\n🏆 --- Aggregate Metrics (Averages) ---")
    avg_ttft = statistics.mean([r["ttft_ms"] for r in valid_results])
    avg_tpot = statistics.mean([r["tpot_ms"] for r in valid_results])
    avg_decode_speed = statistics.mean([r["decode_tok_per_sec"] for r in valid_results])
    p95_itl = statistics.mean([r["itl_p95_ms"] for r in valid_results])
    max_itl = max([r["itl_max_ms"] for r in valid_results])
    total_tokens = sum([r["num_tokens"] for r in valid_results])
    overall_throughput = total_tokens / total_bench_time

    print(f"🔹 Average TTFT (Time to First Token) : {avg_ttft:.2f} ms")
    print(f"🔹 Real TPOT (Time Per Output Token)  : {avg_tpot:.2f} ms")
    print(f"🔹 Pure Decode Generation Speed       : {avg_decode_speed:.2f} tokens/sec")
    print(f"🔹 Average P95 ITL (Tail Latency)     : {p95_itl:.2f} ms")
    print(f"🔹 Maximum Observed ITL (Worst Spike) : {max_itl:.2f} ms")
    print(f"🔹 Total Tokens Generated             : {total_tokens}")
    print(f"🔹 Overall System Throughput          : {overall_throughput:.2f} tokens/sec")
    print(f"🔹 Total Test Duration                : {total_bench_time:.2f} s")
    if errors:
        print(f"⚠️  Errors encountered: {len(errors)}")
    print(f"==================================================================\n")

if __name__ == "__main__":
    import sys
    concurrency_arg = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    run_benchmark(concurrency=concurrency_arg)
