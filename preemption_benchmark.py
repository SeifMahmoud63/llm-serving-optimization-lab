import json
import os
import time
import urllib.request
import concurrent.futures
import threading

URL = os.environ.get("VLLM_URL", "https://seas-success-temple-slightly.trycloudflare.com/v1/chat/completions")
METRICS_URL = URL.replace("/v1/chat/completions", "/metrics")
KEY = os.environ.get("VLLM_API_KEY", "sk-seif-secret-123")
MODEL = os.environ.get("MODEL_NAME", "Qwen/Qwen3-8B-AWQ")

# Global monitoring state
monitor_running = True
metrics_history = {
    "peak_kv_cache_pct": 0.0,
    "peak_waiting_reqs": 0,
    "peak_running_reqs": 0,
    "total_preemptions": 0
}

def monitor_metrics():
    global monitor_running, metrics_history
    while monitor_running:
        try:
            req = urllib.request.Request(METRICS_URL)
            with urllib.request.urlopen(req, timeout=3) as resp:
                text = resp.read().decode("utf-8")
                for line in text.splitlines():
                    if line.startswith("vllm:gpu_cache_usage_factor"):
                        val = float(line.split()[-1]) * 100
                        if val > metrics_history["peak_kv_cache_pct"]:
                            metrics_history["peak_kv_cache_pct"] = val
                    elif line.startswith("vllm:num_requests_running{"):
                        val = int(float(line.split()[-1]))
                        if val > metrics_history["peak_running_reqs"]:
                            metrics_history["peak_running_reqs"] = val
                    elif line.startswith("vllm:num_requests_waiting{"):
                        val = int(float(line.split()[-1]))
                        if val > metrics_history["peak_waiting_reqs"]:
                            metrics_history["peak_waiting_reqs"] = val
                    elif line.startswith("vllm:num_preemptions_total{"):
                        metrics_history["total_preemptions"] = int(float(line.split()[-1]))
        except Exception:
            pass
        time.sleep(0.5)

def send_request(req_id: int, prompt_tokens: int = 1500, max_tokens: int = 200):
    # Construct a heavy prompt of ~1500 tokens
    text_block = "The history of computing is filled with architectural breakthroughs and memory bottlenecks. "
    padding = text_block * (prompt_tokens // len(text_block.split()))
    prompt = f"Doc {req_id}: {padding}\n\nQuestion: Summarize the key point in 3 bullets."

    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.3,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False}
    }

    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {KEY}"
    }

    req = urllib.request.Request(URL, data=json.dumps(body).encode("utf-8"), headers=headers)
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=300) as response:
            res_data = json.loads(response.read().decode("utf-8"))
            elapsed = time.perf_counter() - t0
            usage = res_data.get("usage", {})
            prompt_toks = usage.get("prompt_tokens", 0)
            comp_toks = usage.get("completion_tokens", 0)
            print(f"✅ User {req_id:<2}: Done in {elapsed:5.1f}s | Prompt: {prompt_toks} tok | Generated: {comp_toks} tok", flush=True)
            return {"req_id": req_id, "time": elapsed, "tokens": comp_toks, "prompt_tokens": prompt_toks}
    except Exception as e:
        elapsed = time.perf_counter() - t0
        print(f"❌ User {req_id:<2}: Failed in {elapsed:5.1f}s | Error: {e}", flush=True)
        return {"req_id": req_id, "error": str(e), "time": elapsed}

def run_stress_test(num_users: int = 24):
    global monitor_running
    print(f"\n==================================================================")
    print(f"🔥 Starting KV Cache Stress Test: Concurrency = {num_users} Users")
    print(f"Each user will send ~1,500 prompt tokens + generate ~200 tokens")
    print(f"Expected Memory Demand: ~{num_users * 1700:,} tokens (Capacity is ~41,000 tokens)")
    print(f"Target URL: {URL}")
    print(f"==================================================================")

    monitor_running = True
    mon_thread = threading.Thread(target=monitor_metrics, daemon=True)
    mon_thread.start()

    t_start = time.perf_counter()
    results = []

    with concurrent.futures.ThreadPoolExecutor(max_workers=num_users) as executor:
        futures = [executor.submit(send_request, i) for i in range(num_users)]
        for f in concurrent.futures.as_completed(futures):
            results.append(f.result())

    total_time = time.perf_counter() - t_start
    monitor_running = False

    valid = [r for r in results if "error" not in r]

    print(f"\n🏆 --- Memory & Saturation Results ---")
    print(f"🔹 Peak KV Cache Usage          : {metrics_history['peak_kv_cache_pct']:.1f}%")
    print(f"🔹 Peak Concurrent Running Reqs : {metrics_history['peak_running_reqs']}")
    print(f"🔹 Peak Queued/Waiting Reqs     : {metrics_history['peak_waiting_reqs']}")
    print(f"🔹 Total Preemptions (Evictions): {metrics_history['total_preemptions']}")
    print(f"🔹 Successful Requests          : {len(valid)} / {num_users}")
    print(f"🔹 Total Elapsed Test Time       : {total_time:.2f} s")
    print(f"==================================================================\n")

if __name__ == "__main__":
    import sys
    users = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    run_stress_test(num_users=users)
