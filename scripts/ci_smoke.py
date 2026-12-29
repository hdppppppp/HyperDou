"""HTTP correctness and latency report; runs on the CI host using only stdlib."""

import argparse
import json
import math
import os
import platform
import random
import statistics
import time
import urllib.error
import urllib.request
from pathlib import Path

FULL_DECK = [r for r in range(3, 15) for _ in range(4)] + [17] * 4 + [20, 30]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--out", default="performance.json")
    args = parser.parse_args()
    key = os.getenv("AI_API_KEY", "")

    def call(path, data=None, *, authenticated=True, expected=200):
        headers = {"Content-Type": "application/json"}
        if key and authenticated:
            headers["Authorization"] = "Bearer " + key
        raw = None if data is None else json.dumps(data).encode()
        request = urllib.request.Request(args.url + path, raw, headers)
        try:
            with urllib.request.urlopen(request, timeout=15) as response:
                status, payload = response.status, json.load(response)
        except urllib.error.HTTPError as error:
            status, payload = error.code, json.load(error)
        if status != expected:
            raise AssertionError(f"{path}: expected {expected}, got {status}: {payload}")
        return payload

    schema = call("/openapi.json")
    assert "/v1/decide" in schema["paths"]
    assert "Deal" in schema["components"]["schemas"]
    call("/v1/decide", {}, expected=422)
    call("/v1/decide", {"padding": "x" * 65536}, expected=413)
    if key:
        call("/v1/decide", {}, authenticated=False, expected=401)
    latencies = []
    first_latencies = []
    replay_latencies = []
    games = []
    for mode in ("pure", "bid123", "full"):
        for seed in (2026, 2027):
            deck = list(FULL_DECK)
            random.Random(seed).shuffle(deck)
            state = {
                "request_id": f"smoke-{mode}-{seed}", "state_version": 0, "seat": 0, "mode": mode,
                "deal": {"first": deck[:17], "second": deck[17:34],
                         "third": deck[34:51], "bottom": deck[51:]},
                "history": [],
            }
            for turn in range(256):
                state["state_version"] = turn
                started = time.perf_counter()
                answer = call("/v1/decide", state)
                elapsed = (time.perf_counter() - started) * 1000
                latencies.append(elapsed)
                if turn == 0:
                    first_latencies.append(elapsed)
                    repeated = call("/v1/decide", state)
                    assert repeated["action"] == answer["action"], "retry changed action"
                else:
                    replay_latencies.append(answer["timing"]["replay_ms"])
                assert answer["state_version"] == turn and answer["request_id"] == state["request_id"]
                state["history"].append({"seat": state["seat"], "action": answer["action"]})
                if answer["done"]:
                    games.append({"mode": mode, "seed": seed, "turns": turn + 1})
                    break
                state["seat"] = answer["next_seat"]
            else:
                raise AssertionError("game did not terminate")
    latencies.sort()

    def percentile(p):
        return round(latencies[max(0, math.ceil(len(latencies) * p) - 1)], 3)

    cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), platform.processor())
    result = {
        "scope": "Sequential HTTP self-play, includes history replay and loopback HTTP; not concurrency capacity or strength evaluation",
        "container_limits": {"cpus": 2, "memory_bytes": 2147483648, "swap_bytes": 0},
        "host_cpu": cpu, "games": games, "requests_measured": len(latencies),
        "latency_ms": {"mean": round(statistics.mean(latencies), 3), "p50": percentile(.50),
                       "p95": percentile(.95), "p99": percentile(.99), "max": round(max(latencies), 3)},
        "first_turn_mean_ms": round(statistics.mean(first_latencies), 3),
        "history_replay_mean_ms": round(statistics.mean(replay_latencies), 3),
        "service_health_after_test": call("/healthz"),
    }
    Path(args.out).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
