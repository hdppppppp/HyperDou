"""Closed-loop saturation and paced one-human/two-bot table simulations."""
from __future__ import annotations

import argparse
import concurrent.futures
import http.client
import json
import math
import statistics
import threading
import time
from collections import Counter
from pathlib import Path


def request(path, body=None, connection=None):
    own = connection is None
    connection = connection or http.client.HTTPConnection("127.0.0.1", 8000, timeout=120)
    try:
        connection.request("GET" if body is None else "POST", path,
                           None if body is None else json.dumps(body), {"Content-Type": "application/json"})
        response = connection.getresponse()
        return response.status, json.loads(response.read())
    finally:
        if own:
            connection.close()


def control(operation, seconds=20):
    code, body = request(f"/control/{operation}?seconds={seconds}", {})
    if code != 200:
        raise RuntimeError((code, body))
    return body


def summary(values):
    if not values:
        return {"count": 0}
    values = sorted(values)
    return {"count": len(values), "mean_ms": round(statistics.mean(values), 3),
            **{f"p{int(q*100)}_ms": round(values[math.ceil(q*len(values))-1], 3) for q in (.50, .95, .99)},
            "max_ms": round(values[-1], 3)}


def stage(clients, seconds, paced=False):
    control("reset")
    # Allocate and warm exactly the tested tables before timing. This memory remains resident.
    for table in range(clients):
        code, _ = request("/v1/step", {"table": table})
        if code != 200:
            raise RuntimeError("table warm-up failed")
    before = request("/healthz")[1]
    barrier = threading.Barrier(clients + 1)
    stop_at = [0.0]

    def client(index):
        samples = []
        connection = http.client.HTTPConnection("127.0.0.1", 8000, timeout=15)
        barrier.wait()
        # Spread table turns over the 6.4-second assumed round, avoiding artificial all-table sync.
        next_due = time.perf_counter() + (index / clients * 6.4 if paced else 0)
        while time.perf_counter() < stop_at[0]:
            if paced and time.perf_counter() < next_due:
                time.sleep(min(next_due - time.perf_counter(), max(0, stop_at[0] - time.perf_counter())))
                if time.perf_counter() >= stop_at[0]:
                    break
            tick = time.perf_counter()
            code, result = request("/v1/step", {"table": index}, connection)
            elapsed = (time.perf_counter() - tick) * 1000
            if code not in (200, 503):
                raise RuntimeError((code, result))
            if code == 200:
                assert result["seat"] != result["human_seat"], "human unexpectedly ran inference"
                assert result["table"] == index
            samples.append({"code": code, "ms": elapsed, "model_ms": result.get("model_ms"),
                            "human_moves": result.get("human_moves", 0)})
            if paced:
                human_next = result.get("next_seat") == result.get("human_seat")
                next_due = time.perf_counter() + 1.2 + (4.0 if human_next else 0)
        connection.close()
        return samples

    start = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=clients) as executor:
        futures = [executor.submit(client, index) for index in range(clients)]
        stop_at[0] = time.perf_counter() + seconds
        barrier.wait()
        groups = [future.result() for future in futures]
    elapsed = time.perf_counter() - start
    after = request("/healthz")[1]
    states = control("state")
    values = [sample for group in groups for sample in group]
    accepted = [sample for sample in values if sample["code"] == 200]
    cpu_seconds = (after["resources"]["cpu_stat"]["usage_usec"] - before["resources"]["cpu_stat"]["usage_usec"]) / 1e6
    result = {
        "mode": "paced_tables" if paced else "continuous_clients", "clients_or_tables": clients,
        "elapsed_seconds": round(elapsed, 3), "http_statuses": dict(Counter(v["code"] for v in values)),
        "successful_decisions_per_second": round(len(accepted) / elapsed, 2),
        "http_latency": summary([v["ms"] for v in accepted]),
        "model_latency": summary([v["model_ms"] for v in accepted]),
        "cpu_cores_used_mean": round(cpu_seconds / elapsed, 3),
        "container_memory_mib": round(after["resources"]["memory_current"] / 2**20, 2),
        "container_peak_memory_mib": round(after["resources"]["memory_peak"] / 2**20, 2),
        "worker_states": states["results"], "resources_after": after["resources"],
    }
    print(json.dumps(result), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["profile", "extended", "report"], required=True)
    parser.add_argument("--label", default="2w1t")
    parser.add_argument("--out", default="limit-results")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.mode == "profile":
        config = request("/healthz")[1]
        verification = control("verify")
        assert all(v["mismatches"] == 0 for v in verification["results"])
        control("reset")
        before = request("/healthz")[1]
        started = time.perf_counter()
        compute = control("compute", 20)
        elapsed = time.perf_counter() - started
        compute_count = sum(v["count"] for v in compute["results"])
        compute_latencies = [ms for v in compute["results"] for ms in v.pop("latencies_ms")]
        result = {
            "label": args.label, "configuration": config, "verification": verification,
            "compute_saturation": {"successful_decisions_per_second": round(compute_count / elapsed, 2),
                                   "count": compute_count, "elapsed_seconds": round(elapsed, 3),
                                   "complete_step_latency": summary(compute_latencies),
                                   "worker_results": compute["results"],
                                   "resources_before": before["resources"],
                                   "resources_after": compute["resources"]},
            "http_stages": [stage(clients, 10) for clients in (1, 2, 4, 8, 16)],
        }
        (out / f"profile-{args.label}.json").write_text(json.dumps(result, indent=2) + "\n")
    elif args.mode == "extended":
        best = json.loads((out / "best.json").read_text())
        steady = stage(best["clients"], 90)
        paced = []
        # Use actual KV size and a 20% cgroup-memory reserve to avoid claiming impossible table counts.
        control("reset")
        baseline = request("/healthz")[1]["resources"]["memory_current"]
        request("/v1/step", {"table": 0})
        states = control("state")["results"]
        kv_bytes = max(s["table_kv_bytes"] for s in states)
        max_tables = max(1, int((2**31 * .8 - baseline) / max(kv_bytes, 1)))
        skipped = []
        for tables in (10, 25, 50, 100):
            if tables > max_tables:
                skipped.append({"tables": tables, "reason": "estimated KV memory exceeds 80% memory budget"})
                continue
            paced.append(stage(tables, 20, paced=True))
        result = {"label": args.label, "steady_90_seconds": steady, "paced_tables": paced,
                  "paced_assumptions": {"humans_per_table": 1, "bots_per_table": 2,
                                        "human_think_seconds": 4, "bot_display_wait_seconds": 1.2,
                                        "human_proxy": "largest legal shedding move, no neural inference",
                                        "memory_reserve_fraction": .2,
                                        "table_kv_bytes": kv_bytes, "estimated_memory_ceiling_tables": max_tables},
                  "skipped_table_levels": skipped}
        (out / "extended.json").write_text(json.dumps(result, indent=2) + "\n")
    else:
        profiles = [json.loads(path.read_text()) for path in sorted(out.glob("profile-*.json"))]
        if not (out / "best.json").exists():
            candidates = []
            for profile in profiles:
                for sample in profile["http_stages"]:
                    if sample["http_latency"].get("p95_ms", 1e9) <= 250 and not sample["http_statuses"].get("503", 0):
                        candidates.append((sample["successful_decisions_per_second"], profile["label"], sample["clients_or_tables"]))
            if not candidates:
                raise RuntimeError("no tested configuration meets P95 <=250ms")
            qps, label, clients = max(candidates)
            result = {"label": label, "clients": clients, "short_test_qps": qps,
                      "workers": int(label[0]), "threads": int(label[2])}
            (out / "best.json").write_text(json.dumps(result, indent=2) + "\n")
            print(json.dumps(result))
            return
        extended = json.loads((out / "extended.json").read_text())
        best = json.loads((out / "best.json").read_text())
        cpu = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines() if line.startswith("model name"))
        rows = []
        for profile in profiles:
            maximum = max(profile["http_stages"], key=lambda s: s["successful_decisions_per_second"])
            rows.append(f"| {profile['label']} | {profile['compute_saturation']['successful_decisions_per_second']} | {maximum['successful_decisions_per_second']} | {maximum['http_latency']['p95_ms']} | {maximum['container_peak_memory_mib']} |")
        paced_rows = [f"| {s['clients_or_tables']} | {s['successful_decisions_per_second']} | {s['http_latency']['p95_ms']} | {s['container_memory_mib']} | {s['http_statuses']} |" for s in extended["paced_tables"]]
        steady = extended["steady_90_seconds"]
        report = f"""# 2 CPU / 2 GiB 增量推理极限探测

CPU：{cpu}。服务容器限制 2 CPU、2 GiB、禁用 swap；同时限定到 2 个实际允许的逻辑 CPU。
所有进程、每桌状态和模型权重计入同一个容器，客户端在容器外。
基于已发布模型镜像的**测试专用增量状态原型**，不代表旧 Docker 包已经获得这些吞吐。

每桌一个合成人类、两个模型机器人，轮流操作。人类用合法出牌代理，不调用模型。
只跑固定地主出牌，不含叫分、加倍、业务后端、数据库或公网。
增量策略在每个配置、每个进程中与旧版完整历史重放接口逐步核对；动作不一致则测试失败。

| 工作进程/线程 | 内部完整机器人决策/秒 | 最大 HTTP 成功决策/秒 | 此级 P95 ms | 容器峰值 MiB |
| --- | --- | --- | --- | --- |
{chr(10).join(rows)}

每级 HTTP 阶梯测试 10 秒、客户端并发 1/2/4/8/16。内部饱和测试 20 秒。
闭环测试中吞吐峰值并不保证达到业务延迟目标，逐级延迟和 CPU 使用见 profile JSON。

以 P95 ≤250ms 且无 503 的短测中最高吞吐配置为 {best['label']} / {best['clients']} 连续请求客户端。
该配置追加 90 秒测试：**{steady['successful_decisions_per_second']} 次机器人决策/秒**，
P95 **{steady['http_latency']['p95_ms']} ms**，P99 **{steady['http_latency']['p99_ms']} ms**，
状态码 {steady['http_statuses']}，平均 CPU 占用 {steady['cpu_cores_used_mean']} 核，
容器峰值 {steady['container_peak_memory_mib']} MiB。

## 一真人两人机的有节奏多桌测试

假设人类思考 4 秒、每个机器人展示等待 1.2 秒；这些等待由容器外客户端模拟。
每桌两次机器人出牌分开请求，完成一手后才能根据新状态计算下一手；同桌最多一个进行中的决策。
不同牌桌开始时间打散，每级运行 20 秒，因此只是有明确节奏假设的短时探测。

| 桌数 | 实际机器人决策/秒 | P95 ms | 容器内存 MiB | 状态码 |
| --- | --- | --- | --- | --- |
{chr(10).join(paced_rows)}

每桌两个机器人时序 KV 缓存约 {extended['paced_assumptions']['table_kv_bytes']/2**20:.2f} MiB，
尚未触及的桌数可能先受内存而不是计算限制；本次超出预留内存预算的级别跳过，详情见 extended.json。

限制：所有结果是该 Runner CPU 上的短测估计，不能承诺同规格任意云主机的效果；
没有运行长期稳定性测试，也没有为操作系统、游戏后端和数据库预留整机 2 GB 的实际空间。
旧版 HTTP 包仍每次重放历史且忙时拒绝，不能将此原型结果直接写成旧包容量。
"""
        (out / "REPORT.md").write_text(report, encoding="utf-8")
        print(report)


if __name__ == "__main__":
    main()
