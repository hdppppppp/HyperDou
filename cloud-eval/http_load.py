"""Test the released HTTP image against reference decisions and overload."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import statistics
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path


def distribution(values):
    if not values:
        return {"count": 0}
    values = sorted(values)
    return {"count": len(values), "mean_ms": round(statistics.mean(values), 3),
            **{f"p{int(p * 100)}_ms": round(values[math.ceil(len(values) * p) - 1], 3)
               for p in (.50, .95, .99)}, "max_ms": round(max(values), 3)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results")
    parser.add_argument("--soak-seconds", type=int, default=60)
    args = parser.parse_args()
    out = Path(args.out)
    cases = json.loads((out / "http-cases.json").read_text())
    if not cases:
        raise RuntimeError("no reference HTTP cases captured")
    headers = {"Content-Type": "application/json", "Authorization": "Bearer " + os.environ["AI_API_KEY"]}

    def health():
        with urllib.request.urlopen("http://127.0.0.1:8000/healthz", timeout=10) as response:
            return json.load(response)

    def run_case(index):
        case = cases[index % len(cases)]
        request = urllib.request.Request("http://127.0.0.1:8000/v1/decide",
                                         json.dumps(case["request"]).encode(), headers)
        start = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=8) as response:
                code, body = response.status, json.load(response)
        except urllib.error.HTTPError as error:
            code, body = error.code, json.load(error)
        elapsed = (time.perf_counter() - start) * 1000
        if code == 200:
            assert body["action"] == case["expected_action"], "stateless replay changed the reference decision"
            assert body["state_version"] == case["request"]["state_version"]
        elif code != 503:
            raise AssertionError(f"unexpected HTTP {code}: {body}")
        return code, elapsed

    before = health()
    reference = [run_case(i) for i in range(len(cases) * 2)]
    assert all(code == 200 for code, _ in reference)
    batches = []
    for concurrency in (1, 2, 4, 8):
        start = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
            values = list(pool.map(run_case, range(96)))
        elapsed = time.perf_counter() - start
        accepted = [ms for code, ms in values if code == 200]
        batches.append({"concurrency": concurrency, "requests": len(values),
                        "http_statuses": dict(Counter(code for code, _ in values)),
                        "accepted_latency": distribution(accepted),
                        "accepted_per_second": round(len(accepted) / elapsed, 2),
                        "elapsed_seconds": round(elapsed, 3)})
    soak_start = time.perf_counter()
    soak = []
    while time.perf_counter() - soak_start < args.soak_seconds:
        soak.append(run_case(len(soak)))
    after = health()
    result = {
        "protocol": "Released unmodified image, 2 CPU/2GiB/no swap. Request histories from actual games. Sequential correctness, back-to-back concurrency bursts, then sequential soak.",
        "reference_cases": len(cases), "reference_checks": len(reference),
        "reference_decision_mismatches": 0,
        "sequential_http_latency": distribution([ms for _, ms in reference]),
        "concurrency_bursts": batches, "soak_seconds": round(time.perf_counter() - soak_start, 2),
        "soak_requests": len(soak), "soak_http_statuses": dict(Counter(code for code, _ in soak)),
        "soak_success_latency": distribution([ms for code, ms in soak if code == 200]),
        "health_before": before, "health_after": after,
        "limitations": ["Client runs on runner host outside container CPU quota",
                         "Concurrency is simultaneous decisions, not active game tables",
                         "503 requests require a retry or rules fallback and are not counted as successful throughput",
                         "60-second soak is not a long-duration stability or leak proof"],
    }
    (out / "http-load.json").write_text(json.dumps(result, indent=2) + "\n")
    strength = json.loads((out / "strength.json").read_text())
    ci = strength["paired_deal_cluster_normal_95_ci_percent"]
    table = "\n".join(f"| {b['concurrency']} | {b['http_statuses'].get(200, 0)} | {b['http_statuses'].get(503, 0)} | {b['accepted_latency'].get('p95_ms', '—')} |" for b in batches)
    report = f"""# HyperDou-Net 云端实测

对手为本项目当前规则机器人，固定源码 `{strength['baseline_revision']}`。
模型为已发布 Docker 包中的 HyperDou-Net v1.0。以下为本次独立云端测试，不引用作者牌力结论。

## 牌力与兼容性

- 固定地主，不测试叫分/抢地主/加倍；每副牌双方交换地主与双农身份。
- {strength['paired_deals']} 副配对牌，{strength['paired_games']} 局，模型胜 {strength['candidate_team_wins']} 局。
- 配对总胜率 **{strength['candidate_team_win_percent']}%**；按副牌聚类的正态近似 95% 区间 {ci[0]}%–{ci[1]}%。
- 模型地主胜 {strength['landlord_wins']}/{strength['paired_deals']}；模型双农胜 {strength['farmer_team_wins']}/{strength['paired_deals']}。
- 兼容性失败 **{strength['compatibility_failures']}** 次，按候选模型弃权计；明细见 faults.json。
- 混合队友各座位结果见 strength.json / mixed.json，不能只用双农都为同模型的结果推断混合队友表现。

## 2 核 2 GiB 性能

CI CPU：{strength['host_cpu']}，单推理线程，禁用 swap。

| 路径 | 均值 ms | P95 ms | P99 ms |
| --- | --- | --- | --- |
| 模型增量完整动作，含观测编码与微动作循环 | {strength['model_decision']['mean_ms']} | {strength['model_decision']['p95_ms']} | {strength['model_decision']['p99_ms']} |
| 现有规则策略本身 | {strength['rules_decision']['mean_ms']} | {strength['rules_decision']['p95_ms']} | {strength['rules_decision']['p99_ms']} |
| 已发布无状态 HTTP，含历史重放 | {result['sequential_http_latency']['mean_ms']} | {result['sequential_http_latency']['p95_ms']} | {result['sequential_http_latency']['p99_ms']} |

HTTP 重放与直接增量动作核对 {len(reference)} 次，动作差异 0。
模型直接运行峰值 Python RSS {strength['peak_python_rss_mib']} MiB。
HTTP 服务峰值 RSS：测试前 {before['peak_rss_mb']} MiB，测试后 {after['peak_rss_mb']} MiB。

## 同时请求与短时连续测试

单进程有意在忙时返回 503，以下测试用于观察过载行为，不代表可容纳牌桌数。

| 同时请求数 | 成功 200 | 忙时 503 | 成功请求 P95 ms |
| --- | --- | --- | --- |
{table}

连续测试 {result['soak_seconds']} 秒、{len(soak)} 次请求，状态码统计 {result['soak_http_statuses']}。
详细吞吐与尾延迟见 http-load.json；没有执行长期稳定性或多桌容量验证。

原始牌谱、每局结果、种子、配对结果和错误全部附带。
本次只验证相对本项目规则机器人的表现，不代表对 PerfectDou / DouZero 或真实玩家的胜率。
"""
    (out / "REPORT.md").write_text(report, encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(report)


if __name__ == "__main__":
    main()
