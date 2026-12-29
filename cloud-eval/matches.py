"""Paired comparison against the pinned actual backend, entirely in CI."""
from __future__ import annotations

import argparse
import copy
import gzip
import json
import math
import os
import random
import statistics
import subprocess
import time
from pathlib import Path

import torch
from hyperdou.ftt_model import FTTActorV6

from service.engine import CpuEngine, peak_rss_mb
from service.schema import DecisionRequest, FULL_DECK

BASELINE_REVISION = "b7aa584451fa3334634c62a44fbc74e5fd78878a"


def distribution(values):
    if not values:
        return {"count": 0}
    ordered = sorted(values)
    return {"count": len(values), "mean_ms": round(statistics.mean(values), 3),
            **{f"p{int(p * 100)}_ms": round(ordered[math.ceil(p * len(values)) - 1], 3)
               for p in (.50, .95, .99)}, "max_ms": round(max(values), 3)}


def cluster_ci(values):
    mean = statistics.mean(values)
    margin = 1.96 * statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else 1
    return [round(max(0, mean - margin) * 100, 2), round(min(1, mean + margin) * 100, 2)]


class Bridge:
    def __init__(self):
        self.process = subprocess.Popen(["node", "/opt/evaluation/baseline.cjs"],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)

    def call(self, command, **values):
        self.process.stdin.write(json.dumps({"command": command, **values}) + "\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("backend strategy bridge exited unexpectedly")
        response = json.loads(line)
        if not response["ok"]:
            raise ValueError(response["error"])
        return response

    def close(self):
        self.process.terminate()
        self.process.wait(timeout=10)


def deal_for(seed):
    deck = list(FULL_DECK)
    random.Random(seed).shuffle(deck)
    return {"first": sorted(deck[:17]), "second": sorted(deck[17:34]),
            "third": sorted(deck[34:51]), "bottom": sorted(deck[51:])}


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--deals", type=int, default=500)
    parser.add_argument("--mixed-deals", type=int, default=60)
    parser.add_argument("--seed", type=int, default=2026123000)
    parser.add_argument("--out", default="/out")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    engine = CpuEngine(os.environ["MODEL_PATH"])
    bridge = Bridge()
    model_times, rule_times, sync_times = [], [], []
    faults, http_cases = [], []
    paired, mixed, samples = [], [], []
    started = time.perf_counter()
    records = (out / "games.jsonl").open("w", encoding="utf-8")

    def match(seed, model_seats, label):
        deal = deal_for(seed)
        state = bridge.call("reset", deal=deal)
        body = {"request_id": f"{label}-{seed}", "state_version": 0, "seat": 0,
                "mode": "pure", "deal": deal, "history": []}
        player = engine._player(DecisionRequest.model_validate(body)) if model_seats else None
        trace = []
        for turn in range(256):
            seat = state["turn"]
            body["seat"] = seat
            body["state_version"] = turn
            model_turn = seat in model_seats
            try:
                if player and int(player.env.observe()[-1]) != seat:
                    raise ValueError("model/referee acting seat mismatch")
                if model_turn:
                    start = time.perf_counter()
                    action = player.act()
                    elapsed = (time.perf_counter() - start) * 1000
                    model_times.append(elapsed)
                else:
                    answer = bridge.call("choose")
                    action, elapsed = answer["action"], answer["elapsed_ms"]
                    rule_times.append(elapsed)
                if model_turn and len(http_cases) < 60 and seed < args.seed + 8 and turn % 5 == 0:
                    http_cases.append({"request": copy.deepcopy(body), "expected_action": action})
                state = bridge.call("commit", seat=seat, action=action)
                if player and not model_turn:
                    start = time.perf_counter()
                    # Validate backend-generated actions against the upstream legal mask too.
                    for mid in player.env.encode_external_macro(action):
                        if not player.env.observe()[2][mid]:
                            raise ValueError("backend action outside upstream model legal mask")
                        for cache in player.caches_by_seat:
                            FTTActorV6.advance_caches_empty(cache, steps=1)
                        player.env.step_micro(int(mid))
                    sync_times.append((time.perf_counter() - start) * 1000)
                if player and bool(player.env.done) != state["done"]:
                    raise ValueError("model/referee terminal-state mismatch")
            except ValueError as error:
                fault = {"seed": seed, "label": label, "turn": turn, "seat": seat,
                         "model_turn": model_turn, "error": str(error),
                         "action": locals().get("action"), "deal": deal, "history": trace}
                faults.append(fault)
                result = {"seed": seed, "label": label, "model_seats": sorted(model_seats),
                          "winner": None, "forfeit": True, "turns": turn, "error": str(error)}
                records.write(json.dumps(result) + "\n")
                return result
            trace.append({"seat": seat, "action": action, "model": model_turn,
                          "decision_ms": round(elapsed, 3)})
            body["history"].append({"seat": seat, "action": action})
            if state["done"]:
                result = {"seed": seed, "label": label, "model_seats": sorted(model_seats),
                          "winner": state["winner"], "forfeit": False, "turns": turn + 1,
                          "scores": state["scores"]}
                records.write(json.dumps(result) + "\n")
                if seed < args.seed + 3:
                    samples.append({**result, "deal": deal, "history": trace})
                return result
        raise RuntimeError("game exceeded 256 macro-actions")

    try:
        for index in range(args.deals):
            seed = args.seed + index
            as_landlord = match(seed, {0}, "model-landlord")
            as_farmers = match(seed, {1, 2}, "model-farmers")
            ll = not as_landlord["forfeit"] and as_landlord["winner"] == 0
            fm = not as_farmers["forfeit"] and as_farmers["winner"] != 0
            paired.append({"seed": seed, "landlord_win": ll, "farmer_team_win": fm})
            if (index + 1) % 25 == 0:
                wins = sum(int(p["landlord_win"]) + int(p["farmer_team_win"]) for p in paired)
                print(f"paired={index+1}/{args.deals} games={2*(index+1)} wins={wins} "
                      f"faults={len(faults)} elapsed_s={time.perf_counter()-started:.1f}", flush=True)
        for index in range(args.mixed_deals):
            seed = args.seed + 100000 + index
            baseline = match(seed, set(), "rules-only")
            if baseline["forfeit"]:
                raise RuntimeError("rules-only referee game failed")
            for seat in (0, 1, 2):
                candidate = match(seed, {seat}, f"single-model-seat-{seat}")
                wins = lambda winner: winner == 0 if seat == 0 else winner != 0
                mixed.append({"seed": seed, "seat": seat,
                              "baseline_win": wins(baseline["winner"]),
                              "model_win": not candidate["forfeit"] and wins(candidate["winner"]),
                              "forfeit": candidate["forfeit"]})
            if (index + 1) % 20 == 0:
                print(f"mixed_deals={index+1}/{args.mixed_deals} faults={len(faults)}", flush=True)
    finally:
        records.close()
        bridge.close()

    role_wins = [sum(p[k] for p in paired) for k in ("landlord_win", "farmer_team_win")]
    pair_means = [(int(p["landlord_win"]) + int(p["farmer_team_win"])) / 2 for p in paired]
    mixed_roles = {}
    for seat in (0, 1, 2):
        group = [x for x in mixed if x["seat"] == seat]
        if group:
            mixed_roles[str(seat)] = {
                "games": len(group), "model_wins": sum(x["model_win"] for x in group),
                "rules_only_wins": sum(x["baseline_win"] for x in group),
                "gained_wins": sum(x["model_win"] and not x["baseline_win"] for x in group),
                "lost_wins": sum(x["baseline_win"] and not x["model_win"] for x in group),
                "forfeits": sum(x["forfeit"] for x in group),
            }
    cpu = next((line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                if line.startswith("model name")), "unknown")
    result = {
        "protocol": "Same deal twice; Net landlord vs two independent rules farmers, then Net farmers vs rules landlord. No bidding/doubling. Node backend is authoritative referee. Compatibility failures are candidate forfeits.",
        "baseline_repository": "hdppppppp/doudizhu", "baseline_revision": BASELINE_REVISION,
        "candidate_revision": os.getenv("SOURCE_REVISION"), "host_cpu": cpu,
        "resource_limits": {"cpus": 2, "memory_gib": 2, "swap": False, "model_threads": 1},
        "first_seed": args.seed, "paired_deals": args.deals, "paired_games": 2 * args.deals,
        "candidate_team_wins": sum(role_wins),
        "candidate_team_win_percent": round(statistics.mean(pair_means) * 100, 2),
        "paired_deal_cluster_normal_95_ci_percent": cluster_ci(pair_means),
        "landlord_wins": role_wins[0], "farmer_team_wins": role_wins[1],
        "model_decision": distribution(model_times), "rules_decision": distribution(rule_times),
        "public_action_sync": distribution(sync_times), "peak_python_rss_mib": peak_rss_mb(),
        "compatibility_failures": len(faults), "mixed_partner_results_by_seat": mixed_roles,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "limitations": ["Direct incremental model timings exclude HTTP and history reconstruction",
                         "Fixed-landlord test isolates playing skill; app uses a different auction",
                         "Strength relative to this project's rules bot only, not PerfectDou or DouZero",
                         "Short CI run does not establish production concurrency capacity"],
    }
    for name, data in (("strength.json", result), ("pairs.json", paired), ("mixed.json", mixed),
                       ("faults.json", faults), ("sample-games.json", samples), ("http-cases.json", http_cases)):
        (out / name).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
