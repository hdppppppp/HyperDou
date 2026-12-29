"""Benchmark-only incremental game state: one synthetic human, two model bots."""
from __future__ import annotations

import gc
import os
import random
import time

ENGINE = None
TABLES = {}


def initialize(threads):
    global ENGINE
    from service.engine import CpuEngine
    ENGINE = CpuEngine(os.environ["MODEL_PATH"], threads=threads)


def make_table(table_id, round_id=0):
    import doudizhu_rs
    from service.schema import FULL_DECK, DecisionRequest
    deck = list(FULL_DECK)
    random.Random(2026123100 + table_id * 10000 + round_id).shuffle(deck)
    body = {"request_id": "limit-check", "state_version": 0, "seat": 0, "mode": "pure",
            "deal": dict(zip(("first", "second", "third", "bottom"),
                             (deck[:17], deck[17:34], deck[34:51], deck[51:]))), "history": []}
    player = ENGINE._player(DecisionRequest.model_validate(body))
    human = table_id % 3
    # Human never runs a model forward; no temporal cache is needed for that seat.
    player.caches_by_seat[human] = []
    referee = doudizhu_rs.DouDizhuEnv()
    referee.reset_with_cards(deck[:17], deck[17:34], deck[34:51], deck[51:])
    referee.step([3])
    cache_bytes = sum(cache.k.numel() * cache.k.element_size() + cache.v.numel() * cache.v.element_size()
                      for seat_cache in player.caches_by_seat for cache in seat_cache)
    return {"player": player, "referee": referee, "human": human, "round": round_id,
            "version": 0, "cache_bytes": cache_bytes, "body": body}


def state():
    from service.engine import peak_rss_mb
    return {"pid": os.getpid(), "tables": len(TABLES), "peak_rss_mib": peak_rss_mb(),
            "threads": ENGINE.threads,
            "table_kv_bytes": next(iter(TABLES.values()))["cache_bytes"] if TABLES else 0}


def reset():
    TABLES.clear()
    gc.collect()
    return state()


def step(table_id, verify=False):
    import torch
    from service.schema import DecisionRequest
    with torch.inference_mode():
        table = TABLES.get(table_id)
        if table is None or table["player"].env.done:
            table = make_table(table_id, 0 if table is None else table["round"] + 1)
            TABLES[table_id] = table
        player, referee, human = table["player"], table["referee"], table["human"]
        human_moves = 0
        # If the human went out, reset and continue until exactly one bot decision is made.
        while referee.acting_seat == human:
            legal = referee.legal_actions()
            # Deterministic legal proxy, no thinking delay or model call for the human.
            action = max(legal, key=lambda move: (len(move), -sum(move)))
            player.sync_external_action(action)
            referee.step(action)
            table["body"]["history"].append({"seat": human, "action": action})
            table["version"] += 1
            human_moves += 1
            if referee.is_over:
                table = make_table(table_id, table["round"] + 1)
                TABLES[table_id] = table
                player, referee, human = table["player"], table["referee"], table["human"]
        seat = referee.acting_seat
        if int(player.env.observe()[-1]) != seat:
            raise AssertionError("referee and model turn mismatch")
        body = table["body"]
        body["seat"] = seat
        body["state_version"] = table["version"]
        reference = ENGINE.decide(DecisionRequest.model_validate(body))["action"] if verify else None
        started = time.perf_counter()
        action = player.act()
        model_ms = (time.perf_counter() - started) * 1000
        if verify and action != reference:
            raise AssertionError("incremental state differs from released stateless decision")
        # Referee checks each action without enumerating the entire legal move set on bot turns.
        for mid in referee.legal_actions() if verify else [action]:
            if mid == action or sorted(mid) == sorted(action):
                break
        else:
            raise AssertionError("model produced an illegal action")
        referee.step(action)
        if referee.is_over != bool(player.env.done):
            raise AssertionError("terminal state mismatch")
        table["version"] += 1
        body["history"].append({"seat": seat, "action": action})
        return {"table": table_id, "seat": seat, "human_seat": human,
                "human_moves": human_moves, "action": action, "version": table["version"],
                "round": table["round"], "done": bool(player.env.done),
                "next_seat": None if referee.is_over else referee.acting_seat,
                "model_ms": round(model_ms, 3), "pid": os.getpid(),
                "table_kv_bytes": table["cache_bytes"]}


def command(name, value=0):
    if name == "step":
        return step(value)
    if name == "state":
        return state()
    if name == "reset":
        return reset()
    if name == "verify":
        checked = 0
        for table_id in (0, 1, 2):
            for _ in range(24):
                step(table_id, verify=True)
                checked += 1
        result = {"reference_checks": checked, "mismatches": 0, **state()}
        reset()
        return result
    if name == "compute":
        latencies = []
        start = time.perf_counter()
        while time.perf_counter() - start < value:
            tick = time.perf_counter()
            step(0)
            latencies.append((time.perf_counter() - tick) * 1000)
        return {"count": len(latencies), "elapsed_seconds": time.perf_counter() - start,
                "latencies_ms": latencies, **state()}
    raise ValueError("unknown benchmark command")
