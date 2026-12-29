"""Share immutable weights; rebuild only the requested seat's private history.

Requests are stateless and retryable. Opponent turns never run a model forward.
Replaying the hero's own previous micro-actions preserves its temporal state.
"""

from __future__ import annotations

import hashlib
import os
import resource
import threading
import time
from pathlib import Path

import doudizhu_rs
import torch

from hyperdou.ftt_model import FTTActorV6
from hyperdou.player import HyperDouNetPlayer
from service.schema import FULL_DECK, DecisionRequest
from scripts.download_model import MODEL_SHA256


class DecisionError(Exception):
    def __init__(self, status: int, message: str):
        self.status = status
        self.message = message
        super().__init__(message)


def peak_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 2)


class CpuEngine:
    def __init__(self, model_path: str, threads: int = 1, timeout_ms: int = 5000):
        if not 1 <= threads <= 2 or timeout_ms <= 0:
            raise ValueError("threads must be 1..2 and timeout must be positive")
        self.lock = threading.Lock()
        self.threads = threads
        self.timeout_ms = timeout_ms
        self.model_path = Path(model_path)
        with self.model_path.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        if digest != MODEL_SHA256:
            raise ValueError("model SHA-256 mismatch; refusing to load checkpoint")
        torch.set_num_threads(threads)
        torch.set_num_interop_threads(1)
        torch.manual_seed(2026)
        self.template = HyperDouNetPlayer(self.model_path, device="cpu")
        self.template.actor.requires_grad_(False)
        warmup = {
            "request_id": "startup-warmup", "state_version": 0, "seat": 0,
            "deal": {"first": FULL_DECK[:17], "second": FULL_DECK[17:34],
                     "third": FULL_DECK[34:51], "bottom": FULL_DECK[51:]},
        }
        self.decide(DecisionRequest.model_validate(warmup))

    def health(self):
        return {
            "status": "ready", "model": "HyperDou-Net v1.0", "device": "cpu",
            "threads": self.threads, "busy": self.lock.locked(),
            "peak_rss_mb": peak_rss_mb(), "model_sha256": MODEL_SHA256,
            "source_revision": os.getenv("SOURCE_REVISION", "unknown"),
        }

    def _player(self, request: DecisionRequest):
        # Never load a checkpoint or copy weights per request/game.
        player = object.__new__(HyperDouNetPlayer)
        player.device = self.template.device
        player.actor = self.template.actor
        player.env = doudizhu_rs.FttSingleEnvV6()
        player.caches_by_seat = None
        deal = request.deal
        player.reset(deal.first, deal.second, deal.third, deal.bottom, mode=request.mode)
        return player

    @staticmethod
    def _check_deadline(deadline: float):
        if time.perf_counter() >= deadline:
            raise DecisionError(504, "decision deadline exceeded")

    def _replay(self, player, request: DecisionRequest, deadline: float):
        for index, event in enumerate(request.history):
            self._check_deadline(deadline)
            if player.env.done:
                raise DecisionError(422, f"history[{index}] follows a finished game")
            if player.env.observe()[-1] != event.seat:
                raise DecisionError(422, f"history[{index}] has an unexpected seat")
            committed = False
            for mid in player.env.encode_external_macro(event.action):
                self._check_deadline(deadline)
                mask = player.env.observe()[2]
                if committed or not mask[mid]:
                    raise DecisionError(422, f"history[{index}] contains an illegal action")
                if event.seat == request.seat:
                    # Feed actual observed history, including the hero's own past choices.
                    player._step_micro_greedy()
                else:
                    for cache in player.caches_by_seat:
                        FTTActorV6.advance_caches_empty(cache, steps=1)
                committed, _, actual = player.env.step_micro(int(mid))
            if not committed or sorted(actual) != sorted(event.action):
                raise DecisionError(422, f"history[{index}] is not a complete action")

    @torch.inference_mode()
    def decide(self, request: DecisionRequest):
        if not self.lock.acquire(blocking=False):
            raise DecisionError(503, "AI is busy; retry or use backend fallback")
        started = time.perf_counter()
        deadline = started + self.timeout_ms / 1000
        try:
            player = self._player(request)
            self._replay(player, request, deadline)
            if player.env.done:
                raise DecisionError(409, "game is already finished")
            if player.env.observe()[-1] != request.seat:
                raise DecisionError(409, "requested seat is not the acting seat")
            replay_ms = (time.perf_counter() - started) * 1000
            # A complete macro-action has at most 20 cards plus FSM control steps.
            for _ in range(64):
                self._check_deadline(deadline)
                micro_action, _ = player._step_micro_greedy()
                committed, done, action = player.env.step_micro(micro_action)
                self._check_deadline(deadline)
                if committed:
                    return {
                        "request_id": request.request_id, "state_version": request.state_version,
                        "seat": request.seat, "action": [int(card) for card in action],
                        "done": bool(done),
                        "next_seat": None if done else int(player.env.observe()[-1]),
                        "model": "HyperDou-Net v1.0",
                        "timing": {"replay_ms": round(replay_ms, 3),
                                   "total_ms": round((time.perf_counter() - started) * 1000, 3)},
                    }
            raise DecisionError(500, "model exceeded complete-action step budget")
        except ValueError as error:
            raise DecisionError(422, "invalid deal or action history") from error
        finally:
            self.lock.release()
