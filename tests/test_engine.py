import copy
import os
import random
import unittest
from unittest.mock import patch

import doudizhu_rs
from pydantic import ValidationError

from service.engine import CpuEngine, DecisionError
from service.schema import DecisionRequest, FULL_DECK


def payload(seed=2026, mode="pure"):
    deck = list(FULL_DECK)
    random.Random(seed).shuffle(deck)
    return {
        "request_id": "test", "state_version": 0, "seat": 0, "mode": mode,
        "deal": {"first": sorted(deck[:17]), "second": sorted(deck[17:34]),
                 "third": sorted(deck[34:51]), "bottom": sorted(deck[51:])},
        "history": [],
    }


class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = CpuEngine(os.environ["MODEL_PATH"])

    def decide(self, data):
        return self.engine.decide(DecisionRequest.model_validate(data))

    def test_retries_and_version_echo(self):
        data = payload()
        data["state_version"] = 19
        a = self.decide(data)
        b = self.decide(data)
        self.assertEqual(a["action"], b["action"])
        self.assertEqual(a["state_version"], 19)
        self.assertEqual(a["request_id"], data["request_id"])

    def test_hidden_hands_do_not_change_first_action(self):
        data = payload()
        alternate = copy.deepcopy(data)
        pool = alternate["deal"]["second"] + alternate["deal"]["third"]
        random.Random(8).shuffle(pool)
        alternate["deal"]["second"] = pool[:17]
        alternate["deal"]["third"] = pool[17:]
        self.assertEqual(self.decide(data)["action"], self.decide(alternate)["action"])

    def test_full_games_match_independent_legal_actions(self):
        for mode in ("pure", "bid123", "full"):
            with self.subTest(mode=mode):
                data = payload(mode=mode)
                deal = data["deal"]
                referee = doudizhu_rs.DouDizhuEnv(enable_double=(mode == "full"))
                referee.reset_with_cards(deal["first"], deal["second"], deal["third"], deal["bottom"])
                if mode == "pure":
                    referee.step([3])
                for turn in range(256):
                    if referee.is_over:
                        break
                    data["seat"] = referee.acting_seat
                    data["state_version"] = turn
                    answer = self.decide(data)
                    self.assertIn(sorted(answer["action"]), [sorted(a) for a in referee.legal_actions()])
                    data["history"].append({"seat": data["seat"], "action": answer["action"]})
                    referee.step(answer["action"])
                    self.assertEqual(answer["done"], referee.is_over)
                    if not referee.is_over:
                        self.assertEqual(answer["next_seat"], referee.acting_seat)
                self.assertTrue(referee.is_over, "full game failed to terminate")

    def test_bad_deck_rejected(self):
        data = payload()
        data["deal"]["bottom"] = [30, 30, 30]
        with self.assertRaises(ValidationError):
            DecisionRequest.model_validate(data)

    def test_wrong_turn_and_illegal_history_rejected(self):
        data = payload()
        data["seat"] = 1
        with self.assertRaises(DecisionError) as error:
            self.decide(data)
        self.assertEqual(error.exception.status, 409)
        data["seat"] = 0
        data["history"] = [{"seat": 0, "action": []}]
        with self.assertRaises(DecisionError) as error:
            self.decide(data)
        self.assertEqual(error.exception.status, 422)

    def test_busy_rejected_without_queue(self):
        with self.engine.lock:
            with self.assertRaises(DecisionError) as error:
                self.decide(payload())
        self.assertEqual(error.exception.status, 503)

    def test_deadline_releases_inference_slot(self):
        with patch.object(self.engine, "_check_deadline", side_effect=DecisionError(504, "timeout")):
            with self.assertRaises(DecisionError):
                self.decide(payload())
        self.assertFalse(self.engine.lock.locked())
        self.assertTrue(self.decide(payload())["action"])


if __name__ == "__main__":
    unittest.main()
