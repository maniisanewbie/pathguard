"""The bot's answers, against the same snapshot the pages render."""
import unittest

import json

from pathguard.chat import OPERATOR, WALKER, LlmChat, answer, facts
from pathguard.config import ChatConfig

SNAPSHOT = {
    "t": 1797777000.5,
    "walker": {"station_m": 139.4, "state": "walking", "distance_to_crossing_m": 96.6},
    "camera": {"id": "CAM-1", "name": "Junction, upstream approach", "mode": "measured"},
    "cameras": [
        {"id": "CAM-1", "mode": "measured", "active": True, "vehicles": 5},
        {"id": "CAM-2", "mode": "measured", "active": False, "vehicles": 0},
    ],
    "risk": {"level": "warn", "message": "Vehicle 23 at 32 km/h, 6 m away - close to you",
             "signals": ["close to you"], "reason": "close to you", "ttc_s": None},
    "vehicles": [
        {"id": 23, "speed_kmh": 32.0, "gap_m": 6.0, "offset_m": 12.5, "moving": True},
        {"id": 9, "speed_kmh": 0.0, "gap_m": 40.0, "offset_m": 3.0, "moving": False},
    ],
    "alerts": [
        {"t": 1797776990.0, "level": "watch", "vehicle": 9, "camera": "CAM-1",
         "reason": "conflict path", "message": "Vehicle 9 at 18 km/h, 40 m away - conflict path (8.0 s)"},
        {"t": 1797777000.0, "level": "warn", "vehicle": 23, "camera": "CAM-1",
         "reason": "close to you", "message": "Vehicle 23 at 32 km/h, 6 m away - close to you"},
    ],
    "fps": 1.3,
}

PRESENCE = {
    "walker": {"station_m": 29.0, "state": "crossing", "distance_to_crossing_m": 5.0},
    "camera": {"id": "TFL-1", "name": "TfL JamCam", "mode": "presence"},
    "cameras": [{"id": "TFL-1", "mode": "presence", "active": True, "vehicles": 1}],
    "risk": {"level": "clear", "message": "No vehicle in your stretch"},
    "vehicles": [{"id": 4, "speed_kmh": None, "gap_m": 22.0, "moving": True}],
    "alerts": [],
    "fps": 0.2,
}


class WalkerTest(unittest.TestCase):
    def test_where_am_i(self):
        self.assertEqual(answer("where am I", SNAPSHOT, WALKER), "You are 139 m along the route, walking.")

    def test_how_far_is_the_crossing(self):
        self.assertEqual(answer("how far is the crossing", SNAPSHOT, WALKER), "The crossing is 97 m ahead.")

    def test_at_the_crossing(self):
        self.assertEqual(answer("crossing?", PRESENCE, WALKER), "The crossing is 5 m ahead.")

    def test_which_camera_is_watching(self):
        reply = answer("which camera is watching me", SNAPSHOT, WALKER)
        self.assertIn("CAM-1", reply)
        self.assertIn("measured", reply)

    def test_a_presence_camera_says_it_cannot_give_a_countdown(self):
        reply = answer("which camera is watching me", PRESENCE, WALKER)
        self.assertIn("presence only", reply)

    def test_vehicles_in_view_name_speed_and_distance(self):
        reply = answer("what vehicles are coming", SNAPSHOT, WALKER)
        self.assertIn("#23 at 32 km/h", reply)
        self.assertIn("6 m away", reply)

    def test_a_still_camera_reports_no_speed(self):
        reply = answer("what vehicles are coming", PRESENCE, WALKER)
        self.assertIn("presence only", reply)
        self.assertNotIn("km/h", reply)

    def test_the_last_alerts_are_the_same_sentences_the_page_shows(self):
        reply = answer("what are the last alerts", SNAPSHOT, WALKER)
        self.assertIn("Vehicle 23 at 32 km/h, 6 m away - close to you", reply)
        self.assertIn("WARN", reply)

    def test_no_alerts_yet(self):
        self.assertEqual(answer("any alerts", PRESENCE, WALKER), "No alerts yet in this run.")


class OperatorTest(unittest.TestCase):
    def test_what_the_junction_is_doing(self):
        reply = answer("what is the junction doing now", SNAPSHOT, OPERATOR)
        self.assertIn("WARN", reply)
        self.assertIn("2 in view", reply)
        self.assertIn("CAM-1 active", reply)

    def test_which_cameras_are_active(self):
        reply = answer("which cameras are active", SNAPSHOT, OPERATOR)
        self.assertIn("CAM-1 measured active", reply)
        self.assertIn("CAM-2 measured idle", reply)

    def test_vehicles_in_view_for_the_operator(self):
        reply = answer("vehicles in view", SNAPSHOT, OPERATOR)
        self.assertIn("#23", reply)
        self.assertIn("#9", reply)

    def test_alerts_for_the_operator(self):
        reply = answer("what fired today", SNAPSHOT, OPERATOR)
        self.assertIn("Last 2", reply)


class OneVehicleTest(unittest.TestCase):
    def test_a_named_vehicle_is_answered_from_the_current_state(self):
        reply = answer("what about vehicle 23", SNAPSHOT, WALKER)
        self.assertIn("Vehicle 23 is in view at 32 km/h", reply)
        self.assertIn("6 m away", reply)

    def test_a_vehicle_that_is_not_in_view_is_said_to_be_absent(self):
        reply = answer("what about vehicle 77", SNAPSHOT, WALKER)
        self.assertIn("not in view", reply)
        self.assertIn("#23", reply)
        self.assertNotIn("km/h", reply.split("not in view")[0])

    def test_a_hash_reference_works(self):
        self.assertIn("Vehicle 9 is in view", answer("#9 near me", SNAPSHOT, WALKER))

    def test_a_speed_in_the_question_is_not_read_as_a_vehicle_id(self):
        reply = answer("is anything doing 32 km/h near me", SNAPSHOT, WALKER)
        self.assertNotIn("Vehicle 32", reply)

    def test_a_presence_camera_gives_no_speed_for_a_named_vehicle(self):
        reply = answer("vehicle 4", PRESENCE, WALKER)
        self.assertIn("presence only", reply.lower())
        self.assertNotIn("km/h", reply)


class FactsTest(unittest.TestCase):
    def test_every_vehicle_in_view_is_in_the_model_context(self):
        carried = facts(SNAPSHOT, WALKER)
        ids = [row["id"] for row in carried["vehicles"]]
        self.assertEqual(ids, [23, 9])
        row = carried["vehicles"][0]
        self.assertEqual((row["speed_kmh"], row["gap_m"], row["offset_m"]), (32, 6.0, 12.5))

    def test_the_context_carries_the_risk_the_sentence_and_the_signals(self):
        carried = facts(SNAPSHOT, WALKER)
        self.assertEqual(carried["risk"]["level"], "warn")
        self.assertIn("close to you", carried["risk"]["sentence"])
        self.assertEqual(carried["risk"]["signals"], ["close to you"])

    def test_the_context_carries_the_alerts_with_time_vehicle_and_reason(self):
        rows = facts(SNAPSHOT, WALKER)["last_alerts"]
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[-1]["vehicle"], 23)
        self.assertEqual(rows[-1]["level"], "warn")
        self.assertEqual(rows[-1]["time"], 1797777000.0)

    def test_the_walker_and_the_camera_are_in_the_context(self):
        carried = facts(SNAPSHOT, WALKER)
        self.assertEqual(carried["walker"]["station_m"], 139.4)
        self.assertEqual(carried["walker"]["distance_to_crossing_m"], 96.6)
        self.assertEqual(carried["camera_watching"]["id"], "CAM-1")

    def test_the_context_is_facts_not_a_transcript(self):
        carried = facts(SNAPSHOT, WALKER)
        self.assertNotIn("messages", carried)
        self.assertNotIn("history", carried)
        self.assertLess(len(json.dumps(carried)), 2000)


class FakeModel:
    def __init__(self, reply="Vehicle 23 is the one at 32 km/h, 6 m away.", fail=False):
        self.reply = reply
        self.fail = fail
        self.calls = []

    def __call__(self, url, token, payload, timeout_s):
        self.calls.append((url, token, payload, timeout_s))
        if self.fail:
            raise TimeoutError("timed out")
        return {"choices": [{"message": {"content": self.reply}}]}


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def llm(post=None, token="sk-test", **kw):
    cfg = ChatConfig(enabled=True, **kw)
    return LlmChat(cfg, token=token, post=post or FakeModel(), clock=Clock())


class LlmTest(unittest.TestCase):
    def test_off_by_default_answers_from_the_template(self):
        chat = LlmChat(ChatConfig(), token="sk-test", post=FakeModel())
        self.assertFalse(chat.enabled)
        self.assertEqual(chat.answer("where am I", SNAPSHOT), answer("where am I", SNAPSHOT))
        self.assertEqual(chat.model_calls, 0)

    def test_no_key_means_the_template(self):
        chat = LlmChat(ChatConfig(enabled=True), token="", post=FakeModel())
        self.assertFalse(chat.available)
        self.assertEqual(chat.answer("where am I", SNAPSHOT), answer("where am I", SNAPSHOT))

    def test_a_model_answer_is_used_when_it_works(self):
        post = FakeModel("The vehicle at 32 km/h is 6 m from you.")
        chat = llm(post=post)
        self.assertEqual(chat.answer("which one is close", SNAPSHOT), "The vehicle at 32 km/h is 6 m from you.")
        self.assertEqual(chat.model_calls, 1)
        url, token, payload, timeout_s = post.calls[0]
        self.assertTrue(url.startswith("https://api.openai.com/"))
        self.assertEqual(token, "sk-test")
        self.assertEqual(payload["max_tokens"], 120)
        self.assertLessEqual(timeout_s, 4.0)

    def test_the_prompt_carries_the_vehicle_rows_and_no_transcript(self):
        post = FakeModel()
        llm(post=post).answer("what is near me", SNAPSHOT)
        payload = post.calls[0][2]
        sent = payload["messages"][1]["content"]
        self.assertIn('"id": 23', sent)
        self.assertIn('"speed_kmh": 32', sent)
        self.assertIn('"offset_m": 12.5', sent)
        self.assertEqual(len(payload["messages"]), 2)
        self.assertLess(len(sent), 2500)

    def test_a_failing_model_falls_back_to_the_template(self):
        chat = llm(post=FakeModel(fail=True))
        self.assertEqual(chat.answer("where am I", SNAPSHOT), answer("where am I", SNAPSHOT))
        self.assertIn("timed out", chat.last_error)

    def test_an_empty_model_answer_falls_back(self):
        chat = llm(post=FakeModel(reply=""))
        self.assertEqual(chat.answer("where am I", SNAPSHOT), answer("where am I", SNAPSHOT))

    def test_the_same_sender_is_rate_limited(self):
        post = FakeModel()
        clock = Clock()
        cfg = ChatConfig(enabled=True, min_interval_s=10.0)
        chat = LlmChat(cfg, token="sk-test", post=post, clock=clock)
        chat.answer("where am I", SNAPSHOT, sender="+918939928333")
        reply = chat.answer("where am I", SNAPSHOT, sender="+918939928333")
        self.assertEqual(len(post.calls), 1)
        self.assertEqual(reply, answer("where am I", SNAPSHOT))
        clock.now += 11
        chat.answer("where am I", SNAPSHOT, sender="+918939928333")
        self.assertEqual(len(post.calls), 2)

    def test_a_long_question_is_truncated(self):
        post = FakeModel()
        llm(post=post).answer("where am I " + "x" * 5000, SNAPSHOT)
        sent = post.calls[0][2]["messages"][1]["content"]
        self.assertLess(len(sent), 2500)


class ShapeTest(unittest.TestCase):
    def test_an_unknown_question_gets_the_menu_not_a_guess(self):
        self.assertIn("where you are", answer("hello", SNAPSHOT, WALKER))
        self.assertIn("junction", answer("hello", SNAPSHOT, OPERATOR))

    def test_the_two_audiences_do_not_get_each_others_answers(self):
        self.assertNotIn("junction is doing", answer("what is the junction doing", SNAPSHOT, WALKER))

    def test_an_empty_snapshot_does_not_raise(self):
        for question in ("where am I", "crossing", "camera", "vehicles", "alerts", "status"):
            self.assertIsInstance(answer(question, {}, WALKER), str)
            self.assertIsInstance(answer(question, {}, OPERATOR), str)

    def test_answers_stay_short(self):
        for question in ("where am I", "what vehicles are coming", "what is the junction doing"):
            for audience in (WALKER, OPERATOR):
                self.assertLess(len(answer(question, SNAPSHOT, audience)), 320)


if __name__ == "__main__":
    unittest.main()
