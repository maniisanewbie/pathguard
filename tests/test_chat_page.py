"""The /chat page and the Telegram door: same answers, capped, no key in the browser."""
import json
import unittest

from pathguard.chat import WALKER, LlmChat
from pathguard.config import ChatConfig
from pathguard.telegram import TelegramBot, parse_update
from pathguard.web.server import ChatDesk


def snapshot():
    return {
        "camera": {"id": "CAM-BDG", "name": "Simpang Batununggal", "recorded": True,
                   "live": False, "speed_is_estimate": True},
        "risk": {"level": "clear", "message": "No vehicle near you", "mode": "measured"},
        "vehicles": [], "vehicle_count": 0, "alerts": [],
        "walker": {"station_m": 9.0, "state": "walking", "distance_to_crossing_m": 6.0,
                   "position_source": "simulated"},
        "catalog": {"count": 0, "cameras": []},
    }


class ChatDeskTest(unittest.TestCase):
    def desk(self, per_session=3, global_cap=100):
        return ChatDesk(LlmChat(ChatConfig()), snapshot, per_session=per_session,
                        window_s=60.0, global_cap=global_cap)

    def test_a_question_is_answered_from_the_same_state(self):
        code, body = self.desk().ask("s1", "where am i")
        self.assertEqual(code, 200)
        self.assertIn("9 m", body["answer"])

    def test_a_session_is_capped(self):
        desk = self.desk(per_session=2)
        self.assertEqual(desk.ask("s1", "where am i")[0], 200)
        self.assertEqual(desk.ask("s1", "what is the risk")[0], 200)
        code, body = desk.ask("s1", "and again")
        self.assertEqual(code, 429)
        self.assertIn("as many questions", body["answer"])

    def test_another_session_is_not_penalised(self):
        desk = self.desk(per_session=1)
        self.assertEqual(desk.ask("s1", "where am i")[0], 200)
        self.assertEqual(desk.ask("s2", "where am i")[0], 200)

    def test_an_empty_question_does_not_spend_the_cap(self):
        desk = self.desk(per_session=1)
        self.assertEqual(desk.ask("s1", "   ")[0], 200)
        self.assertEqual(desk.ask("s1", "where am i")[0], 200)


class TelegramTest(unittest.TestCase):
    def test_no_token_means_it_stays_off(self):
        bot = TelegramBot(answer=lambda t: "hi", token="")
        self.assertFalse(bot.enabled)
        self.assertFalse(bot.start())

    def test_a_text_message_gets_the_same_answer(self):
        sent = []
        bot = TelegramBot(answer=lambda t: "You are 9 m along the route.",
                          token="x", post=lambda m, p: sent.append((m, p)) or {})
        reply = bot.step({"update_id": 7, "message": {"chat": {"id": 42}, "text": "where am i"}})
        self.assertIn("9 m", reply)
        self.assertEqual(sent[-1][0], "sendMessage")
        self.assertEqual(sent[-1][1]["chat_id"], 42)
        self.assertEqual(bot.offset, 8)

    def test_a_location_message_goes_through_the_pin_handler(self):
        seen = {}
        def pin(lat, lon):
            seen["pin"] = (lat, lon)
            return "pinned"
        bot = TelegramBot(answer=lambda t: "x", on_location=pin, token="x",
                          post=lambda m, p: {})
        reply = bot.step({"update_id": 1, "message": {"chat": {"id": 42},
                          "location": {"latitude": 51.5, "longitude": -0.13}}})
        self.assertEqual(reply, "pinned")
        self.assertEqual(seen["pin"], (51.5, -0.13))

    def test_a_non_message_update_is_ignored(self):
        self.assertIsNone(parse_update({"update_id": 1, "edited_channel_post": {}}))
        bot = TelegramBot(answer=lambda t: "x", token="x", post=lambda m, p: {})
        self.assertIsNone(bot.step({"update_id": 1, "message": {"chat": {"id": 1}}}))


if __name__ == "__main__":
    unittest.main()
