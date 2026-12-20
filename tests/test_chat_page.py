"""The /chat page and the Telegram door: same answers, capped, no key in the browser."""
import json
import unittest

from pathguard.chat import WALKER, LlmChat
from pathguard.config import ChatConfig
from pathguard.telegram import TelegramBot, parse_update, wants_media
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


class FootageTest(unittest.TestCase):
    """The bot sends the footage itself when it has one, and says so when it does not."""

    def test_it_knows_a_footage_request_from_a_question(self):
        self.assertEqual(wants_media("send me the video"), "video")
        self.assertEqual(wants_media("show the footage of that junction"), "video")
        self.assertEqual(wants_media("send a picture"), "photo")
        self.assertEqual(wants_media("what is the risk"), None)

    def test_a_video_request_sends_the_clip_with_an_honest_caption(self):
        sent = []
        item = {"kind": "video", "path": "/tmp/x.mp4",
                "caption": "CAM-BDG Simpang Batununggal - recording of a live traffic camera, "
                           "captured 2026-12-20. Speeds from this camera are estimates, not "
                           "measurements. It sees the road, not you."}
        bot = TelegramBot(answer=lambda t: "text answer", token="x",
                          post=lambda m, p: sent.append((m, p)) or {},
                          media=lambda kind: item)
        bot._upload = lambda method, fields, field, path: sent.append((method, fields)) or {}
        reply = bot.step({"update_id": 1, "message": {"chat": {"id": 9}, "text": "send the video"}})
        self.assertEqual(sent[-1][0], "sendVideo")
        self.assertIn("estimates", reply)
        self.assertIn("not you", reply)

    def test_a_photo_request_sends_the_current_frame(self):
        sent = []
        bot = TelegramBot(answer=lambda t: "text answer", token="x",
                          post=lambda m, p: sent.append((m, p)) or {},
                          media=lambda kind: {"kind": "photo", "path": "/tmp/f.jpg",
                                              "caption": "CAM-BDG - it sees the road, not you."})
        bot._upload = lambda method, fields, field, path: sent.append((method, fields)) or {}
        bot.step({"update_id": 1, "message": {"chat": {"id": 9}, "text": "send a picture"}})
        self.assertEqual(sent[-1][0], "sendPhoto")

    def test_a_camera_with_no_clip_says_so_plainly(self):
        sent = []
        bot = TelegramBot(answer=lambda t: "text answer", token="x",
                          post=lambda m, p: sent.append((m, p)) or {},
                          media=lambda kind: None)
        reply = bot.step({"update_id": 1, "message": {"chat": {"id": 9}, "text": "send the video"}})
        self.assertIn("do not have footage", reply)
        self.assertEqual(sent[-1][0], "sendMessage")

    def test_a_question_with_no_footage_word_still_gets_the_text_answer(self):
        sent = []
        bot = TelegramBot(answer=lambda t: "You are 7 m along the route.", token="x",
                          post=lambda m, p: sent.append((m, p)) or {},
                          media=lambda kind: {"kind": "video", "path": "/tmp/x.mp4", "caption": "c"})
        reply = bot.step({"update_id": 1, "message": {"chat": {"id": 9}, "text": "where am i"}})
        self.assertIn("7 m", reply)
        self.assertEqual(sent[-1][0], "sendMessage")

    def test_the_upload_is_well_formed_multipart(self):
        import io
        import tempfile
        from unittest import mock
        from pathguard.telegram import TelegramBot

        captured = {}

        class FakeResponse(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def fake_urlopen(request, timeout=0):
            captured["body"] = request.data
            captured["type"] = request.headers.get("Content-type")
            return FakeResponse(b'{"ok": true}')

        path = tempfile.mktemp(suffix=".mp4")
        open(path, "wb").write(b"VIDEOBYTES")
        bot = TelegramBot(answer=lambda t: "x", token="x", post=lambda m, p: {})
        with mock.patch("urllib.request.urlopen", fake_urlopen):
            bot.send_media(9, {"kind": "video", "path": path, "caption": "cap"})
        self.assertIn("multipart/form-data; boundary=", captured["type"])
        body = captured["body"]
        self.assertIn(b'name="chat_id"', body)
        self.assertIn(b'name="caption"', body)
        self.assertIn(b'name="video"; filename=', body)
        self.assertIn(b"VIDEOBYTES", body)
        self.assertTrue(body.rstrip().endswith(b"--"))


class CameraFootageTest(unittest.TestCase):
    """The footage the bot sends is the app's own, with the honest caption."""

    def engine(self):
        from pathguard.config import load_config
        from pathguard.engine import Engine
        from pathguard.sources import CameraSource

        class Still(CameraSource):
            kind = "recording"

            def __init__(self):
                self.spec = None
                self.last_error = ""

            @property
            def label(self):
                return "still"

            def frames(self):
                return iter(())

            def close(self):
                pass

        cfg = load_config("configs/urban_junction_bandung.json")
        engine = Engine(cfg, sources={cfg.cameras[0].id: Still()})
        engine.workers[cfg.cameras[0].id].state.frame_jpeg = b"\xff\xd8fake"
        return engine

    def test_the_recording_is_sent_as_a_video_with_its_caption(self):
        from pathguard.web.server import camera_footage
        item = camera_footage(self.engine(), "video")
        self.assertIsNotNone(item)
        self.assertEqual(item["kind"], "video")
        self.assertTrue(item["path"].endswith(".mp4"))
        self.assertIn("estimates", item["caption"])
        self.assertIn("not you", item["caption"])

    def test_the_current_frame_is_sent_as_a_photo(self):
        from pathguard.web.server import camera_footage
        item = camera_footage(self.engine(), "photo")
        self.assertEqual(item["kind"], "photo")
        with open(item["path"], "rb") as fh:
            self.assertEqual(fh.read(), b"\xff\xd8fake")


class SpeedingAnswerTest(unittest.TestCase):
    """The product question: is anything over the limit, and by how much."""

    def snap(self, speeds, limit=50.0):
        return {"camera": {"id": "CAM-BDG", "speed_is_estimate": True, "recorded": True},
                "risk": {"level": "clear", "message": "No vehicle near you", "limit_kmh": limit},
                "vehicles": [{"id": i, "speed_kmh": v} for i, v in enumerate(speeds)],
                "alerts": [], "walker": {}, "catalog": {"count": 0}}

    def test_nothing_over_the_limit_says_so_with_the_fastest(self):
        from pathguard.chat import answer
        reply = answer("is anything speeding", self.snap([38.0, 22.0]))
        self.assertIn("Nothing in view is over the 50 km/h limit", reply)
        self.assertIn("38 km/h (estimated)", reply)
        self.assertIn("no speeding alert has fired", reply)

    def test_a_vehicle_over_the_limit_is_named_with_its_speed(self):
        from pathguard.chat import answer
        reply = answer("which vehicles are speeding", self.snap([38.0, 61.0]))
        self.assertIn("Over the 50 km/h limit", reply)
        self.assertIn("vehicle 1 at about 61 km/h", reply)

    def test_no_limit_means_no_claim(self):
        from pathguard.chat import answer
        reply = answer("is anything speeding", self.snap([61.0], limit=None))
        self.assertIn("will not call anything speeding", reply)


class StagePageTest(unittest.TestCase):
    """The page a judge lands on: footage, analysis and chat, honest about the clip."""

    def page(self):
        import pathlib
        return pathlib.Path("pathguard/web/templates/stage.html").read_text()

    def test_it_carries_the_footage_the_analysis_and_the_chat(self):
        page = self.page()
        self.assertIn('src="/stream"', page)
        self.assertIn('fetch("/api/chat"', page)
        self.assertIn("Vehicles in view", page)
        self.assertIn("Fastest in view", page)

    def test_it_says_plainly_that_this_clip_has_no_speeder(self):
        page = self.page()
        self.assertIn("no speeding alert fires in this footage", page)
        self.assertIn("tops out at 38 km/h", page)
        self.assertIn("50 km/h urban limit", page)

    def test_it_is_dark_only(self):
        page = self.page()
        self.assertIn("--bg:#070a0e", page)
        self.assertNotIn("prefers-color-scheme", page)


class VehicleTypeTest(unittest.TestCase):
    """Types come from the detector's own classes, and the chat can answer about them."""

    def snap(self, rows):
        return {"camera": {"speed_is_estimate": True, "recorded": True},
                "risk": {"level": "clear", "message": "No vehicle near you", "limit_kmh": 50.0},
                "vehicles": rows, "alerts": [], "walker": {}, "catalog": {"count": 0}}

    def test_the_types_question_lists_what_is_in_view(self):
        from pathguard.chat import answer
        reply = answer("what types of vehicles are in view", self.snap(
            [{"id": 3, "type": "two-wheeler", "speed_kmh": 38.0},
             {"id": 4, "type": "car", "speed_kmh": 22.0}]))
        self.assertIn("1 car, 1 two-wheeler", reply)
        self.assertIn("#3 two-wheeler about 38 km/h (estimated)", reply)
        self.assertIn("auto-rickshaw", reply)      # says what it cannot tell apart

    def test_how_many_of_one_kind(self):
        from pathguard.chat import answer
        snap = self.snap([{"id": 3, "type": "two-wheeler", "speed_kmh": 38.0},
                          {"id": 5, "type": "two-wheeler", "speed_kmh": 21.0}])
        self.assertIn("2 two-wheelers in view", answer("how many two-wheelers", snap))
        self.assertIn("No bus in view", answer("how many buses", snap))

    def test_how_fast_is_one_kind(self):
        from pathguard.chat import answer
        reply = answer("how fast is the truck", self.snap([{"id": 7, "type": "truck", "speed_kmh": 44.0}]))
        self.assertIn("1 truck in view", reply)
        self.assertIn("44 km/h (estimated)", reply)

    def test_no_vehicle_means_no_types(self):
        from pathguard.chat import answer
        self.assertIn("No vehicle is in view", answer("what types of vehicles are in view", self.snap([])))

    def test_the_engine_labels_a_type_from_the_detectors_class(self):
        from pathguard.engine import TYPE_NAMES
        self.assertEqual(TYPE_NAMES["motorcycle"], "two-wheeler")
        self.assertEqual(TYPE_NAMES["car"], "car")
        self.assertNotIn("auto", " ".join(TYPE_NAMES.values()))

    def test_the_panel_is_on_the_page(self):
        import pathlib
        page = pathlib.Path("pathguard/web/templates/stage.html").read_text()
        self.assertIn("In view now", page)
        self.assertIn("<span>Id</span><span>Speed</span>", page)
        self.assertIn('id="vrows"', page)
        self.assertIn("v.type", page)


class NameTest(unittest.TestCase):
    """The product is called PathGuard on every page a person sees."""

    def pages(self):
        import pathlib
        root = pathlib.Path("pathguard/web/templates")
        return {p.name: p.read_text() for p in root.glob("*.html")}

    def test_every_page_carries_the_name(self):
        for name, page in self.pages().items():
            self.assertIn("PathGuard", page, name)
            self.assertIn("PATHGUARD", page, name)

    def test_no_page_carries_the_name_it_was_tried_under(self):
        for name, page in self.pages().items():
            self.assertNotIn("AlertWay", page, name)
            self.assertNotIn("ALERTWAY", page, name)

    def test_the_alert_message_leads_with_the_name(self):
        from pathguard.notify import message_text
        text = message_text({"level": "warn", "message": "Vehicle 23 at 32 km/h, 6 m away"})
        self.assertTrue(text.startswith("PathGuard WARN:"), text)


class AdminPageTest(unittest.TestCase):
    """The admin view is its own page and invents nothing."""

    def page(self):
        import pathlib
        return pathlib.Path("pathguard/web/templates/admin.html").read_text()

    def test_it_has_the_five_sections(self):
        page = self.page()
        for wanted in ('id="cameras"', 'id="configuration"', 'id="live"', 'id="alerts"',
                       'id="overview"'):
            self.assertIn(wanted, page)

    def test_it_reads_the_same_state_the_console_reads(self):
        page = self.page()
        self.assertIn('fetch("/api/state"', page)
        self.assertNotIn("/api/admin", page)

    def test_it_carries_the_config_placeholder_and_nothing_invented(self):
        page = self.page()
        self.assertIn("const CONFIG = __CONFIG__;", page)
        self.assertIn("unavailable", page)

    def test_it_is_dark_only(self):
        page = self.page()
        self.assertIn("--bg:#0b1220", page)
        self.assertNotIn("prefers-color-scheme", page)

    def test_the_route_is_wired_and_other_pages_are_untouched(self):
        import pathlib
        server = pathlib.Path("pathguard/web/server.py").read_text()
        self.assertIn('path == "/admin"', server)
        self.assertIn("admin_page", server)


if __name__ == "__main__":
    unittest.main()
