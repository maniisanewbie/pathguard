"""The WhatsApp channel: off unless asked, one message per level change, never fatal."""
import unittest

from pathguard.config import ConfigError, WhatsAppConfig
from pathguard.notify import WhatsAppChannel, message_text

ALERT = {
    "level": "warn",
    "vehicle": 23,
    "speed_kmh": 32,
    "gap_m": 6.0,
    "ttc_s": None,
    "reason": "close to you",
    "message": "Vehicle 23 at 32 km/h, 6 m away - close to you",
}


class FakePost:
    def __init__(self, fail=False):
        self.calls = []
        self.fail = fail

    def __call__(self, url, token, payload, timeout_s):
        self.calls.append((url, token, payload, timeout_s))
        if self.fail:
            raise OSError("connection reset by peer")
        return {"messages": [{"id": "wamid.TEST"}]}


class Clock:
    def __init__(self, now=1000.0):
        self.now = now

    def __call__(self):
        return self.now


def channel(enabled=True, token="tok", post=None, clock=None, **kw):
    cfg = WhatsAppConfig(enabled=enabled, phone_number_id="1234", to="+918939928333", **kw)
    return WhatsAppChannel(cfg, token=token, post=post or FakePost(), clock=clock or Clock())


class OffByDefaultTest(unittest.TestCase):
    def test_the_default_config_sends_nothing(self):
        post = FakePost()
        ch = WhatsAppChannel(WhatsAppConfig(), token="tok", post=post)
        self.assertFalse(ch.enabled)
        self.assertFalse(ch.ready)
        self.assertFalse(ch.on_alert(ALERT))
        self.assertEqual(post.calls, [])

    def test_a_disabled_channel_reports_off(self):
        self.assertEqual(WhatsAppChannel(WhatsAppConfig()).summary(), "off")

    def test_enabling_without_a_number_is_a_config_error(self):
        with self.assertRaises(ConfigError):
            WhatsAppConfig(enabled=True, to="+918939928333")
        with self.assertRaises(ConfigError):
            WhatsAppConfig(enabled=True, phone_number_id="1234")

    def test_no_token_means_no_send_and_a_reported_reason(self):
        post = FakePost()
        ch = channel(token="", post=post)
        self.assertFalse(ch.ready)
        self.assertFalse(ch.on_alert(ALERT))
        self.assertEqual(post.calls, [])
        self.assertIn("PATHGUARD_WHATSAPP_TOKEN", ch.last_error)


class SendingTest(unittest.TestCase):
    def test_one_alert_sends_the_pages_own_sentence(self):
        post = FakePost()
        ch = channel(post=post)
        self.assertTrue(ch.on_alert(ALERT))
        self.assertEqual(len(post.calls), 1)
        url, token, payload, timeout_s = post.calls[0]
        self.assertTrue(url.endswith("/1234/messages"))
        self.assertIn("graph.facebook.com", url)
        self.assertEqual(token, "tok")
        self.assertEqual(payload["messaging_product"], "whatsapp")
        self.assertEqual(payload["to"], "+918939928333")
        self.assertEqual(payload["text"]["body"], "PathGuard WARN: Vehicle 23 at 32 km/h, 6 m away - close to you")
        self.assertEqual(ch.sent, 1)

    def test_the_same_level_is_not_sent_twice(self):
        post = FakePost()
        ch = channel(post=post)
        ch.on_alert(ALERT)
        self.assertFalse(ch.on_alert(ALERT))
        self.assertEqual(len(post.calls), 1)

    def test_a_raised_level_is_sent_again(self):
        post, clock = FakePost(), Clock()
        ch = channel(post=post, clock=clock)
        ch.on_alert(ALERT)
        clock.now += 60
        danger = dict(ALERT, level="danger", message="Vehicle 23 at 32 km/h, 6 m away - close to you")
        self.assertTrue(ch.on_alert(danger))
        self.assertEqual(len(post.calls), 2)
        self.assertTrue(post.calls[1][2]["text"]["body"].startswith("PathGuard DANGER:"))

    def test_the_minimum_interval_stops_a_burst(self):
        post, clock = FakePost(), Clock()
        ch = channel(post=post, clock=clock, min_interval_s=20.0)
        ch.on_alert(ALERT)
        clock.now += 5
        self.assertFalse(ch.on_alert(dict(ALERT, level="danger")))   # held, not sent
        self.assertFalse(ch.flush())                                 # still inside the interval
        self.assertEqual(len(post.calls), 1)
        clock.now += 20
        self.assertTrue(ch.flush())                                  # interval up, danger goes out
        self.assertEqual(len(post.calls), 2)
        self.assertTrue(post.calls[1][2]["text"]["body"].startswith("PathGuard DANGER:"))

    def test_a_held_alert_is_the_worst_one_seen(self):
        post, clock = FakePost(), Clock()
        ch = channel(post=post, clock=clock, min_interval_s=20.0)
        ch.on_alert(ALERT)                                           # warn goes now
        clock.now += 2
        ch.on_alert(dict(ALERT, level="watch"))
        ch.on_alert(dict(ALERT, level="danger"))                     # the worst of the held pair
        clock.now += 30
        ch.flush()
        self.assertEqual(len(post.calls), 2)
        self.assertTrue(post.calls[1][2]["text"]["body"].startswith("PathGuard DANGER:"))

    def test_a_failed_send_is_recorded_and_swallowed(self):
        ch = channel(post=FakePost(fail=True))
        self.assertFalse(ch.on_alert(ALERT))
        self.assertEqual(ch.sent, 0)
        self.assertIn("connection reset", ch.last_error)

    def test_the_status_block_reports_what_happened(self):
        ch = channel(post=FakePost())
        ch.on_alert(ALERT)
        status = ch.status()
        self.assertEqual(status["enabled"], True)
        self.assertEqual(status["ready"], True)
        self.assertEqual(status["sent"], 1)
        self.assertEqual(status["last_error"], "")


class MessageTest(unittest.TestCase):
    def test_the_level_leads_and_the_page_sentence_follows(self):
        self.assertEqual(message_text(ALERT), "PathGuard WARN: Vehicle 23 at 32 km/h, 6 m away - close to you")

    def test_an_alert_without_a_sentence_still_names_the_vehicle_and_reason(self):
        text = message_text({"level": "danger", "vehicle": 7, "reason": "wrong way"})
        self.assertEqual(text, "PathGuard DANGER: Vehicle 7 - wrong way")


if __name__ == "__main__":
    unittest.main()
