"""The inbound side: the handshake, the signature, and an answer that never 500s."""
import hashlib
import hmac
import json
import unittest

from pathguard.chat import LlmChat
from pathguard.config import ChatConfig, WhatsAppConfig
from pathguard.webhook import Webhook, parse_messages, signature_ok

SNAPSHOT = {
    "walker": {"station_m": 139.4, "state": "walking", "distance_to_crossing_m": 96.6},
    "camera": {"id": "CAM-1", "name": "Junction, upstream approach", "mode": "measured"},
    "cameras": [{"id": "CAM-1", "mode": "measured", "active": True, "vehicles": 5}],
    "risk": {"level": "warn", "message": "Vehicle 23 at 32 km/h, 6 m away - close to you"},
    "vehicles": [{"id": 23, "speed_kmh": 32.0, "gap_m": 6.0, "offset_m": 12.5, "moving": True}],
    "alerts": [],
    "fps": 1.3,
}

PAYLOAD = {
    "object": "whatsapp_business_account",
    "entry": [{
        "id": "102290129340398",
        "changes": [{
            "field": "messages",
            "value": {
                "messaging_product": "whatsapp",
                "metadata": {"display_phone_number": "15551882474", "phone_number_id": "1577811672075903"},
                "contacts": [{"profile": {"name": "Walker"}, "wa_id": "918939928333"}],
                "messages": [{
                    "from": "918939928333",
                    "id": "wamid.TEST",
                    "timestamp": "1797777000",
                    "type": "text",
                    "text": {"body": "where am i"},
                }],
            },
        }],
    }],
}


class FakeChannel:
    def __init__(self, ok=True):
        self.ok = ok
        self.sent = []
        self.last_error = "" if ok else "no token in $PATHGUARD_WHATSAPP_TOKEN"

    def send_text(self, to, text):
        if not self.ok:
            return False
        self.sent.append((to, text))
        return True


def hook(channel=None, verify_token="vt", secret="", state=None):
    cfg = WhatsAppConfig(verify_token=verify_token)
    return Webhook(cfg, channel=channel or FakeChannel(), chat=LlmChat(ChatConfig()),
                   state=state or (lambda: SNAPSHOT), secret=secret)


def body(payload=None):
    return json.dumps(payload or PAYLOAD).encode()


class HandshakeTest(unittest.TestCase):
    def test_the_handshake_echoes_the_challenge(self):
        code, text = hook().verify("hub.mode=subscribe&hub.verify_token=vt&hub.challenge=1158201444")
        self.assertEqual((code, text), (200, "1158201444"))

    def test_a_wrong_verify_token_is_refused(self):
        self.assertEqual(hook().verify("hub.mode=subscribe&hub.verify_token=nope&hub.challenge=x")[0], 403)

    def test_no_verify_token_configured_refuses_everything(self):
        self.assertEqual(hook(verify_token="").verify("hub.mode=subscribe&hub.verify_token=&hub.challenge=x")[0], 403)

    def test_a_non_subscribe_mode_is_refused(self):
        self.assertEqual(hook().verify("hub.mode=unsubscribe&hub.verify_token=vt")[0], 403)


class SignatureTest(unittest.TestCase):
    def test_a_matching_signature_passes(self):
        raw = body()
        sig = "sha256=" + hmac.new(b"s3cret", raw, hashlib.sha256).hexdigest()
        self.assertTrue(signature_ok("s3cret", raw, sig))

    def test_a_wrong_signature_fails(self):
        self.assertFalse(signature_ok("s3cret", body(), "sha256=" + "0" * 64))

    def test_a_missing_header_fails_when_a_secret_is_set(self):
        self.assertFalse(signature_ok("s3cret", body(), None))

    def test_no_secret_means_no_check(self):
        self.assertTrue(signature_ok("", body(), None))

    def test_the_endpoint_refuses_a_bad_signature(self):
        h = hook(secret="s3cret")
        code, payload = h.receive(body(), {"X-Hub-Signature-256": "sha256=" + "0" * 64})
        self.assertEqual((code, payload["status"]), (403, "bad signature"))

    def test_the_endpoint_accepts_a_good_signature(self):
        raw = body()
        sig = "sha256=" + hmac.new(b"s3cret", raw, hashlib.sha256).hexdigest()
        code, payload = hook(secret="s3cret").receive(raw, {"X-Hub-Signature-256": sig})
        self.assertEqual(code, 200)
        self.assertEqual(len(payload["replies"]), 1)


class AnswerTest(unittest.TestCase):
    def test_a_text_message_is_answered_from_the_live_state(self):
        channel = FakeChannel()
        code, payload = hook(channel=channel).receive(body(), {})
        self.assertEqual(code, 200)
        reply = payload["replies"][0]
        self.assertEqual(reply["question"], "where am i")
        self.assertEqual(reply["answer"], "You are 139 m along the route, walking.")
        self.assertTrue(reply["delivered"])
        self.assertEqual(channel.sent, [("918939928333", "You are 139 m along the route, walking.")])

    def test_no_token_means_it_answers_and_says_it_could_not_deliver(self):
        code, payload = hook(channel=FakeChannel(ok=False)).receive(body(), {})
        self.assertEqual(code, 200)
        self.assertFalse(payload["replies"][0]["delivered"])
        self.assertIn("You are 139 m", payload["replies"][0]["answer"])

    def test_a_malformed_body_is_ignored_not_fatal(self):
        code, payload = hook().receive(b"not json at all", {})
        self.assertEqual((code, payload["status"]), (200, "ignored"))

    def test_an_empty_payload_answers_nothing(self):
        code, payload = hook().receive(b'{"entry": []}', {})
        self.assertEqual((code, payload["replies"]), (200, []))

    def test_a_non_text_message_is_skipped(self):
        payload = json.loads(json.dumps(PAYLOAD))
        payload["entry"][0]["changes"][0]["value"]["messages"][0] = {
            "from": "918939928333", "id": "wamid.X", "type": "image", "image": {"id": "1"}
        }
        code, out = hook().receive(json.dumps(payload).encode(), {})
        self.assertEqual((code, out["replies"]), (200, []))

    def test_several_messages_in_one_payload_are_each_answered(self):
        payload = json.loads(json.dumps(PAYLOAD))
        payload["entry"][0]["changes"][0]["value"]["messages"].append(
            {"from": "918939928333", "id": "wamid.Y", "type": "text", "text": {"body": "how far is the crossing"}}
        )
        out = hook().receive(json.dumps(payload).encode(), {})[1]
        self.assertEqual(len(out["replies"]), 2)
        self.assertIn("crossing", out["replies"][1]["answer"])


class ParseTest(unittest.TestCase):
    def test_sender_and_text_are_pulled_out(self):
        self.assertEqual(parse_messages(PAYLOAD), [("918939928333", "where am i")])

    def test_an_unrelated_object_yields_nothing(self):
        self.assertEqual(parse_messages({"object": "page", "entry": []}), [])


if __name__ == "__main__":
    unittest.main()


class OneSourceTest(unittest.TestCase):
    """The console and the chat must read one snapshot, not two lookalikes."""

    def test_the_webhook_and_the_state_endpoint_read_the_same_call(self):
        import json
        import threading
        import urllib.request
        from types import SimpleNamespace

        from pathguard.config import AppConfig, CameraConfig, DetectorConfig, RiskConfig, SourceSpec, WalkerConfig, RoadConfig
        from pathguard.web.server import serve

        snap = dict(SNAPSHOT)
        calls = {"n": 0}

        class State:
            def snapshot(self):
                calls["n"] += 1
                return dict(snap)

        cfg = AppConfig(
            cameras=(CameraConfig(id="CAM-1", name="one", source=SourceSpec(kind="file", path="x"),
                                  crop=(0, 0, 10, 10), road=RoadConfig(points=((0, 0), (0, 1)), stations=(0, 1))),),
            detector=DetectorConfig(model="x"),
            walker=WalkerConfig(),
            risk=RiskConfig(),
            whatsapp=WhatsAppConfig(verify_token="vt"),
            chat=ChatConfig(),
        )
        engine = SimpleNamespace(
            cfg=cfg,
            state=State(),
            notifier=FakeChannel(ok=False),
            workers={},
            snapshot=State().snapshot,
            set_shared_position=lambda *a, **k: {"placed": False, "reason": "not wired in this test"},
        )
        server = serve(engine, host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/state", timeout=5) as r:
                live = json.loads(r.read().decode())
            request = urllib.request.Request(
                f"http://127.0.0.1:{port}/webhook",
                data=json.dumps(PAYLOAD).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=5) as r:
                reply = json.loads(r.read().decode())
            self.assertEqual(reply["replies"][0]["answer"], "You are 139 m along the route, walking.")
            self.assertEqual(live["walker"]["station_m"], snap["walker"]["station_m"])
            self.assertGreaterEqual(calls["n"], 2)          # both went through the one snapshot
        finally:
            server.shutdown()
            server.server_close()
