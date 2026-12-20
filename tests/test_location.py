"""A shared WhatsApp pin: where it lands, which camera takes it, and when it expires."""
import json
import os
import tempfile
import unittest

import numpy as np

from pathguard.chat import LlmChat
from pathguard.config import ChatConfig, WhatsAppConfig, load_config
from pathguard.detection import Detection
from pathguard.engine import Engine
from pathguard.geometry import station_to_latlon
from pathguard.sources import CameraSource
from pathguard.webhook import Webhook

LAT, LON, BEARING = 22.5726, 88.3639, 90.0        # a Kolkata corner, road running east


def config(covers=((0, 50), (50, 100)), with_coordinates=True):
    cams = []
    for i, span in enumerate(covers):
        cam = {
            "id": f"CAM-{i + 1}",
            "name": f"stretch {i + 1}",
            "source": {"kind": "file", "path": "unused.mp4"},
            "crop": [0, 0, 200, 200],
            "covers_m": [span[0], span[1]],
            "road": {"points": [[100, 0], [100, 200]], "stations": [0, 100], "bearing_deg": BEARING},
        }
        if with_coordinates:
            cam["lat"], cam["lon"] = station_to_latlon(span[0], 0.0, LAT, LON, BEARING)
        cams.append(cam)
    return {
        "detector": {"model": "unused.onnx", "score_threshold": 0.3},
        "cameras": cams,
        "walker": {"start_m": 10.0, "speed_mps": 1.0, "crossing_m": 60.0,
                   "route_start_m": 0.0, "route_end_m": 100.0},
        "risk": {"danger_s": 3.0, "warn_s": 5.5, "watch_s": 9.0},
        "location": {"max_age_s": 60.0, "max_offset_m": 50.0},
    }


class FakeSource(CameraSource):
    def __init__(self):
        self.kind = "file"

    @property
    def label(self):
        return "fake"

    def frames(self):
        return iter(())

    def close(self):
        pass


class FakeDetector:
    def __init__(self):
        self.t = 0.0

    def detect(self, image):
        y = 190.0 - (self.t * 8.0) % 120.0
        return [Detection(90.0, y - 20.0, 110.0, y, 0.9, 2, "car")]


def build(covers=((0, 50), (50, 100)), with_coordinates=True, frames=True):
    tmp = tempfile.mkdtemp()
    os.makedirs(os.path.join(tmp, "configs"), exist_ok=True)
    path = os.path.join(tmp, "configs", "test.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(config(covers, with_coordinates), fh)
    cfg = load_config(path)
    engine = Engine(cfg, sources={c.id: FakeSource() for c in cfg.cameras}, detector=FakeDetector())
    if frames:                       # a camera that has produced no frame is not usable
        for worker in engine.workers.values():
            worker.state.frames = 5
    return engine


def pin(engine, station, offset_m=2.0, camera_index=0):
    """A map point `offset_m` to the side of the axis, at this station."""
    lat, lon = station_to_latlon(station, 0.0, LAT, LON, BEARING)
    if offset_m:
        lat += offset_m / 111_320.0      # north is across an east-running axis
    return lat, lon


class PlacementTest(unittest.TestCase):
    def test_a_pin_inside_the_corridor_is_placed(self):
        engine = build()
        lat, lon = pin(engine, 30.0)
        result = engine.set_shared_position(lat, lon, now=1000.0)
        self.assertTrue(result["placed"], result)
        self.assertAlmostEqual(result["station_m"], 30.0, delta=1.0)
        self.assertEqual(result["camera"], "CAM-1")
        self.assertAlmostEqual(result["distance_to_crossing_m"], 30.0, delta=1.0)

    def test_a_pin_far_from_every_axis_is_refused_not_snapped(self):
        engine = build()
        lat, lon = pin(engine, 30.0, offset_m=400.0)
        result = engine.set_shared_position(lat, lon, now=1000.0)
        self.assertFalse(result["placed"])
        self.assertIn("no camera covers that point", result["reason"])

    def test_a_pin_outside_the_stretch_is_refused_with_the_numbers(self):
        engine = build(covers=((0, 40), (60, 100)))
        lat, lon = pin(engine, 50.0, camera_index=0)      # between the two stretches
        result = engine.set_shared_position(lat, lon, now=1000.0)
        self.assertFalse(result["placed"])
        self.assertTrue(result.get("not_in_view"))
        self.assertIn("does not see the point at 50 m", result["reason"])
        self.assertIn("no risk reading", result["reason"])

    def test_a_camera_with_no_frames_is_reported_rather_than_swapped(self):
        engine = build(frames=False)
        lat, lon = pin(engine, 30.0)
        result = engine.set_shared_position(lat, lon, now=1000.0)
        self.assertFalse(result["placed"])
        self.assertEqual(result["camera"], "CAM-1")
        self.assertIn("no usable source", result["reason"])
        self.assertEqual(engine.state.active_camera_id, "CAM-1")

    def test_no_coordinates_means_no_placement(self):
        engine = build(with_coordinates=False)
        result = engine.set_shared_position(LAT, LON, now=1000.0)
        self.assertFalse(result["placed"])
        self.assertIn("no camera covers", result["reason"])


class CameraChoiceTest(unittest.TestCase):
    def test_the_nearest_camera_takes_the_pin(self):
        engine = build()
        lat, lon = pin(engine, 70.0, camera_index=1)
        result = engine.set_shared_position(lat, lon, now=1000.0)
        self.assertTrue(result["placed"], result)
        self.assertEqual(result["camera"], "CAM-2")
        self.assertEqual(engine.state.active_camera_id, "CAM-2")

    def test_moving_into_an_overlapping_camera_is_a_handover(self):
        engine = build(covers=((0, 60), (50, 100)))
        engine.set_shared_position(*pin(engine, 20.0), now=1000.0)
        engine.set_shared_position(*pin(engine, 70.0, camera_index=1), now=1010.0)
        kinds = [h.get("kind") for h in engine.state.handoffs]
        self.assertIn("handover", kinds)

    def test_moving_to_a_camera_in_another_place_is_a_switch(self):
        engine = build(covers=((0, 40), (60, 100)))
        engine.set_shared_position(*pin(engine, 20.0), now=1000.0)
        engine.set_shared_position(*pin(engine, 80.0, camera_index=1), now=1010.0)
        kinds = [h.get("kind") for h in engine.state.handoffs]
        self.assertIn("switch", kinds)
        self.assertNotIn("handover", kinds)

    def test_the_console_is_told_why_this_camera(self):
        engine = build()
        engine.set_shared_position(*pin(engine, 30.0), now=1000.0)
        snap = engine.snapshot()
        self.assertIn("nearest to the shared pin", snap["camera"]["chosen_because"])


class FreshnessTest(unittest.TestCase):
    def test_a_fresh_pin_drives_the_walker(self):
        engine = build()
        engine.set_shared_position(*pin(engine, 30.0), now=1000.0)
        engine.score(0.1, now=1005.0)
        snap = engine.snapshot(now=1005.0)
        self.assertEqual(snap["walker"]["position_source"], "shared")
        self.assertAlmostEqual(snap["walker"]["station_m"], 30.0, delta=1.0)
        self.assertTrue(snap["walker"]["shared"]["fresh"])

    def test_the_route_resumes_when_the_pin_is_stale(self):
        engine = build()
        engine.set_shared_position(*pin(engine, 30.0), now=1000.0)
        engine.score(0.1, now=1200.0)               # max_age_s is 60
        snap = engine.snapshot(now=1200.0)
        self.assertEqual(snap["walker"]["position_source"], "simulated")
        self.assertFalse(snap["walker"]["shared"]["fresh"])

    def test_no_pin_means_the_route(self):
        engine = build()
        self.assertEqual(engine.snapshot()["walker"]["position_source"], "simulated")


class WebhookLocationTest(unittest.TestCase):
    def payload(self, lat, lon):
        return json.dumps({"entry": [{"changes": [{"value": {"messages": [{
            "from": "918939928333", "id": "wamid.LOC", "type": "location",
            "location": {"latitude": lat, "longitude": lon, "name": "corner", "address": "Behala"},
        }]}}]}]}).encode()

    def test_a_shared_pin_gets_a_useful_reply(self):
        engine = build()
        channel = type("C", (), {"send_text": lambda self, to, text: True, "last_error": ""})()
        hook = Webhook(WhatsAppConfig(), channel=channel, chat=LlmChat(ChatConfig()),
                       state=engine.state.snapshot, secret="",
                       on_location=engine.set_shared_position)
        lat, lon = pin(engine, 30.0)
        code, out = hook.receive(self.payload(lat, lon), {})
        self.assertEqual(code, 200)
        answer = out["replies"][0]["answer"]
        self.assertIn("30 m along the corridor", answer)
        self.assertIn("30 m from the crossing", answer)
        self.assertIn("CAM-1 covers that stretch of road", answer)

    def test_a_pin_that_cannot_be_used_says_why(self):
        engine = build()
        channel = type("C", (), {"send_text": lambda self, to, text: True, "last_error": ""})()
        hook = Webhook(WhatsAppConfig(), channel=channel, chat=LlmChat(ChatConfig()),
                       state=engine.state.snapshot, secret="",
                       on_location=engine.set_shared_position)
        lat, lon = pin(engine, 30.0, offset_m=400.0)
        out = hook.receive(self.payload(lat, lon), {})[1]
        self.assertIn("could not use that location", out["replies"][0]["answer"])


if __name__ == "__main__":
    unittest.main()
