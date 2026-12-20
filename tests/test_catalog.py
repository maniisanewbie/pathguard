"""The public camera catalog: what it holds, what it picks, and what it refuses to claim."""
import json
import os
import tempfile
import unittest

import numpy as np

from pathguard.catalog import Catalog, Entry, metres_between
from pathguard.chat import WALKER, LlmChat, answer, facts
from pathguard.config import ChatConfig, WhatsAppConfig, load_config
from pathguard.detection import Detection
from pathguard.engine import Engine
from pathguard.geometry import station_to_latlon
from pathguard.sources import CameraSource
from pathguard.webhook import Webhook

LAT, LON, BEARING = 22.5726, 88.3639, 90.0


class FakeSource(CameraSource):
    kind = "file"

    def __init__(self, spec=None):
        self.spec = spec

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
        return [Detection(90.0, 150.0, 110.0, 190.0, 0.9, 2, "car")]


def catalog_file(entries):
    tmp = tempfile.mkdtemp()
    path = os.path.join(tmp, "catalog.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"source": "test source", "licence": "test licence",
                   "cameras": entries}, fh)
    return path


def build(catalog_entries):
    tmp = tempfile.mkdtemp()
    os.makedirs(os.path.join(tmp, "configs"), exist_ok=True)
    cat = catalog_file(catalog_entries)
    cfg = {
        "detector": {"model": "unused.onnx"},
        "catalog": cat,
        "cameras": [{
            "id": "CAM-1", "name": "demo camera",
            "source": {"kind": "file", "path": "unused.mp4"},
            "crop": [0, 0, 200, 200], "covers_m": [0, 50],
            "lat": LAT, "lon": LON,
            "road": {"points": [[100, 0], [100, 200]], "stations": [0, 100], "bearing_deg": BEARING},
        }],
        "walker": {"start_m": 10.0, "speed_mps": 1.0, "crossing_m": 60.0,
                   "route_start_m": 0.0, "route_end_m": 100.0},
        "risk": {"danger_s": 3.0, "warn_s": 5.5, "watch_s": 9.0},
        "location": {"max_age_s": 60.0, "max_offset_m": 50.0},
    }
    path = os.path.join(tmp, "configs", "test.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh)
    loaded = load_config(path)
    engine = Engine(loaded, sources={"CAM-1": FakeSource()}, detector=FakeDetector())
    engine.workers["CAM-1"].state.frames = 5
    return engine


LONDON = {"id": "tfl-00001.07450", "name": "Piccadilly Circus", "lat": 51.5096, "lon": -0.13484,
          "url": "https://example.invalid/cam.jpg", "kind": "still", "poll_s": 30}
FAR = {"id": "tfl-99999.00001", "name": "Somewhere else", "lat": 51.5200, "lon": -0.2000,
       "url": "https://example.invalid/other.jpg", "kind": "still", "poll_s": 30}
# A camera that publishes consecutive frames, 900 m from the London pin.
VIDEO = {"id": "cam-video-1", "name": "Video camera", "lat": 51.5177, "lon": -0.13484,
         "url": "https://example.invalid/stream.mjpg", "kind": "stream", "poll_s": 0.2}


class CatalogFileTest(unittest.TestCase):
    def test_the_repository_catalog_loads_with_its_licence(self):
        catalog = Catalog.load("configs/camera_catalog.json")
        self.assertGreaterEqual(len(catalog), 40)
        self.assertIn("Transport for London", str(catalog.meta.get("source")))
        self.assertIn("TfL", str(catalog.meta.get("licence")))

    def test_the_demo_cameras_are_in_the_catalog_as_files(self):
        catalog = Catalog.load("configs/camera_catalog.json")
        kinds = {e.kind for e in catalog.entries}
        self.assertIn("file", kinds)
        self.assertIn("still", kinds)

    def test_the_nearest_camera_is_the_nearest(self):
        catalog = Catalog([Entry(**LONDON), Entry(**FAR)])
        entry, distance = catalog.nearest(51.5096, -0.1349)
        self.assertEqual(entry.id, "tfl-00001.07450")
        self.assertLess(distance, 50)

    def test_distance_is_in_metres(self):
        self.assertAlmostEqual(metres_between(51.5, -0.13, 51.5, -0.13), 0.0, places=3)


class AdoptionTest(unittest.TestCase):
    def test_a_pin_far_from_the_config_cameras_adopts_a_catalog_camera_that_can_measure(self):
        engine = build([LONDON, VIDEO])
        result = engine.set_shared_position(51.5096, -0.13484, now=1000.0)
        self.assertTrue(result["placed"], result)
        self.assertTrue(result.get("catalog"))
        self.assertEqual(result["camera"], "cam-video-1")
        self.assertEqual(engine.state.active_camera_id, "cam-video-1")
        self.assertIn("covers the road there, not the person", result["reason"])

    def test_a_still_camera_is_never_the_watching_camera(self):
        engine = build([LONDON])
        result = engine.set_shared_position(51.5096, -0.13484, now=1000.0)
        self.assertFalse(result["placed"], result)
        self.assertIn("cannot measure speed", result["reason"])
        self.assertIn("single still every 30 s", result["reason"])
        self.assertIn("no consecutive frames to track", result["reason"])
        self.assertEqual(engine.state.active_camera_id, "CAM-1")
        self.assertNotIn("tfl-00001.07450", engine.state.extra)

    def test_a_still_pin_names_the_nearest_camera_that_can_measure(self):
        engine = build([LONDON, VIDEO])
        result = engine.set_shared_position(51.5096, -0.13484, now=1000.0)
        self.assertTrue(result["placed"], result)
        self.assertEqual(result["camera"], "cam-video-1")
        self.assertIn("tfl-00001.07450 Piccadilly Circus cannot measure speed", result["reason"])
        self.assertIn("using the nearest camera that can", result["reason"])

    def test_an_adopted_catalog_camera_says_its_speeds_are_estimates(self):
        engine = build([VIDEO])
        engine.set_shared_position(51.5096, -0.13484, now=1000.0)
        cam = engine.snapshot(now=1001.0)["camera"]
        self.assertTrue(cam["uncalibrated"])
        self.assertTrue(cam["speed_is_estimate"])

    def test_a_catalog_camera_that_has_not_fetched_is_unreachable_not_watching(self):
        engine = build([VIDEO])
        engine.set_shared_position(51.5096, -0.13484, now=1000.0)
        snap = engine.snapshot(now=1001.0)
        row = [c for c in snap["catalog"]["cameras"] if c["id"] == "cam-video-1"][0]
        self.assertEqual(row["status"], "unreachable")     # no frame has arrived
        self.assertFalse(snap["camera"]["live"])
        self.assertTrue(snap["camera"]["uncalibrated"])
        self.assertIsNone(snap["camera"]["fetched_at"])

    def test_a_pin_in_the_sea_is_refused_with_the_distance_to_the_nearest_camera(self):
        engine = build([LONDON, FAR])
        result = engine.set_shared_position(0.0, 0.0, now=1000.0)     # Gulf of Guinea
        self.assertFalse(result["placed"], result)
        self.assertIn("no camera covers that point", result["reason"])
        self.assertIn("km away", result["reason"])
        self.assertIsNone(engine.state.shared)
        self.assertNotIn("tfl-00001.07450", engine.state.extra)

    def test_a_pin_seven_thousand_km_from_every_camera_is_refused(self):
        engine = build([LONDON])
        result = engine.set_shared_position(-33.8688, 151.2093, now=1000.0)   # Sydney
        self.assertFalse(result["placed"], result)
        self.assertGreater(result["nearest_m"], 7_000_000)
        self.assertIn("no camera covers that point", result["reason"])
        self.assertIn("past the 2.0 km a pedestrian's pin may reach", result["reason"])
        self.assertEqual(engine.state.active_camera_id, "CAM-1")

    def test_a_still_is_listed_as_unable_to_measure_speed(self):
        engine = build([LONDON])
        rows = engine.snapshot(now=1000.0)["catalog"]["cameras"]
        row = [c for c in rows if c["id"] == "tfl-00001.07450"][0]
        self.assertEqual(row["status"], "still image, cannot measure speed")

    def test_the_summary_carries_the_count_and_the_source(self):
        engine = build([LONDON, FAR])
        summary = engine.snapshot(now=1000.0)["catalog"]
        self.assertEqual(summary["count"], 2)
        self.assertEqual(summary["source"], "test source")
        self.assertEqual(len(summary["cameras"]), 2)


class UncalibratedReplyTest(unittest.TestCase):
    """A catalog camera has no metre scale on our corridor, so the reply carries none."""

    def payload(self, lat, lon):
        return json.dumps({"entry": [{"changes": [{"value": {"messages": [{
            "from": "918939928333", "id": "wamid.LOC", "type": "location",
            "location": {"latitude": lat, "longitude": lon, "name": "corner", "address": ""},
        }]}}]}]}).encode()

    def hook(self, engine):
        channel = type("C", (), {"send_text": lambda self, to, text: True, "last_error": ""})()
        return Webhook(WhatsAppConfig(), channel=channel, chat=LlmChat(ChatConfig()),
                       state=engine.snapshot, secret="",
                       on_location=engine.set_shared_position)

    def test_a_catalog_camera_reply_has_no_corridor_metres_or_countdown(self):
        engine = build([VIDEO])
        out = self.hook(engine).receive(self.payload(51.5096, -0.13484), {})[1]
        reply = out["replies"][0]["answer"]
        self.assertNotIn("along the corridor", reply)
        self.assertNotIn("from the crossing", reply)
        self.assertIn("covers the road at that point, not you", reply)
        self.assertIn("No metre reading and no countdown", reply)
        self.assertIn("cam-video-1 Video camera", reply)

    def test_an_uncalibrated_camera_that_has_no_frame_says_so_instead_of_counting(self):
        engine = build([VIDEO])
        out = self.hook(engine).receive(self.payload(51.5096, -0.13484), {})[1]
        reply = out["replies"][0]["answer"]
        self.assertIn("No frame has arrived from it yet", reply)
        self.assertNotIn("vehicles in the frame", reply)

    def test_where_am_i_does_not_invent_metres_for_an_uncalibrated_camera(self):
        engine = build([VIDEO])
        engine.set_shared_position(51.5096, -0.13484, now=1000.0)
        snap = engine.snapshot(now=1001.0)
        reply = answer("where am i", snap, WALKER)
        self.assertNotIn("along the route", reply)
        self.assertIn("not calibrated", reply)

    def test_a_pin_on_a_still_camera_says_it_cannot_measure_speed(self):
        engine = build([LONDON])
        out = self.hook(engine).receive(self.payload(51.5096, -0.13484), {})[1]
        reply = out["replies"][0]["answer"]
        self.assertIn("cannot measure speed", reply)
        self.assertIn("single still every 30 s", reply)
        self.assertIn("no camera in the catalog can measure speed", reply)

    def test_a_calibrated_pin_still_speaks_in_metres(self):
        engine = build([VIDEO])
        lat, lon = station_to_latlon(30.0, 0.0, LAT, LON, BEARING)
        out = self.hook(engine).receive(self.payload(lat, lon), {})[1]
        reply = out["replies"][0]["answer"]
        self.assertIn("30 m along the corridor", reply)
        self.assertIn("30 m from the crossing", reply)


class SwitchBackTest(unittest.TestCase):
    """A pin that arrives while a catalog camera is watching must not break the webhook."""

    def payload(self, lat, lon):
        return json.dumps({"entry": [{"changes": [{"value": {"messages": [{
            "from": "918939928333", "id": "wamid.LOC", "type": "location",
            "location": {"latitude": lat, "longitude": lon, "name": "corner", "address": ""},
        }]}}]}]}).encode()

    def hook(self, engine):
        channel = type("C", (), {"send_text": lambda self, to, text: True, "last_error": ""})()
        return Webhook(WhatsAppConfig(), channel=channel, chat=LlmChat(ChatConfig()),
                       state=engine.snapshot, secret="",
                       on_location=engine.set_shared_position)

    def test_a_pin_after_an_adopted_catalog_camera_answers_and_switches(self):
        engine = build([VIDEO])
        hook = self.hook(engine)
        # first pin: far away, so a catalog camera is adopted
        first = hook.receive(self.payload(51.5096, -0.13484), {})
        self.assertEqual(first[0], 200)
        self.assertEqual(engine.state.active_camera_id, "cam-video-1")
        # second pin: on the calibrated corridor, so the camera changes back
        lat, lon = station_to_latlon(30.0, 0.0, LAT, LON, BEARING)
        second = hook.receive(self.payload(lat, lon), {})
        self.assertEqual(second[0], 200)          # used to raise ConfigError -> 502
        self.assertEqual(engine.state.active_camera_id, "CAM-1")
        self.assertEqual(engine.state.handoffs[-1]["from"], "cam-video-1")
        self.assertIn("30 m along the corridor", second[1]["replies"][0]["answer"])


class ChatCatalogTest(unittest.TestCase):
    def snapshot(self, engine):
        return engine.snapshot(now=1000.0)

    def test_a_nearby_cameras_question_is_answered_from_the_catalog(self):
        engine = build([LONDON, FAR])
        reply = answer("which cameras are near me", self.snapshot(engine), WALKER)
        self.assertIn("2 cameras in the catalog", reply)
        self.assertIn("tfl-00001.07450", reply)

    def test_the_nearest_camera_question_names_it(self):
        engine = build([LONDON, FAR])
        reply = answer("what is the nearest camera", self.snapshot(engine), WALKER)
        self.assertIn("Piccadilly Circus", reply)

    def test_an_unknown_camera_is_not_invented(self):
        engine = build([LONDON])
        reply = answer("what about camera xyz-42", self.snapshot(engine), WALKER)
        self.assertIn("do not have a camera", reply)

    def test_can_you_see_me_says_the_camera_sees_the_road(self):
        engine = build([LONDON])
        reply = answer("can you see me", self.snapshot(engine), WALKER)
        self.assertIn("not you", reply)
        self.assertIn("covers the road", reply.lower())

    def test_the_model_context_carries_the_catalog(self):
        engine = build([LONDON, FAR])
        carried = facts(self.snapshot(engine), WALKER)
        self.assertEqual(carried["catalog"]["count"], 2)
        self.assertEqual(carried["catalog"]["cameras"][0]["id"], "tfl-00001.07450")
        self.assertIn("status", carried["catalog"]["cameras"][0])


if __name__ == "__main__":
    unittest.main()
