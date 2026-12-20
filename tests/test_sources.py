"""Sources: a recorded clip and a refreshing still behave like cameras."""
import http.server
import os
import tempfile
import threading
import unittest

import cv2
import numpy as np

from pathguard.config import SourceSpec
from pathguard.sources import open_source
from pathguard.sources.file import FileSource
from pathguard.sources.still import StillSource, fetch_image


def write_clip(path, frames=20, size=(64, 48), fps=10.0):
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), fps, size)
    for i in range(frames):
        img = np.full((size[1], size[0], 3), i * 8 % 255, dtype=np.uint8)
        writer.write(img)
    writer.release()


class FileSourceTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.path = os.path.join(self.tmp, "clip.avi")
        write_clip(self.path)

    def test_it_samples_at_the_target_rate_and_loops(self):
        source = FileSource(SourceSpec(kind="file", path=self.path, target_fps=5.0))
        frames = []
        for frame in source.frames():
            frames.append(frame)
            if len(frames) == 12:      # 10 in the clip, so this proves the loop
                break
        source.close()
        self.assertEqual(frames[0].image.shape[0], 48)
        self.assertGreater(frames[-1].t, frames[0].t)
        self.assertTrue(any(b.t < a.t for a, b in zip(frames, frames[1:])))  # wrapped

    def test_it_starts_where_it_is_told(self):
        source = FileSource(SourceSpec(kind="file", path=self.path, target_fps=5.0, start_s=1.0))
        first = next(source.frames())
        source.close()
        self.assertGreaterEqual(first.t, 1.0)

    def test_is_not_marked_live(self):
        source = FileSource(SourceSpec(kind="file", path=self.path))
        self.assertFalse(source.is_live)
        source.close()


class FactoryTest(unittest.TestCase):
    def test_file_kind_builds_a_file_source(self):
        tmp = tempfile.mkdtemp()
        path = os.path.join(tmp, "clip.avi")
        write_clip(path)
        source = open_source(SourceSpec(kind="file", path=path))
        self.assertIsInstance(source, FileSource)
        source.close()

    def test_still_kind_builds_a_still_source(self):
        source = open_source(SourceSpec(kind="still", url="http://127.0.0.1:1/none.jpg"))
        self.assertIsInstance(source, StillSource)
        self.assertTrue(source.is_live)


class StillSourceTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.mkdtemp()
        path = os.path.join(tmp, "cam.jpg")
        cv2.imwrite(path, np.full((36, 52, 3), 90, dtype=np.uint8))
        handler = lambda *a, **k: http.server.SimpleHTTPRequestHandler(*a, directory=tmp, **k)
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def test_a_still_decodes_into_a_frame(self):
        source = StillSource(
            SourceSpec(kind="still", url=f"http://127.0.0.1:{self.port}/cam.jpg", poll_s=0.01)
        )
        frame = next(source.frames())
        self.assertEqual(frame.image.shape, (36, 52, 3))
        self.assertEqual(source.failures, 0)

    def test_a_broken_url_raises_instead_of_returning_junk(self):
        with self.assertRaises(Exception):
            fetch_image("http://127.0.0.1:1/none.jpg", timeout_s=1.0)


class DeadSourceTest(unittest.TestCase):
    """A camera whose source raises must say so, not go quiet."""

    def test_a_raising_source_is_recorded_on_the_camera(self):
        import time
        from pathguard.config import load_config
        from pathguard.engine import CameraWorker
        from pathguard.sources import CameraSource

        class Boom(CameraSource):
            kind = "stream"

            def __init__(self):
                self.spec = None

            @property
            def label(self):
                return "boom"

            def frames(self):
                raise RuntimeError("stream died at open")

            def close(self):
                pass

        cfg = load_config("configs/urban_junction.json")
        cam = cfg.cameras[0]
        worker = CameraWorker(cfg, cam, source=Boom())
        worker.start()
        for _ in range(50):
            if worker.state.source_error:
                break
            time.sleep(0.02)
        worker.stop()
        self.assertIn("stream died at open", worker.state.source_error)


if __name__ == "__main__":
    unittest.main()


class SourceErrorVisibleTest(unittest.TestCase):
    """The container has no log destination, so the state has to carry the reason."""

    def test_a_streams_last_error_reaches_the_state(self):
        from pathguard.config import load_config
        from pathguard.engine import Engine
        from pathguard.sources import CameraSource

        class Quiet(CameraSource):
            kind = "stream"

            def __init__(self):
                self.spec = None
                self.last_error = "open failed: the stream would not open"

            @property
            def label(self):
                return "quiet"

            def frames(self):
                return iter(())

            def close(self):
                pass

        cfg = load_config("configs/urban_junction.json")
        engine = Engine(cfg, sources={"CAM-1": Quiet()})
        cam = engine.snapshot(now=1000.0)["camera"]
        self.assertIn("open failed", cam["source_error"])
