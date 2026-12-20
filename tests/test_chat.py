"""The bot's answers, against the same snapshot the pages render."""
import unittest

from pathguard.chat import OPERATOR, WALKER, answer

SNAPSHOT = {
    "t": 1797777000.5,
    "walker": {"station_m": 139.4, "state": "walking", "distance_to_crossing_m": 96.6},
    "camera": {"id": "CAM-1", "name": "Junction, upstream approach", "mode": "measured"},
    "cameras": [
        {"id": "CAM-1", "mode": "measured", "active": True, "vehicles": 5},
        {"id": "CAM-2", "mode": "measured", "active": False, "vehicles": 0},
    ],
    "risk": {"level": "warn", "message": "Vehicle 23 at 32 km/h, 6 m away - close to you"},
    "vehicles": [
        {"id": 23, "speed_kmh": 32.0, "gap_m": 6.0, "moving": True},
        {"id": 9, "speed_kmh": 0.0, "gap_m": 40.0, "moving": False},
    ],
    "alerts": [
        {"level": "watch", "camera": "CAM-1", "message": "Vehicle 9 at 18 km/h, 40 m away - conflict path (8.0 s)"},
        {"level": "warn", "camera": "CAM-1", "message": "Vehicle 23 at 32 km/h, 6 m away - close to you"},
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
