# Results, and where it fails

Measured on a laptop CPU (no GPU), footage `150th Ave NE at Eastgate`,
11 Sep 2017 12:08, sampling about 6 frames per second of footage.

## What works

| Thing | Result |
| --- | --- |
| Detection and tracking | 5-12 vehicles in view at once, ids stable while a vehicle stays in frame |
| Speed | within about 10% of the true speed for vehicles near the calibrated lanes; the unit test pins a known 10 m/s track to 10 m/s +- 1.5 |
| Warning lead time | 3.0-4.1 s between the alert on the phone and the vehicle reaching the walker |
| Escalation | clear -> watch -> warn -> danger, logged once per level change, never logged on recovery |
| One verdict per moment | the frame, the phone and the console all read the same held risk, so they cannot disagree |
| Tests | 55, run with `python -m unittest discover -s tests -t .` |

## What fails, and what it means

- **Night, rain, spray.** The detector is trained on daylight. At night a dark
  car against a dark road is missed, and a missed vehicle is a missed alert.
- **Occlusion.** A vehicle behind a bus or a tree gets no track, so it gets no
  speed and no warning.
- **Number plates.** Not read. There is no identity in this system, only
  position, speed and time.
- **Vehicles far from the calibrated lanes.** The road axis is calibrated on the
  through lanes. A vehicle 60 m to the side of the axis is rejected rather than
  scored, because its speed error grows with distance from the axis.
- **Stills.** A refreshing still image cannot produce a speed. The adapter runs,
  and the console says the feed is a still.
- **The walker is a route model, not a phone GPS.** The walker's position comes
  from the configured route and walking speed, and the coordinates are stepped
  along the road bearing. The phone page is exactly what a GPS feed would drive,
  but in this build the GPS is simulated. This is the largest honest gap.
- **One camera.** The demo watches one camera. Cross-camera handoff is not part
  of this loop.
