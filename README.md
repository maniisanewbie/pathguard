# RoadSafe: multi-camera pedestrian alert

A working proof for **Theme 2 (protecting two-wheeler riders and pedestrians)** of the
IIT Madras CoERS / PanIIT Road Safety Innovation Challenge 2027.

The idea, in the entrant's words: *an AI system that coordinates multiple traffic cameras to
alert pedestrians when a rogue vehicle is on the run or when someone is speeding.*

RoadSafe watches a stretch of road through two cameras, tracks every vehicle, measures its
speed against the road, decides whether it is a threat (wrong way, or speeding), and carries
that threat forward to the camera that covers the pedestrian crossing so the warning fires
**before** the vehicle arrives, not after it has passed.

---

## 1. Theme and problem

Theme 2: two-wheeler riders and pedestrians. In India in 2024, two-wheeler occupants were
46.2% and pedestrians 20.6% of road deaths, and people aged 18-45 were 66.1% of deaths
(CoERS / MoRTH figures as published on the challenge page).

The problem this addresses is not detection. It is **warning time**. A camera that sees a
speeding or wrong-way vehicle only where it is standing gives a pedestrian the two or three
seconds it takes that vehicle to cross the frame. By then the warning is useless. If the
same vehicle is followed across a network, the crossing can be warned while the vehicle is
still 100 metres away.

## 2. Solution overview

Two camera nodes over one stretch of road:

* **Upstream node (CAM-1)** detects, tracks and classifies every vehicle, measures its speed
  on a calibrated road axis, and tests two rules: wrong way, and speed above the configured
  limit.
* When a rule fires, the node publishes a **threat**: class, appearance signature, position
  along the road in metres, speed, and the time. The same node raises the crossing alert
  immediately, on prediction: it knows the distance to the crossing and the vehicle's speed,
  so the warning goes out while the vehicle is still 85-100 m away, about five seconds out.
  The handoff then **confirms** that warning and keeps it attached to the right vehicle.
* **Downstream node (CAM-2)**, which covers the pedestrian crossing, predicts where that
  vehicle should appear and when, and re-identifies it when it does. On a match the
  pedestrian alert fires: a full-width banner on the console, a signal board at the crossing,
  and an audible alarm.
* A **blind gap** sits between the two cameras. The vehicle disappears from view for about a
  second and a half and has to be re-found. That gap is what makes the handoff real work
  rather than one continuous view being relabelled.

![The console with a live pedestrian alert](docs/img/video_alert.jpg)

*The console, mid-run: the upstream camera has raised the alert on prediction (54 km/h, ETA
5.7 s, 88 m from the crossing) and the handoff has not yet confirmed it.*

## 3. How it works

```
video source -> detector (YOLOX-S, ONNX) -> per-camera tracker -> road-axis projection
             -> speed estimate -> rogue rules -> threat published (upstream)
                                              -> handoff matcher (downstream) -> alert
```

* **Detection.** YOLOX-S exported to ONNX, run through onnxruntime on CPU. No torch, no GPU.
  Vehicles (car, motorcycle, bus, truck, bicycle) and people (person) come out of the same
  pass.
* **Tracking.** Per-camera IoU tracker with constant-velocity prediction, so a track survives
  a missed detection for up to 8 frames.
* **Calibration.** A polyline down the carriageway with a station in metres at each vertex.
  Every ground point (bottom-centre of a box) is projected onto that polyline, giving
  `station_m` and a lateral offset. Speed is the least-squares slope of station against time
  over a 1.2 s window.
* **Rules.** Wrong way: motion against the lane direction sustained for 0.8 s above 8 km/h.
  Speeding: measured speed above the configured limit plus a tolerance.
* **Handoff.** The threat carries a 64-bin HSV histogram of the vehicle crop plus its
  predicted arrival window. The downstream node accepts a match when the appearance
  similarity is above the threshold, the vehicle is at least 5 m further along the road than
  it was when published, and it arrives within 0.4-8 s of the prediction.
* **Alert.** Fires on prediction from the upstream camera, with the measured speed and the
  ETA to the crossing line, and the number of pedestrians currently in the zone. The handoff
  upgrades it from PREDICTED to CONFIRMED. A threat that is only seen for the first time at
  the crossing is logged as a late confirmation and does not raise a warning, because a
  warning with half a second of lead is not a warning.

## 4. Setup and run

Run every command from the repository root. Tested on Python 3.10 with nothing installed
beyond a base interpreter.

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt     # numpy, opencv-python-headless, onnxruntime, gdown

python scripts/fetch_model.py       # 36 MB, YOLOX-S ONNX from OpenCV Zoo -> models/
python scripts/fetch_footage.py     # 676 MB, one hour of city traffic camera -> data/
```

`fetch_footage.py` pulls the file from the publisher's Google Drive folder (the City of
Bellevue Traffic Video Dataset) through `gdown`, which is why `gdown` is in the requirements.
It skips the download if `data/bellevue_noon.mp4` is already there. Budget a few minutes on a
slow connection; nothing else in the setup needs the network after these two downloads.

```bash
python -m roadsafe.cli run --config configs/demo.json --out out/demo.mp4 \
       --start 300 --seconds 60 --fps 10
```

That processes 60 seconds of footage at 10 frames per second and writes `out/demo.mp4` plus
`out/demo_events.json` with every threat, handoff and alert. `--start` is seconds into the
footage: the alerts in the video come from roughly 300-340 s, so a different `--start` shows
different traffic and may legitimately show no threat at all. Expect roughly 4-6 minutes on one
CPU core, well under a minute on a modern laptop. Raise `--fps` for smoother output, lower it
for speed; detection dominates either way.

Audio: if `ffmpeg` is on the PATH the alert tones are mixed into the MP4. Without it the run
still completes and prints `audio mux failed`, leaving a silent video. `ffmpeg` is not a
Python package and is not installed by `requirements.txt`.

```bash
python -m roadsafe.cli dashboard --config configs/demo.json   # http://127.0.0.1:8000
python -m unittest discover -s tests                          # 15 tests, no footage needed
```

The dashboard serves the same console as a live local page; it loops the clip. The unit tests
cover the calibration round-trip, the speed slope, tracker identity, the rules and the handoff
matcher, and they run without the model or the footage.

To rebuild the two-minute submission video from console frames:

```bash
python -m roadsafe.cli run --config configs/demo.json --out out/seg1.mp4 \
       --start 300 --seconds 40 --fps 8 --no-audio
python scripts/build_demo.py --console out/seg1.mp4 --out out/demo.mp4
```

`build_demo.py` lays out the organiser's structure literally: 20 s of the problem on real
footage, 40 s of the console with the alert firing, 30 s explaining each stage, and 30 s of
measured impact and limits. Every frame comes from this repository; nothing is mocked up.

To point it at two real cameras, give each camera its own `source` (file or RTSP URL) and its
own calibration. Nothing else changes: the pipeline groups cameras by source and decodes a
shared feed only once.

## 5. Data and components, with cost

| Item | What | Cost |
| --- | --- | --- |
| Footage | Bellevue Traffic Video Dataset, City of Bellevue, WA. Five pole-mounted city traffic cameras, 1280x720 30 fps, September 2017. Published for research use with the city's disclaimer. File used: `Bellevue_150th_Eastgate__2017-09-11_12-08-32.mp4`. | free |
| Detector | YOLOX-S ONNX, OpenCV Zoo export, Apache-2.0 | free |
| Runtime | OpenCV DNN / onnxruntime, numpy | free |
| Hardware | one laptop CPU core is enough; no GPU | none |

**Footage credit:** City of Bellevue, Washington, *Bellevue Traffic Video Dataset*
(github.com/City-of-Bellevue/TrafficVideoDataset), used under the terms published with the
dataset. No footage is redistributed in this repository; `scripts/fetch_footage.py`
downloads it from the publisher.

## 6. Results, including where it fails

What the demo shows, on real footage:

* vehicles detected and tracked in both cameras, with live speed in km/h;
* a threat published by the upstream camera with the rule that fired;
* the pedestrian alert raised on prediction while the vehicle is still ~85 m upstream;
* a **position match** at the downstream camera after the blind gap, which upgrades the alert
  from PREDICTED to CONFIRMED. This is a match on predicted position, arrival time and speed,
  not on identity: checked by eye on the rendered frames, the matched vehicle is not always
  the same one that raised the threat. Appearance re-identification is implemented and gated,
  but it does not yet discriminate between two dark vehicles seen at very different scales.
  Treat the confirmation as "a vehicle consistent with the threat arrived where and when
  predicted", and say so out loud in the video;
* the measured lead time: from the alert firing to the vehicle reaching the crossing line.
  In the 300-334 s window: TH-002 alert at ETA 5.0 s, confirmed 3.9 s later, crossed 4.7 s
  after the alert. TH-005 alert at ETA 7.2 s, confirmed 2.4 s later.

**Limits, stated plainly.**

1. **One camera, two zones.** The demo splits one wide fixed view into an upstream and a
   downstream zone with a real blind gap at the junction between them. It is a simulated
   camera network on real pixels, not two physical cameras. It proves the tracking, the
   rules, the handoff logic and the alert path; it does **not** prove cross-camera
   re-identification in the field, where viewpoint, exposure and background all change.
2. **Speed calibration is approximate.** The road axis was set from lane geometry and checked
   against through-traffic speeds. Expect ±20%. Treat the km/h as indicative; a real
   deployment would survey the calibration points or take the camera's calibration from the
   traffic authority. Wrong-way detection does not depend on this calibration.
3. **Demo threshold.** The demo sets the limit at 45 km/h, which is close to how this road
   actually runs, so the alerts you see are genuine outliers rather than everything. It is a
   config value, not a claim about the road's posted limit.
4. **Night, rain, glare.** Untested. The footage is dry daylight. Low-light detection on this
   model degrades sharply and the appearance histogram is far weaker under headlights.
5. **Occlusion.** A vehicle hidden behind a bus or a truck for more than 8 frames loses its
   track and gets a new id; the handoff then fails and the alert does not fire.
6. **Pedestrian counts.** People are detected with the same model, and the count is real: it
   reads zero in the clip used, because this intersection had nobody on the crossing. All
   three Bellevue cameras were scanned for a window with a person at a crossing and a clean
   threat; none exists in the footage downloaded. The few figures found are either a single
   person at the frame edge, walking under the pole, or too small to detect at the pipeline's
   scale. A busy Indian crossing would need a dedicated pedestrian model and a near-field
   camera, which is the deployment this is built for.
7. **No plates, no pursuit.** The system does not read number plates and does not attempt to
   follow a vehicle beyond the two nodes.

## 7. Demo and pitch links

* Demo video: [`docs/media/demo.mp4`](docs/media/demo.mp4), 2 minutes, built from the real
  console frames by `scripts/build_demo.py`. Nothing in it is mocked up.
* Live console: `python -m roadsafe.cli dashboard`, then http://127.0.0.1:8000
* Idea submission: the Theme 2 idea document filed with the entry.
* Evidence images in `docs/img/`: the corridor and calibration check (`corridor.jpg`), the
  console with a live alert (`video_alert.jpg`), and the identity check that shows the handoff
  is a position match and not identity (`handoff_identity_check.jpg`).

## 8. Who built what

* Team: Manikandan L, Irshaad, Aditi Ram, Safroon Nisha.
* Idea, problem definition and field context: the team.
* System design, pipeline, calibration, rules, handoff, console and this document: built by the
  team with AI-assisted development.
* Footage: City of Bellevue (see credit above).
