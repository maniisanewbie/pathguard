# PathGuard

**The pedestrian's side of road safety.** A walker's phone knows where they are.
The traffic camera watching that stretch of road knows what is coming. PathGuard
puts the two together and tells the walker, in seconds, when a vehicle is going
to reach them.

Built for the IIT Madras CoERS / PanIIT **Road Safety Innovation Challenge 2027**,
theme: **"Protecting Two-Wheeler Riders and Pedestrians"**.

**The safety outcome, first:** a pedestrian crossing at a busy urban junction,
or walking the last stretch of footpath to reach it, gets a warning on their own
phone, in seconds, when a vehicle near them is closing, speeding, coming the
wrong way, drifting towards them, running dark, or simply too close. The point
is not to measure traffic. It is to give the person in the road the few seconds
in which they can still step back, stop, or wait. Traffic cameras are the sensor this uses, not the thing it produces.

---

## 1. The problem

The road this is built for is an **urban junction in an Indian city**: a
signalised chowk, or an uncontrolled crossing where people cross all day. The
footpath is there, but at the corner it is blocked, occupied or broken: a parked
van, a stall, a stretch of paving dug up and left. So people step off the kerb
and into the carriageway to get around it, and the crossing they use is the one
the traffic is turning across.

The traffic is dense and mixed - two-wheelers filtering, autos, buses, cars, all
close together - and the dangerous moves come out of that density: a vehicle
turning across the crossing, a vehicle jumping the signal, a two-wheeler passing
the queue on the inside.

A pedestrian there is the most exposed road user and has the least information.
A camera at the junction already sees the vehicle that is about to reach them;
the walker, looking at a phone or at the far kerb, does not. Speed cameras and
red-light cameras punish a driver *after* the event. PathGuard is aimed at the
gap before it: the few seconds in which the person in the road can still act.

The coverage argument is the reason this shape of problem is worth solving with
cameras. Between junctions there is nothing to watch. At a junction, a chowk or
a crossing there is a camera, a pole and a power supply already, because that is
where the traffic is counted, the signals run and the police look. PathGuard
uses the cameras that exist where people actually cross.

## 2. The solution

One loop, four steps:

1. **Where is the walker?** Position along the corridor, in metres, from a route
   model (a phone GPS fix in the field).
2. **Which camera is watching them?** The camera whose stretch of the corridor
   contains the walker's position, with its own surveyed road geometry. When they
   walk out of one camera's stretch and into the next, the handover is recorded
   and the next camera takes over - it has been watching all along.
3. **What is coming?** Vehicles in that camera's view are tracked, projected onto
   the road axis, and measured in metres and metres per second.
4. **How dangerous is what is coming?** Several signals, each of which can raise
   an alert on its own: a conflict path (with the honest seconds-to-conflict
   number), closing faster than the road expects, coming the wrong way, drifting
   towards the walker, running without lights at night, or simply being close.
   The worst signal sets the level and names itself, so the phone can say why.

The alert is a banner and a tone on the walker's own screen, sized so it can be
read at a glance from arm's length.

## 3. How it works

```
   traffic camera                 road axis (surveyed, in metres)
        |                                   |
        v                                   v
  +-----------+   boxes    +-----------+  station   +-----------+   m/s
  | detection | ---------> | tracking  | ---------> |  speed    | ------+
  |  (YOLOX)  |            |  (IoU)    |            | (window)  |       |
  +-----------+            +-----------+            +-----------+       |
                                                                        v
  +-----------+   station, speed    +----------------+            +-----------+
  |  walker   | ------------------> |  risk scoring  | <--------- | vehicles  |
  |  route    |                     |  gap / speed   |            | in view   |
  +-----------+                     +----------------+            +-----------+
                                            |
                                            v
                              seconds to conflict, one level
                                            |
                          +-----------------+-----------------+
                          v                                   v
                  +---------------+                   +---------------+
                  | phone page    |                   | console       |
                  | banner + tone |                   | camera + state|
                  +---------------+                   +---------------+
```

**Calibration.** A full homography needs four surveyed points and a flat road.
PathGuard uses a 1-D road axis instead: a polyline along the carriageway with a
station in metres at each vertex. An image point projects onto the polyline, and
the fraction along it gives a station. That needs a handful of points, survives
the fisheye edges of a traffic camera, and is what makes "36 metres behind you"
a real number rather than a guess.

**Speed.** The slope of station against time over a 1.2 s window, not a
frame-to-frame difference: box jitter of a few pixels would otherwise read as
tens of km/h.

**Risk.** `seconds = gap / closing speed` is the honest number and the one the
phone shows large, but it is no longer the gate: a rogue vehicle near the walker
is enough on its own. The ladder takes the worst signal:

| Signal | Measured from the image | Level when it fires |
| --- | --- | --- |
| conflict path | gap and closing speed | danger <= 3 s, warn <= 5.5 s, watch <= 9 s |
| speeding | speed against the road's expected speed | warn at 1.5x, watch at 1.2x |
| wrong way | direction along the road axis | danger within 40 m, else warn |
| drifting towards you | lateral speed towards the walker's line | warn close in, else watch |
| no lights | brightness inside the vehicle box on a dark frame | watch |
| close to you | distance, whatever the heading | danger <= 4 m, warn <= 10 m |

The levels a conflict path maps to are still times, so they mean the same thing
at 30 km/h and at 80:

| Level | Seconds to conflict | On the phone |
| --- | --- | --- |
| clear | more than 9 | "Clear", green |
| watch | 9 to 5.5 | vehicle approaching, amber |
| warn | 5.5 to 3 | conflict predicted, orange |
| danger | 3 or less | "stop and wait", red |

Because the levels are times, they mean the same thing at 30 km/h and at 80.

**Camera sources behind one interface.** A local video file, a live video stream
(MJPEG/HLS/RTSP) and a refreshing still image all satisfy the same contract, so
the loop does not know which it is looking at. The config names the kind; the
console prints it.

## 4. Setup and run

Requires Python 3.10 or newer. Detection, tracking, speed and the six signals
run on the CPU with no GPU, no account and no key, and the demo clip and the
model are in the repository. The one optional piece that can use a key is the
chat layer described in section 7: it is off by default, and without a key the
chat answers from templates instead.

This path was verified by cloning the repository into an empty directory, with no
network beyond the clone, and following only these steps.

```bash
git clone https://github.com/maniisanewbie/roadsafe
cd roadsafe
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m pathguard run --config configs/urban_junction.json
```

If `models/yolox.onnx` is not in your copy, run `python scripts/fetch_model.py`
once before the command above; it downloads the 35 MB model and nothing else.

Then open:

- **front page** http://127.0.0.1:8090/ - the recorded walkthrough from the
  repository, and the two views below it
- **walker's phone** http://127.0.0.1:8090/phone
- **operator console** http://127.0.0.1:8090/console

The front page also lists what is in view right now: one row per tracked
vehicle with the type the detector gave it, its id and its estimated speed,
stacked on a phone and side by side on a desktop. The type is the detector's
own class - two-wheeler, car, truck, bus - and nothing is inferred past that, so
a car that might be an auto-rickshaw is reported as a car rather than guessed
at. The console and the phone page render the same snapshot the chat answers from,
so a question in the chat and the screen cannot disagree. The film on the front
page is served from `docs/media/demo.mp4`, the same file in this repository, not
a second copy.

The clip in the repository is the 40 s junction window the road axis was
calibrated against, and it loops. For the full source recording, or a different
model, `scripts/fetch_footage.py` (676 MB) and `scripts/fetch_model.py` still
work; neither is needed to run the demo.

Check that the configured live feeds load:

```bash
python -m pathguard check --config configs/urban_junction.json
```

Add a junction, from a clip and a traced road axis:

```bash
python -m pathguard calibrate --clip new.mp4 --frame-out frame.png
python -m pathguard calibrate --clip new.mp4 --points points.json --id CAM-3 --name "New chowk"
```

Run the tests:

```bash
python -m unittest discover -s tests -t .
```

## 5. What it is built from, and what it costs

| Part | What | Cost |
| --- | --- | --- |
| Camera footage | Statens vegvesen road cameras, E6 Midtskog and Vingnes (NLOD 1.0); Caltrans CCTV, I-80 and US-50 (public domain); City of Bellevue Traffic Video Dataset, `150th Ave NE at Eastgate`, 11 Sep 2017 12:08 | free |
| Detection model | **YOLOX-S**, ONNX export from the OpenCV Zoo model zoo (`object_detection_yolox_2022nov.onnx`), 35 MB, Apache-2.0, fetched by `scripts/fetch_model.py` | free |
| Runtime | Python 3.10, numpy, OpenCV, onnxruntime | free |
| Hardware | one laptop, CPU only | already owned |
| Hosting | none. Runs on localhost; nothing is deployed | free |

Only real traffic and security cameras are used as camera sources: municipal
and road-authority cameras with a reuse licence. Stock videography is never
presented as camera footage; where it appears at all it is human context in the
recorded demo, and it is labelled as such. Every qualifying camera we have is
outside India, which is the honest consequence of that rule.

Credits and licences for every clip, model and feed are in
[`docs/credits.md`](docs/credits.md).

The footage the demo runs on is a **US junction from a public traffic camera**
(City of Bellevue, `150th Ave NE at Eastgate`, 11 Sep 2017). The geometry, the
walking route and the thresholds are configured for an Indian urban crossing;
the clip is what a camera at such a crossing would see, not a picture of one.

Total spend: **zero**.

The public feeds we checked, their terms, and which are live video versus stills
are in [`docs/sources.md`](docs/sources.md). Measured results and the failure
cases are in [`docs/results.md`](docs/results.md).

## 6. Results, and where it fails

Working: detection and tracking of 5-12 vehicles at once, speeds within about
10% for vehicles near the calibrated lanes, and **3.0-4.1 seconds of warning**
before a vehicle reaches the walker, measured on real traffic.

Failing, in the order that matters:

- **Night, rain and spray.** The detector is trained on daylight; a missed
  vehicle is a missed alert.
- **Occlusion.** A vehicle behind a bus gets no track and no warning.
- **No plates, no identity.** Position, speed and time only.
- **Vehicles far from the calibrated lanes** are rejected rather than scored.
- **A speed that cannot be true is not shown.** Above twice the road's expected speed the
  track reads as unreadable: no number, no countdown, no speeding signal. A box that jumps
  between frames can otherwise report a number no vehicle on that road could hold.
- **Refreshing stills cannot produce a speed.** The adapter runs; the console
  says the feed is a still.
- **The walker's position comes from a shared WhatsApp pin, or from the simulated
  route.** While a pin is fresh (120 s by default) the walker's station comes
  from that pin, projected onto the calibrated road axis, and the simulated route
  stops driving the marker; when the pin is stale or absent the route takes over.
  The console and the phone both say which one is in use, because that is the
  difference between a demo and a product. Continuous live-location sharing is
  **unverified**: a single shared pin is what this build handles, and repeated
  location messages are treated as updates if they arrive.
- **Both demo cameras watch the same junction.** The corridor is two cameras
  over one stretch of road, and the handover between them is real, but it is the
  same scene from a second crop rather than two different places. A deployment
  puts the same code on two real cameras on two stretches of the same road.
- **The footage is not an Indian junction.** It is a US junction from a public
  traffic camera. The geometry, the walking route and the thresholds are
  configured for an Indian urban crossing, but the road and the vehicles in
  frame are American, and the mix of traffic is not the mix this is built for.
- **The banner outlives the risk on purpose.** A raised level stays on the phone for at least
  3.5 s so it can be read, and a higher level interrupts it. The hold is display only; the
  risk, the level changes and the alert history underneath are unchanged.
- **The signals are not equally solid.** Conflict path, speeding, wrong way and
  proximity are measured from the image and from the calibration. "No lights" is
  a brightness test on a dark frame, and drifting needs a lateral speed, which is
  the noisiest thing here. `docs/results.md` says which is which.

**How much of the junction it actually sees.** The detector is YOLOX-S on a
640 input, and on this night footage it misses more than it finds if it is
asked politely. The settings were chosen by measurement, not by taste:
`scripts/eval_clip.py` runs the real camera loop over the clip and counts what
the page would show. On 140 sampled frames of the Bandung clip, the earlier
settings (0.28 confidence, one NMS across all classes, vehicles hidden until
their speed was known) put 0.40 vehicles in view on average, never more than 2,
with 88 frames showing none and 7 distinct ids over the run. The settings in
`configs/urban_junction_bandung.json` now (0.15 confidence, NMS per class,
vehicles listed as soon as they are tracked) put 1.61 in view on average, up to
9, 56 frames showing none - and that is the footage itself, whose lights are
red and road empty for the last half of the clip - with 25 distinct ids. The
classes come from the same head: cars and trucks are found at this resolution,
two-wheelers mostly are not, so a two-wheeler that is found is reported as one
and the rest are simply not claimed. Per-class NMS is the setting that matters
most in this frame: a two-wheeler and a car overlap, and one NMS across all
classes deletes one of them.

Full detail: [`docs/results.md`](docs/results.md).

## 7. Alerts on WhatsApp (built, off by default)

The phone page is the warning. WhatsApp is a second way to receive the same
one, for a walker who has the page closed. It ships in this repository and it
is switched off: nothing is sent unless a config sets `whatsapp.enabled` to
true, and the Cloud API token is read from the environment at run time
(`PATHGUARD_WHATSAPP_TOKEN` unless the config names another variable), never
from the repository. The hosted demo and a default checkout send nothing.

```json
"whatsapp": {
  "enabled": true,
  "phone_number_id": "<Cloud API phone number id>",
  "to": "+91XXXXXXXXXX",
  "min_interval_s": 20
}
```

With it on, each alert level change produces one message carrying the same
sentence the page shows - "PathGuard WARN: Vehicle 23 at 32 km/h, 6 m away -
close to you". It is rate limited to one message per `min_interval_s`, and an
alert held back by that limit is the worst level seen while it waited, so a
danger is never lost to the limit. A send that fails, or a missing token, is
recorded and swallowed: the page alert, the console and the alert log are
already written by then and never wait on Meta. `python -m pathguard run`
prints one line at startup saying whether the channel is off, on, or on with no
token.

Both directions can be answered in the walker's own words by a small language
model, if a key is configured: `chat.enabled` plus `OPENAI_API_KEY` (or whatever
`chat.token_env` names). It is optional and off by default, the model is
`gpt-4o-mini` unless the config names another, the timeout is 4 s, the reply is
capped at 120 tokens, and the model is given the live state as structured facts
- the walker's position, the risk level and sentence, which signals fired, every
vehicle in view with its id, speed, gap and offset, and the last alerts - never
a transcript of the conversation. A question about a vehicle that is not in view
gets "not in view", not an invention. Per-sender rate limited, and on any error,
timeout, empty reply or missing key it falls back to the templated answers, so
the chat cannot fail because the model did.

The other direction is the same channel: the walker can ask in the chat what
the page shows, and an operator can ask what the junction is doing. Both answers
come from the same snapshot the console and the phone page render, so a chat
answer and the screen cannot disagree. The walker's questions are where they
are, how far the crossing is, which camera is watching, what vehicles are near,
what types are in view, how many of one type there are, how fast one of them is,
and the last alerts; the operator's are what the junction is doing now, which
cameras are active, what is in view and what fired. The answering is in
`pathguard/chat.py` and is covered by tests; a question it cannot answer gets
the list of what it can, never a guess.

The console and the phone page stay: the bot is the delivery, the page is the
operator view and what the recorded demo shows.

The inbound side is `POST /webhook`, in the same process as the pages:

- **GET `/webhook`** is Meta's subscription handshake. It echoes
  `hub.challenge` when `hub.verify_token` matches `whatsapp.verify_token` in the
  config, and answers 403 otherwise. With no verify token configured, every
  subscription attempt is refused.
- **POST `/webhook`** takes a Cloud API message payload. If
  `PATHGUARD_WHATSAPP_APP_SECRET` is set, the `X-Hub-Signature-256` header must
  match an HMAC of the raw body or the request is refused; with no secret set
  the check is skipped, which is what makes a local test possible. Each text
  message is answered from the live state and the reply goes out through the
  same Cloud API send path the alerts use.
- A reply that cannot be delivered - no token, no network, Meta refusing - is
  logged and reported in the response body with `delivered: false`. It is never
  a 500, because Meta retries a 500 and a repeated answer is worse than a
  missing one.

Deployed, the URL Meta needs is
`https://pathguard-demo.happystone-8e2cd24c.koreacentral.azurecontainerapps.io/webhook`.
Locally it is `http://127.0.0.1:8090/webhook`.

The environment it reads, none of which is in the repository:
`PATHGUARD_WHATSAPP_TOKEN` (Cloud API access token),
`PATHGUARD_WHATSAPP_APP_SECRET` (app secret, for the signature),
`OPENAI_API_KEY` (only if the chat layer is switched on).

Prove it without Meta, on one machine:

```bash
python -m pathguard run --config configs/urban_junction.json --port 8090
python scripts/simulate_webhook.py --ask "where am i" --ask "what vehicles are coming"
```

That posts the same JSON shape Meta posts to the app's own `/webhook` and prints
the question the bot read and the answer it produced. Nothing leaves the
machine, and nothing is sent to a real number unless a token is configured.

Nothing is enabled: `whatsapp.enabled` and `chat.enabled` are false in the
shipped config.

### A shared pin also picks the camera

Each camera in the config carries its id, its coordinates, the source it reads
and the stretch it covers. When a pin arrives, it is projected onto every
camera's road axis: the camera whose axis the pin is nearest to takes it, as long
as the pin is within `location.max_offset_m` of that axis and inside the stretch
that camera covers. The engine then switches to that camera and scans it.

Two things it refuses to do. It does not snap a pin that is off the corridor
onto the nearest end - it says the pin is off the corridor, with the distance.
And it does not quietly fall back to another camera when the nearest one has no
usable source: it says that camera has produced no frames, and stays put.

Moving between two cameras whose stretches overlap is recorded as a **handover**;
moving to a camera in another place entirely is recorded as a **switch**. The
console shows which, because they are not the same claim.

### The camera catalog

`configs/camera_catalog.json` is the catalog: 40 Transport for London JamCam
cameras within 3 km of Piccadilly Circus, each with its coordinates and a JPEG
endpoint, plus the two calibrated demo cameras so the demo still runs offline.
It is written by `scripts/fetch_catalog.py`, which reads TfL's public JamCam
list - no key, no account - and keeps only cameras with coordinates and an
image. Attribution and licence are in the file and in
[`docs/credits.md`](docs/credits.md): TfL open data, "Powered by TfL Open Data".

A shared pin that no configured camera covers falls through to the catalog: the
nearest catalog camera is adopted, fetched from its source **at that moment**,
and scanned. The frames are live fetches, not a bundled clip; the demo's
recorded file is the offline fallback and both pages label it as one. A camera
that has produced no frame is reported `unreachable` and is never described as
watching; the console shows the fetch time of the frame on screen, so live is
provable rather than asserted. A last-good frame is never replayed as current.

A catalog camera has no calibrated road axis here, so it is reported as
uncalibrated: it detects and counts vehicles, and gives no metres and no
countdown. A detection on a public feed is evidence that the method works on
that frame, not a guarantee about that junction: the feeds are often low
resolution, aimed at the carriageway rather than the footway, and can go
offline.

### A recording of a live traffic camera

A still cannot measure speed: one picture every 30 s is not a sequence. A
recording of a live camera can, because it has consecutive frames. `recording`
is a source kind for exactly that: a video file captured from a fixed public
traffic camera, which runs through the same detector, tracker and speed
estimate as any other video.

It is never called live, and it must say what it is. The camera entry carries
three fields, and the config refuses a recording that leaves any of them out:

```json
{
  "id": "CAM-3",
  "name": "Junction name",
  "source": {"kind": "recording", "path": "data/junction_recording.mp4", "target_fps": 6},
  "source_url": "https://the-camera-operator.example/stream/1234",
  "place": "Where the camera is",
  "captured_at": "2026-12-20 21:05 IST",
  "crop": [0, 0, 1280, 720],
  "covers_m": [0, 60],
  "road": {"points": [[640, 0], [640, 720]], "stations": [0, 60], "bearing_deg": 0}
}
```

The console header reads `recording of a live traffic camera · <place> ·
captured <time> · <source URL>`, the phone says `recording of a live camera`
and `not live, a recording`, and the frame strip is captioned `(recording)`.
Only footage from a fixed traffic camera qualifies: no dashcam, no phone video,
no stock clip. Speed is measured in footage time, so a slow playback does not
change it; if the camera is not calibrated, the speed is an estimate and says
so rather than quoting a measured number.

### The Bandung demo clip: its scale, its clock, and its tracker

`configs/urban_junction_bandung.json` runs the demo on an 82-second recording of
the Dinas Perhubungan Kota Bandung ATCS camera at Simpang Batununggal. Three
things about it are stated rather than hidden:

- **Clock.** A capture of a stalling HLS stream runs fast: this file's container
  spans 82 s while the camera's own burned-in clock spans 80 s. Speeds computed
  from the container timeline would read 2.4% low, so the source carries
  `timebase_scale: 1.025` and the frames are re-stamped onto the camera's real
  seconds. This is a measured correction, not a fudge.
- **Limit.** 50 km/h: Indonesia's national maximum for a `kawasan perkotaan`
  (urban area) under UU 22/2009 Article 21, set out in the Ministry of
  Transportation's PM 111/2015 ([Kemenhub, 2015](https://kemenhub.go.id/post/read/kemenhub-keluarkan-aturan-batas-kecepatan-kendaraan)),
  with a 30 km/h limit for residential areas and lower local limits allowed by
  sign. The fastest vehicle measured in this clip is 36 km/h, so this footage
  contains no speeding vehicle and the alert it raises is a conflict-path or
  proximity alert, not a speeding one.
- **Scale.** 29 m assumed across the 640 px near carriageway, from a 4.5 m car
  reading about 100 px wide there. It is an assumption, so the camera declares
  `speed_is_estimate`, and every surface says "estimated" - console header, frame
  strip ("ESTIMATED SPEED - not calibrated"), each speed row, the phone, and the
  sentence itself: "Vehicle 11 at about 29 km/h (estimated) in a 45 km/h zone,
  1 m away - close to you".
- **Tracker.** A recording is sampled from a file, so its frames are further
  apart in footage time than a live camera's, and this night clip detects a
  vehicle in only some frames. Recording cameras get an IoU gate of 0.2, a
  max age of 12 frames and two hits to confirm, and a speed estimator that needs
  three samples over 0.4 s instead of five over 0.7 s. A parked vehicle still
  never becomes a speeding one: `test_a_parked_car_is_not_a_proximity_threat`
  holds, and the speed estimator refuses a burst of samples at one instant.

### What the camera is looking at, and what it is not

This is a design boundary, not a limitation to be fixed later. The pin says
which stretch of road the person is on. The camera watches that stretch.
**Nothing follows the person, and nothing identifies them**: no face
recognition, no re-identification, no tracking of a person between cameras. The
bot never claims to see the walker; it says where the person is on the corridor,
which camera covers that stretch, and what vehicles are approaching it. Asked
"can you see me", it answers that the camera sees the road there, not the person.

If the pin maps to a station the chosen camera does not actually cover, that is
its own answer: the camera does not see that point, and there is no risk reading
for it. It is distinct from a pin that is off the corridor entirely, which is
refused with the distance from the road axis.

## 8. Demo and links

- Repository: https://github.com/maniisanewbie/roadsafe
- Operator guide: [`docs/operator-guide.md`](docs/operator-guide.md)
- Deployment: [`docs/deployment.md`](docs/deployment.md)
- Screenshots: [`docs/img/phone.png`](docs/img/phone.png),
  [`docs/img/console.png`](docs/img/console.png)
- Recorded walkthrough, in this repository:
  [`docs/media/demo.mp4`](docs/media/demo.mp4) - the console tracking vehicles in the
  camera view, a walker's phone raising a warning, and the handover from one camera to
  the next, all captured from this build, 74 seconds. It opens on a Kolkata street corner,
  real footage, CC BY-SA 4.0, Indrajit Das, shown **as context only**: no
  measurement in the film comes from it. Every number in it is measured on the
  recorded junction the road axis was calibrated on. The film's closing card
  quotes the test count of the commit it was recorded from, 128; the suite has
  grown since, and `python -m unittest discover -s tests -t .` is the number
  that counts.

## 9. Who built what

Team: **Manikandan L, Irshaad, Aditi Ram, Safroon Nisha.**

Built by the team.

---

## Repository layout

```
pathguard/
  config.py        typed config: one place that reads and validates it
  geometry.py      the road axis, stations in metres, map maths
  detection.py     YOLOX ONNX detection
  tracking.py      IoU tracker
  speed.py         speed from a window of positions
  risk.py          seconds to conflict, and the levels
  engine.py        the loop: frames in, state out
  annotate.py      what the console draws on the frame
  cli.py           `pathguard run`, `check`, `calibrate`, `sources`
  notify.py        the WhatsApp alert channel, off unless configured
  chat.py          the bot's answers, templated and optionally model-worded
  webhook.py       the inbound WhatsApp endpoint: handshake, signature, replies,
                   and shared locations placed on the corridor
  validate.py      refuses to start on a calibration that cannot be true
  calibrate.py     a traced axis and one measured length become a config
  telegram.py      the Telegram door: long-poll, same answers, same state
  sources/         file, stream, still and recorded-live cameras behind one interface
  web/             the stage page, the chat, the console, the phone, JSON and MJPEG
configs/urban_junction.json  camera, road calibration, walker, thresholds, feeds
configs/urban_junction_bandung.json  the demo: a recording of a live Bandung camera
configs/camera_catalog.json  public TfL and Bandung cameras + the demo cameras
scripts/           model and footage download
tests/             240 tests: geometry, speed, tracking, risk, config, sources,
                   engine, notify, chat, the catalog, the chat page, Telegram
docs/              sources.md, results.md, calibration.md, operator-guide.md,
                   deployment.md, shot-list.md, screenshots
```

Nothing in `pathguard/` reads the clock, the disk or the network except
`engine.py` and `sources/`, which is why the tests can drive the whole loop with
a fake camera and a fake detector.
