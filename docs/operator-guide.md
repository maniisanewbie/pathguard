# Operator guide

For the person at the control room, not for the person who built it.

## Starting it

    python -m pathguard run --config configs/semi_rural_junction.json

Then open two pages:

- **console** `http://127.0.0.1:8090/console` — the operator view
- **phone** `http://127.0.0.1:8090/phone` — what the walker sees

The run refuses to start if the config fails its calibration checks, and says
which check failed. That is deliberate: a config that cannot be true is not
allowed to produce numbers.

## Reading the console

**Camera tabs.** One tab per camera, with the camera that is currently watching
the walker outlined. A tab marked `PRESENCE` is a camera that publishes stills;
it cannot measure speed. A tab with `N fps` is a camera with video.

**MEASURED / PRESENCE ONLY.** Top right of the risk panel, and again in the
camera frame's top strip. Measured means the number beside it is a real
time-to-conflict in seconds. Presence only means the system can see a vehicle
and how far away it is, and cannot tell you how fast it is going or when it will
arrive. Never quote a speed or a countdown from a presence-only view, because
there is not one.

**Walker panel.** Where the walker is along the corridor, how far to the
crossing, which camera is watching them, and whether they are walking or
crossing.

**Risk panel.** The level (clear, watch, warn, danger), the number, and the
sentence that says why: "Vehicle 17 at 36 km/h, 20 m away - conflict path
(2.0 s)". The reason is one of: conflict path, speeding, wrong way, drifting
towards you, no lights, close to you. The number is seconds to conflict when the
camera is measured, and metres when it is not.

**Alerts table.** Every escalation, newest first, with its time, level, camera,
vehicle and reason. It is a log, not a live view: an alert stays after the risk
has cleared, which is what you want when reviewing what happened.

**Handovers.** When the walker walks out of one camera's stretch and into the
next, the handover is recorded here with the time and the metre it happened at.
If a handover is missing where it should be, the coverage has a gap.

**Vehicles in view.** Only moving vehicles are listed, and a vehicle going the
wrong way counts as moving. If the alert is about a vehicle that has since left
the frame, the line under the table says so.

## What to do when it warns

Nothing automated. The system's job is to tell the person in the road; the
control room's job is to know it happened and to have the evidence: the alert
row, the camera, the vehicle and the reason.

## What it cannot do

Night and rain lose vehicles. Occlusion loses them. No plates are read, so there
is no identity. The walker's position is simulated in this build. One camera at
a time watches the walker, though several cameras may be running. Stills cannot
give a speed.

`docs/results.md` has the full list with the numbers behind it.
