# Results, and where it fails

Measured on a laptop CPU (no GPU), on recorded footage from a signalised
junction, sampling about 6 frames per second of footage. The target setting is
an **urban junction in an Indian city**: a signalised chowk or an uncontrolled
crossing where people cross all day, with the footpath blocked, occupied or
missing at the corner, and dense mixed traffic. The footage itself is a US
junction from a public traffic camera; the geometry, the walking route and the
thresholds are configured for an Indian urban crossing.

## What works

| Thing | Result |
| --- | --- |
| Detection and tracking | 5-12 vehicles in view at once, ids stable while a vehicle stays in frame |
| Speed | within about 10% of the true speed for vehicles near the calibrated lanes; a unit test pins a known 10 m/s track to 10 m/s +- 1.5 |
| Warning lead time | 3.0-4.1 s between the alert on the phone and the vehicle reaching the walker |
| Escalation | clear -> watch -> warn -> danger, logged once per level change, never logged on recovery |
| One verdict per moment | the frame, the phone and the console all read the same held risk and the same rounded number |
| Multi-camera | two cameras configured over the junction, the walker matched to the one covering their metre, handover recorded at 150 m |
| Presence mode | a still camera reports distance only, with no speed and no countdown, and both pages say so |
| Banner hold | a raised level stays on the walker's screen for at least 3.5 s; a higher level interrupts and restarts that hold. Display only, the risk itself is unchanged |
| Speed ceiling | a speed above twice the road's expected speed is treated as unreadable: no number, no countdown, no speeding signal |
| Calibration | `pathguard calibrate` turns a traced axis into a config; `pathguard check` refuses a config whose numbers cannot be true |
| Tests | 179, run with `python -m unittest discover -s tests -t .` |

## The signals, and how solid each one is

A rogue vehicle near the walker is enough to warn; being on a collision path is
one signal among several, not the gate.

| Signal | Where the number comes from | How solid |
| --- | --- | --- |
| conflict path | gap along the road axis / closing speed | measured. The honest one; rests on the road calibration |
| speeding | measured speed against the road's expected speed | measured, with the expected speed an assumption set in the config |
| wrong way | sign of the measured speed along the axis | measured, but only trusted within 25 m of the axis, where a reversal is the walker's own carriageway |
| drifting towards you | lateral speed from the offset history | measured, and the noisiest of them: lateral motion of a few pixels over a second |
| no lights at night | 95th percentile brightness inside the vehicle box on a frame darker than 70 | a brightness test, not a headlight detector. It will miss a dim vehicle and can flag a dark one in daylight if the threshold is set badly |
| close to you | distance to the walker | measured, but it fires on any moving vehicle passing close, so it is the one that will be noisy in a busy chowk |

## What fails, and what it means

- **Night, rain, spray.** The detector is trained on daylight. At night a dark
  car against a dark road is missed, and a missed vehicle is a missed alert.
- **Occlusion.** A vehicle behind a bus, an auto or a tree gets no track, so it
  gets no speed and no warning. In a crowded chowk this is the common case, not
  the rare one.
- **Number plates.** Not read. There is no identity in this system, only
  position, speed and time.
- **Vehicles far from the calibrated lanes.** The road axis is calibrated on the
  through lanes. A vehicle 60 m to the side of the axis is rejected rather than
  scored, because its speed error grows with distance from the axis.
- **Stills.** A refreshing still image cannot produce a speed or a countdown, so
  a still camera runs in presence mode: distance and proximity only, labelled as
  such in the console, the phone and the frame itself.
- **The walker's position is a shared pin or the route, not live GPS.** A pin
  shared over WhatsApp is projected onto the road axis and drives the walker
  while it is fresh; when it is stale or absent the configured route and walking
  speed drive the marker, and both pages say which is in use. Continuous
  live-location sharing is unverified: one pin, treated as an update when it is
  sent again, is what this build handles.
- **Both demo cameras watch the same junction.** The corridor is two cameras over
  one stretch of road: the handover at 150 m is real and driven by the walker's
  position, but both see the same scene from different crops, so this proves the
  handover logic and not two separated sites. Two real cameras on two stretches
  of the same road are the same code and the same config shape.
- **One camera at a time.** Several cameras run and the handover is real, but the
  walker is only ever covered by one camera at once. A camera that has not yet
  seen the vehicle cannot warn about it, so the first camera to see the threat
  matters more than the last.

## Why a junction is the right place for this

The failure that matters is a vehicle nobody saw coming. Between junctions
there is no camera to see it with. At a junction, a chowk or a marked crossing
there is already a camera, a pole and power, because that is where traffic is
counted, signals run and people cross. The system is built for the place where
the camera and the pedestrian are in the same frame.
