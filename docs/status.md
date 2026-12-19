# Build status, 19 Dec 13:30 IST

## Working
- Detection: YOLOX-S ONNX through onnxruntime, 0.29 s/frame on one CPU core.
- Per-camera tracking with ids, speed in km/h on the calibrated road axis.
- Rules: speeding and wrong-way both fire on real traffic.
- Console: two camera panels, blind-gap corridor map, threat/crossing lines,
  pedestrian count, alert banner. Alert audio mixed into the rendered MP4.
- 15 unit tests pass.

## Calibration as it stands
Road axis (image points, stations in metres):
[[905,95]=0, [865,155]=48, [815,215]=92, [765,275]=133, [715,335]=172,
 [670,395]=200, [635,455]=216, [610,520]=227, [592,590]=234, [578,665]=239,
 [570,715]=244]

Upstream camera speeds now read 35-50 km/h, which is plausible for this
arterial. The near-field segments were scaled up so the downstream camera
reads comparable speeds for the same traffic; that scaling is estimated, not
surveyed.

## Not working yet
- Handoff: with the motion-model gate (arrival within 12 m of prediction,
  >= 0.8 s latency, >= 15 m of progress, speed agreement within 35%) no
  handoff fires in the 300-330 s window, although 9 threats are published.
  Two candidate causes, not yet separated:
    a) vehicles are published at station ~150 and must reach 190-244; if they
       slow or stop at the junction the prediction misses by more than 12 m;
    b) the two cameras' speed scales still disagree for the same vehicle, so
       the speed-agreement gate rejects the true match.
  Next diagnostic: log, for each published threat, every downstream track's
  station, predicted station and error for 10 s after publication. That
  separates (a) from (b) in one run.

## Next steps, in order
1. Run the diagnostic above and fix whichever cause it shows.
2. Adopt ByteTrack (`pip install trackers==2.7.1`, imports cleanly) for
   identity through the zone edge.
3. Vehicle re-identification: the Open Model Zoo vehicle-reid-0001 download
   returns a 1 KB HTML page, not a model, from every URL tried
   (2022.3/2023.0, FP16/FP32). A different source is needed before the
   appearance gate can be turned back on.
4. Render a 60-90 s demo only when the alert fires on the correct vehicle.

## Diagnostic run, 13:32
Instrumented the matcher over 300-380 s. Result:

    t=311.5  TH-001  threat station 151, speed 9.8 m/s
             CAM-2 #12 station 208, speed 3.0 m/s, predicted 152, error 56 m

The gate is behaving as written; the prediction is what fails. Constant-speed
extrapolation from the publish point puts the vehicle at station ~152 when the
only downstream track is already at 208. The real vehicle is still crossing
the junction (or stopped at the signal), so it arrives far later than the
fixed ETA predicts, and by then the threat has expired.

Conclusion: at a signalised junction a fixed-speed ETA is the wrong handoff
gate. The next version should either
  (a) keep the threat alive while the upstream track is still visible and
      re-predict from the latest observed speed, or
  (b) match on appearance identity with a wide time window, using position
      only as a tie-breaker.
(b) is what the OSNet re-identification model was for; its download is still
blocked (see above), so (a) is the cheaper next step.

## Second diagnostic, 13:34
With rolling re-prediction, a 22 m arrival window and a 70% speed tolerance,
still zero handoffs from 9 published threats. That rules out the gates as the
cause: the threatened vehicles are simply never tracked in the downstream
camera at all.

So the geometry is wrong, not the matcher. The most likely explanation is that
the two crops are not on the same corridor: vehicles leave the upstream crop
and do not reappear inside the downstream crop where the road axis says they
should. Before any more matching work, draw both crops and the road axis on a
full frame and follow three vehicles by eye from one crop to the other.

That is the first job next run, and it is cheap: one annotated still, not a
render.

## Fixed, 13:38
Two things were wrong and both are now fixed:
1. Geometry. The downstream crop sat on the cross street, not on the corridor
   the upstream vehicles actually travel. Drawn on a full frame, the road axis
   ran through empty asphalt and CAM-2 never saw a single through vehicle.
   CAM-2 now covers the diagonal corridor and the crossing.
2. Bookkeeping. A threat could be matched by every downstream track that came
   near it, and the event list kept appending the same handoff. One match per
   threat now, and handoffs are deduplicated by threat id.

Result over 300-330 s: 9 threats, 4 handoffs, 4 alerts, one per threat,
latency 5.6-6.7 s, appearance similarity 0.70-0.89. Each alert carries the
matched vehicle's speed and ETA. Still to verify before this counts: that each
matched track is the same vehicle that raised the threat, checked by eye on
the rendered frames.

## Lead time fixed, 13:55
The alert no longer waits for the handoff. The upstream camera raises it on
prediction, using its own distance-to-crossing and speed; the handoff then
confirms it and keeps it attached to the right vehicle. A threat first seen at
the crossing is logged as LATE and raises no warning.

Measured on the 300-334 s window:
  TH-002  alert at ETA 5.0 s, confirmed 3.9 s later, crossed 4.7 s after the alert
  TH-005  alert at ETA 7.2 s, confirmed 2.4 s later
Both above the 3 s target, and no 0.6 s warnings in the run.

Still open: the lane-crossing gate (does the predicted path actually cross
people) is configured loose because the 1-D axis calibration cannot separate
lanes yet; the axis also sits left of the through-lane centre, so vehicle
offsets read 30-70 m instead of a few metres. That needs a real lane model
before the gate can be trusted.

## Identity check, 13:59 - the match is not identity
Cut the crops of the upstream threat vehicle and the downstream matched vehicle
and compared them by eye: CAM-1 #15 was a dark pickup, CAM-2 #37 a dark sedan.
Different vehicles. An earlier pair was a dark car matched to a white car with
0.89 similarity, which is what exposed the histogram as too weak.

So the handoff is a position-and-timing match, not re-identification. It is
still useful - a vehicle consistent with the threat does arrive where and when
predicted, and that is what keeps the alert attached to a live track - but it
must not be described as re-identification. Event text, JSON field
(identity_verified: false) and README now say so.

## Two-minute video, 16:01
`scripts/build_demo.py` builds out/demo.mp4 (120 s, 1280x720, 8 fps, h264+aac) from
the console frames of a real run. Structure follows the organiser's brief: 0:00-0:20
the problem on real footage, 0:20-1:00 the console with the alert firing and the
blind gap visible, 1:00-1:30 the four stages, 1:30-2:00 measured impact and limits.
Alarm audio is muxed in at the alert moments.

## Pedestrian search across the Bellevue cameras, 16:18
The demo needs real people in the crossing zone, so all three downloaded cameras
were scanned for person detections:

- 150th Ave NE / Eastgate (the current demo camera): people at only 7 moments in
  the hour. Near the near-side corner, one figure at 31.5-32.5 min, about 15 px
  at the detector's scale, not detected by the pipeline. Windows 300-340,
  750-790 and 1860-1920 tested end to end: 0, 1-2 and 0 people in the zone.
- 116th Ave NE / NE 12th (109 s file): 29 seconds contain a person, but almost
  every one is at y=719, the last row of the frame - people walking directly
  under the camera, not on a crossing.
- 150th / Newport Way (1 hour): one person in the sampled frames, at t=2925 s,
  position (344, 322), in the lower-left near the marked crossing.

Conclusion: these are suburban US cameras at midday and they are quiet. The one
candidate worth a proper look is Newport around 2880-2960 s: check that the
person sits inside the crossing band and that a clean threat fires in the same
window. Otherwise the current clip stands, with the zero stated on screen.

## Newport window tested, 16:20 - stop
2880-2960 s at Newport: zero pedestrians inside the crossing band. A denser scan of
2860-3020 s found one person, at t=2954, position (435, 694) - the bottom row of the
frame again. The only threat events there were wrong-way calls on turning vehicles.

So no camera in this dataset gives a pedestrian standing at a crossing at a moment
with a clean threat. Per the instruction, the Eastgate clip ships with the zero
stated on screen.
