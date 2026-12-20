# Calibrating a road axis on a new clip

The road axis is a polyline along the carriageway with a station in metres at
each vertex. Everything the system says about distance and speed rests on it, so
a clip without published coordinates needs one visible length in the frame to
set the scale, and that assumption has to be written down next to the number it
affects.

## Method

1. Trace the carriageway centreline in image coordinates, ordered **in the
   direction traffic travels towards the walker**. A reversed axis turns every
   approaching vehicle into a wrong-way vehicle, which the wrong-way signal will
   then report, correctly but uselessly.
2. Pick one ruler in the frame and state it:
   - lane width (3.0-3.5 m on an Indian city street, 3.65 m on a highway),
   - the junction mouth or a marked crossing,
   - a gantry span,
   - the centre-line dash cycle (a standard pattern, so a published number),
   - a vehicle of known make and model.
3. Place the vertices at the ruler's ends, count how many rulers fit along the
   road, and give each vertex a station. Perspective is handled by the vertices:
   do not use a single metres-per-pixel figure.
4. Sanity check before believing anything: a vehicle that is clearly moving at
   traffic speed must read 20-60 km/h, never 5 and never 150. If it does not,
   the axis is wrong, not the vehicle.

## First attempt: A8, the foggy lane

Axis traced by eye, stations assigned from an assumed 12 m centre-line dash
cycle (3 m mark, 9 m gap, the UK pattern for this class of road).

Result: the approach read **negative** speeds, -30 km/h and -84 km/h, which
means the axis was ordered against the direction of travel: the van is
approaching the camera, so its station must fall, not rise, along the polyline
as drawn. The -84 km/h also says the scale is too short at the far end, where a
few pixels of box jitter are tens of metres.

So A8's axis is traced but not yet defensible. It needs the polyline reversed
and the stations re-derived from the dashes actually counted in the frame,
before any speed from it is quoted.

## What this means for the lead plate

The lead plate is A10, the elevated chowk, and its ruler is the junction mouth
or the lane width rather than a dash pattern. The same four steps apply, and the
same sanity check decides whether the result can be quoted. Until a clip passes
that check, the config for it does not go into the repository: a config that
produces plausible-looking but wrong speeds is worse than no config at all.
