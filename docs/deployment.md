# Deploying it

The image is in the repository: `Dockerfile`, plus a GitHub Actions workflow
that runs the test suite and builds the image on every push to `main`.

    docker build -t pathguard .
    docker run -p 8090:8090 pathguard

Then open `http://localhost:8090/console` and `http://localhost:8090/phone`.

## What the image contains, and why it builds fast

The demo clip (`data/demo_junction.mp4`, 8 MB) and the detector model
(`models/yolox.onnx`, 35 MB) are committed, so the build needs no download step
and no network. A reviewer, a judge or a container host gets the same bytes.

The build runs `python -m pathguard check --config configs/urban_junction.json`
and fails if the calibration checks fail. An image that cannot be trusted to
produce honest numbers is not published.

## Resource profile

One CPU core is enough for one camera at about 3 fps, two cameras at about 2 fps
each. No GPU, no account and no key are needed for detection, tracking, speed or
the six signals, and the image runs with none of them. The optional chat layer
(`chat.enabled` in the config) is the only part that can use a key, and it falls
back to templated answers when there is none. Memory is dominated by the
detector session: roughly 300 MB resident per camera worker.

## Adding a camera or a junction

1. `python -m pathguard calibrate --clip new.mp4 --frame-out frame.png` writes a
   frame with a coordinate grid.
2. Trace the carriageway on it and save the points, plus either a station at
   each vertex or one measured length between them:

       {"points": [[x, y], ...], "ruler_m": 12}

3. `python -m pathguard calibrate --clip new.mp4 --points points.json --id CAM-3 --name "New chowk" --out configs/new.json`
   writes the config and prints the checks.
4. Add the camera to the corridor config with the stretch it covers
   (`covers_m`), or run the new config on its own.

The checks that must pass are in `docs/calibration.md`: the axis has to pass
through the camera's view, the scale has to be plausible, the crossing has to lie
inside the surveyed stretch, every metre of the walker's route has to have a
camera, and the clip and model have to exist.

## What a deployment still needs before it is a product

- A walker's real position: the GPS feed replaces the simulated route.
- Real camera credentials, and a schedule for when each camera is pointed where.
- Somewhere to keep alerts, if a control room is to review them after the fact.
- Night and rain performance that this detector does not yet have.
