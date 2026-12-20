# Credits and licences

Everything the project runs on or shows, with the terms it comes under. If a
clip or a model is in the repository or in the demo, its licence and its author
are here.

## Footage

| Where it appears | What | Terms | Author |
| --- | --- | --- | --- |
| The demo clip the system measures (`data/demo_junction.mp4`) | City of Bellevue Traffic Video Dataset, `150th Ave NE at Eastgate`, 11 Sep 2017 12:08 | published by the City of Bellevue for research use | City of Bellevue |
| The opening shot of the recorded walkthrough, for context only | Kolkata Police North traffic guard distributing food, Kolkata street corner, 42 s, 1280x720 | CC BY-SA 4.0 | Indrajit Das, via Wikimedia Commons: https://commons.wikimedia.org/wiki/File:Kolkata_Police_North_traffic_guard_distributing_food_01.webm |
| Candidate sources checked, not shipped | Statens vegvesen road cameras, E6 Midtskog and Vingnes, Norway | NLOD 1.0, credit Statens vegvesen | Statens vegvesen |
| Candidate sources checked, not shipped | Caltrans CCTV, I-80 Castle Peak and US-50 Bedford Ave / Canal St, California | public domain, Caltrans Conditions of Use | Caltrans |
| The camera catalog (`configs/camera_catalog.json`): 40 London cameras, stills fetched live | TfL JamCams, place list `https://api.tfl.gov.uk/Place/Type/JamCam` | TfL open data, "Powered by TfL Open Data" | Transport for London |
| Live still feeds the console can poll | TfL JamCam `00001.07450`, Piccadilly Circus | TfL open data, "Powered by TfL Open Data" | Transport for London |
| Live still feeds the console can poll | Fintraffic weather camera `C0150301`, Finland | CC BY 4.0 | Fintraffic / Digitraffic |

The Kolkata clip is **context, not measurement**. It appears in the opening of
the walkthrough to show the street the project is built for. It is not
calibrated, it is not scored, and no number in the demo comes from it; the
measured run is the recorded junction the road axis was calibrated on.

## Model and software

| What | Terms | Source |
| --- | --- | --- |
| YOLOX-S ONNX detector (`models/yolox.onnx`) | Apache-2.0 | OpenCV Zoo, `object_detection_yolox_2022nov.onnx` |
| numpy, OpenCV, onnxruntime, Python | their own open licences | installed from `requirements.txt` |

The YOLOX attribution stays in the repository because the licence requires it.
It credits the detection model the build runs on; it says nothing about how the
code in this repository was written.

## Recorded and streamed cameras

- **Bandung city traffic control (Dishub Kota Bandung)** publishes public HLS
  streams at `atcs-dishub.bandung.go.id:1990`. Three of them are in the catalog
  (`atcs-bandung-*`), each verified on 20 Dec 2026 by fetching the playlist
  twice and seeing the media sequence advance, and by reading frames through
  OpenCV. No key, no account. The index they were found through is
  [Live-Environment-Streams](https://github.com/william-ricchiuti/Live-Environment-Streams)
  (CC-BY 4.0); the cameras belong to the city, not to that index.
- **A recording of a live camera** (`source.kind = "recording"`) is a capture
  of a fixed traffic camera, and its config entry names the camera's source URL,
  the place and the capture time. The config refuses a recording that does not.
  It is never called live.
