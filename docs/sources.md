# Camera feeds checked

Every feed below was fetched through the code, not just looked at, with
`python -m pathguard sources --config configs/semi_rural_junction.json`. A feed only goes into
`configs/semi_rural_junction.json` if it loads without an account.

| Feed | Kind | Loads | Terms |
| --- | --- | --- | --- |
| City of Bellevue Traffic Video Dataset, `150th Ave NE at Eastgate`, 11 Sep 2017 12:08 | recorded video file (used for the demo) | yes | published by the City of Bellevue for research use |
| TfL JamCam `00001.07450` Piccadilly Circus | refreshing still, 352x288 | yes | TfL open data; TfL asks for "Powered by TfL Open Data" |
| Fintraffic (Digitraffic) weather camera `C0150301`, Finland | refreshing still, 1280x720 | yes | Digitraffic open data, CC BY 4.0 |

## What is live video and what is a still

Both public feeds that work without an account are **refreshing still images**,
not video. A still cannot support a speed: two pictures minutes apart are two
unrelated pictures, and the vehicle positions in them are not the same vehicles.
The still adapter is wired and tested, and the console labels the feed type, so
nobody mistakes one for the other.

The stream adapter (`kind: "stream"`) reads MJPEG, HLS or RTSP frame by frame
and is the one to use when a live video feed is available. Check any candidate
with:

    python -m pathguard sources --target https://example.org/camera.mjpg

## Why the demo runs on recorded footage

A pedestrian conflict needs a walker at a crossing and a vehicle that reaches
them at the same time. None of the free public feeds we checked gives that on
demand, and a still cannot show a vehicle moving at all. Recorded footage from a
fixed camera can, and the same code path serves it: the only difference is which
adapter the config names.
