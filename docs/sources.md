# Camera feeds checked

## What counts as a camera source

Only a real traffic or security camera, published by the authority that runs it,
with a licence that allows reuse. Stock videography is not a traffic camera: it
is shot for atmosphere, the camera moves, and nothing about it is surveyed. Stock
clips appear in this project only as human context in the recorded demo, and are
never presented as camera footage.

That rule has an honest consequence: every qualifying camera we have is outside
India. A municipal Indian junction camera with a reuse licence would take the
lead the moment one exists.


Every feed below was fetched through the code, not just looked at, with
`python -m pathguard sources --config configs/semi_rural_junction.json`. A feed only goes into
`configs/semi_rural_junction.json` if it loads without an account.

| Feed | Kind | Loads | Terms |
| --- | --- | --- | --- |
| City of Bellevue Traffic Video Dataset, `150th Ave NE at Eastgate`, 11 Sep 2017 12:08 | recorded video file (used for the demo) | yes | published by the City of Bellevue for research use |
| TfL JamCam `00001.07450` Piccadilly Circus | refreshing still, 352x288 | yes | TfL open data; TfL asks for "Powered by TfL Open Data" |
| Fintraffic (Digitraffic) weather camera `C0150301`, Finland | refreshing still, 1280x720 | yes | Digitraffic open data, CC BY 4.0 |
| Statens vegvesen road cameras on E6, Midtskog and Vingnes, Norway | recorded video, 800x450 | yes | NLOD 1.0, credit Statens vegvesen |
| Caltrans CCTV, I-80 Castle Peak and US-50 Bedford Ave / Canal St, California | recorded video, 1280x720 | yes | public-record CCTV published as CC BY on California Open Data |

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

## The lead plate

The US-50 pair at Placerville, Bedford Ave and Canal St, about 0.9 km apart, is
the lead: two real road-authority cameras on the same road with published
coordinates, at a town-edge junction, which is the semi-rural case. They are
night footage today, so the daylight recaptures decide how soon they lead.

## Why the demo runs on recorded footage

A pedestrian conflict needs a walker at a crossing and a vehicle that reaches
them at the same time. None of the free public feeds we checked gives that on
demand, and a still cannot show a vehicle moving at all. Recorded footage from a
fixed camera can, and the same code path serves it: the only difference is which
adapter the config names.
