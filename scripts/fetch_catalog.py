"""Fetch a real public camera catalog and write configs/camera_catalog.json.

Source: Transport for London's JamCam place list, which publishes every camera
with coordinates and a JPEG endpoint, needs no key, and asks for the attribution
"Powered by TfL Open Data". Only cameras with coordinates and an image URL are
kept, and only those near the reference point, so the committed file stays
small. The two demo cameras are added as entries so the demo runs offline.
"""
import json
import os
import sys
import urllib.request
from datetime import datetime, timezone

SOURCE = "https://api.tfl.gov.uk/Place/Type/JamCam"
LICENCE = "TfL open data; TfL asks for the attribution 'Powered by TfL Open Data'"
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "configs", "camera_catalog.json")
REF = (51.5100, -0.1345)          # Piccadilly Circus
RADIUS_KM = 3.0
LIMIT = 40


def metres_between(a, b):
    from math import asin, cos, radians, sin, sqrt
    lat1, lon1, lat2, lon2 = map(radians, (a[0], a[1], b[0], b[1]))
    h = sin((lat2 - lat1) / 2) ** 2 + cos(lat1) * cos(lat2) * sin((lon2 - lon1) / 2) ** 2
    return 2 * 6_371_000 * asin(sqrt(h))


def main() -> None:
    request = urllib.request.Request(SOURCE, headers={"User-Agent": "PathGuard/1.0 (+https://github.com/maniisanewbie/roadsafe)"})
    with urllib.request.urlopen(request, timeout=30) as response:
        raw = json.loads(response.read().decode())
    cameras = []
    for place in raw:
        props = {p.get("key"): p.get("value") for p in place.get("additionalProperties") or []}
        lat, lon, url = place.get("lat"), place.get("lon"), props.get("imageUrl")
        if not (lat and lon and url):
            continue
        distance = metres_between(REF, (lat, lon))
        if distance > RADIUS_KM * 1000:
            continue
        cameras.append({
            "id": "tfl-" + str(place.get("id", "")).replace("JamCams_", ""),
            "name": place.get("commonName", "TfL JamCam"),
            "lat": round(float(lat), 6),
            "lon": round(float(lon), 6),
            "url": url,
            "kind": "still",
            "poll_s": 30,
            "distance_from_reference_m": round(distance),
        })
    cameras.sort(key=lambda c: c["distance_from_reference_m"])
    cameras = cameras[:LIMIT]

    config = json.load(open(os.path.join(ROOT, "configs", "urban_junction.json"), encoding="utf-8"))
    for cam in config["cameras"]:
        cameras.append({
            "id": cam["id"],
            "name": cam["name"],
            "lat": cam["lat"],
            "lon": cam["lon"],
            "url": "",
            "kind": "file",
            "poll_s": 0,
            "path": "data/demo_junction.mp4",
            "note": "demo camera, calibrated, runs offline",
        })

    payload = {
        "source": "Transport for London JamCams",
        "url": SOURCE,
        "licence": LICENCE,
        "fetched_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "reference": {"lat": REF[0], "lon": REF[1], "radius_km": RADIUS_KM},
        "cameras": cameras,
    }
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=1)
    print(f"wrote {OUT}: {len(cameras)} cameras, {os.path.getsize(OUT)} bytes")


if __name__ == "__main__":
    sys.exit(main())
