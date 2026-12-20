# Shot list for the team

One screen per line, in the order that tells the loop. Everything here runs from
the repository; nothing needs a second machine or an account.

0. **Before recording.** `python scripts/fetch_model.py` then `python scripts/fetch_footage.py` (676 MB), then `python -m pathguard run --config configs/semi_rural_junction.json --start 300`. Leave it running. Two windows: `/phone` (walker) and `/console` (operator). If either page is blank, the engine is still loading the model; wait ten seconds.
1. **Console, quiet.** `http://127.0.0.1:8090/console`. Say what is on screen: the junction, boxes on the vehicles, the walker marker, the vehicle table. Risk should read CLEAR at this moment; if it does not, wait for the next quiet stretch.
2. **Phone, quiet.** `http://127.0.0.1:8090/phone` at phone width. Position along the road, distance to the crossing, camera name, feed type. Nothing red yet.
3. **The alert.** Keep the phone in frame and wait for the banner to turn amber or red. It fires on its own within a few seconds of traffic closing. Read the sentence aloud: vehicle, speed, distance, and the reason ("conflict path", "speeding", "wrong way", "close to you").
4. **The same vehicle on the console.** Switch to the console inside the same alert window, six seconds. The frame badge, the risk panel and the vehicle table must name the same vehicle with the same speed and distance. This is the frame that proves the loop.
5. **Why it warned.** On the console, point at the reason in the alert sentence and at the same vehicle's row in the table. One signal, one vehicle, one number.
6. **What it refuses to do.** Say the limits on camera while the console idles: night and rain lose vehicles, occlusion loses them, no plates are read, the walker's GPS is simulated in this build, and there is one camera.

## Notes for the person recording

- The clip loops, so the run does not end. It is recorded junction footage, not a live feed: `data/bellevue_noon.mp4`, the City of Bellevue `150th Ave NE at Eastgate` camera of 11 Sep 2017, started at 300 s by the config. The source file is long; the config's offset is what makes it the junction stretch.
- Alerts depend on traffic in the clip; if two minutes pass with no alert, restart with `--start 300` and wait again.
- If a config or clip is missing, the run stops with a message naming the file. That is the documented fetch step, not a bug.
