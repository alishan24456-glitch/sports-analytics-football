# Football Match Analytics (Sports Analytics)

YOLOv8n person + sports-ball detection with team classification by
shirt colour and a live possession board: which team has the ball,
possession % per team, player counts per team, and a timestamped
event log on possession changes. Built for Abdul Hanan's portfolio,
27 Nov 2026.

## Run it (CMD)

```
pip install -r requirements.txt
python sports_analytics_football.py --source pick
python sports_analytics_football.py
python sports_analytics_football.py --source 0
python sports_analytics_football.py --source match.mp4 --loop --output football.mp4
python sports_analytics_football.py --simulate --output sim-demo.mp4
python sports_analytics_football.py --simulate --duration 28 --output demo.mp4
```

Running with no arguments (or `--source pick`) opens a file-picker
dialog to choose a video. Press Q to quit the display window.
`yolov8n.onnx` must sit next to the script (download it once from
the Ultralytics YOLOv8n ONNX export; it is not committed to the
repo because of its size).

## How it works

One pipeline serves both modes: YOLOv8n proposes people and the
ball, a centroid tracker follows the players, each track votes on
its team from its shirt colour, and the ball's nearest foot decides
possession.

- **Detection** — YOLOv8n (OpenCV DNN, classes person / sports
  ball) every 3rd frame (10 fps). YOLOv8 ONNX has NO objectness
  channel: confidence is the max class score and the class is its
  argmax. A centre-distance dedup (80 px) drops the duplicate box
  YOLO sometimes returns for one player, and boxes taller than
  90% of the frame are dropped.
- **Team classification** — each person box's torso crop (middle
  40% of the width, y 25–60% of the box height) is sampled in HSV
  and classified BLUE vs MAROON vs UNKNOWN. A track keeps a vote
  tally and takes the majority team once it has at least 2 votes,
  so one bad crop (grass, another player behind) cannot flip a
  track's team. Measured on the demo clip: blue bibs H 100–110,
  S 128–235 (threshold H 90–125, S ≥ 80); maroon shirts H 170–172,
  S 159, V 47–50 (threshold H ≤ 10 or H ≥ 160, S ≥ 70, V 25–140).
  One crop read H 53 (grass inside the torso crop of a small,
  distant player) — that is UNKNOWN, not a team.
- **Tracking** — centroid tracking with a scale-aware match gate
  (0.75× the bigger box dimension) and global nearest-first
  matching, holding a track through up to 1.5 s of missed
  detections. Track counts are track segments, not distinct
  players: the demo camera pans, so players leave and re-enter
  the frame and tracks fragment. Each track's box is smoothed
  halfway toward every new detection.
- **Ball** — YOLO class 'sports ball'. The small white ball is
  often missed at distance (117 detections in 300 rounds, 39%).
  If no ball is detected in a round, the last known ball position
  is held for 1.5 s. While held, the ball rides with its holder:
  the foot nearest the ball when it was last seen — a dribbled
  ball moves with the player's feet, and a fixed held spot goes
  stale within a second as the holder runs on. The ball only rides
  with a holder that is still being re-detected; a stale track's
  frozen foot never drags it. The hold still expires 1.5 s after
  the last real detection, and the next detection re-anchors the
  ball and re-picks the holder.
- **Possession** — the team of the player whose FOOT point (bottom
  centre of the box) is nearest the ball centre, within 120 px at
  1280×720. The foot point, not the box centre, is the right
  measure: the ball sits on the ground at a player's feet, while
  the box centre is mid-body. If no player's foot is within the
  radius, or the ball is unknown, possession is LOOSE / CONTESTED.
  A change is logged only once the new team has been the candidate
  for a CUMULATIVE 1.0 s: a LOOSE round pauses the count instead
  of resetting it, because in this footage the ball is in flight
  between almost every touch and the longest continuous stretch
  measured is 0.7 s (a strictly continuous 1.0 s debounce leaves
  the board permanently LOOSE). A LOOSE gap over 0.9 s clears the
  count, and a different team restarts it at once. Possession time
  is a nearest-player heuristic, not a certified tracking system.
- **Looping** — the demo clip (7.9 s) is shorter than the demo, so
  `--loop` wraps it. The camera PANS in this clip, so unlike a
  fixed street camera the scene is not the same across the wrap:
  tracks are RESET at each wrap (identities cannot carry across a
  restart), the possession debounce is reset and possession falls
  to LOOSE until players are re-detected. Cumulative possession
  seconds keep accumulating. The wrap is logged.

## Demo

- Real-mode demo (30 s, Mixkit football match, 1280×720,
  semi-professional small-sided game — one team in light-blue bibs,
  the other in maroon shirts; 7.9 s looped to 30 s, camera pans
  and follows the play, downloaded for this build under the 14 Nov
  fresh-video rule):
  `files/project-demos/sports-analytics-football-demo.mp4`
- LinkedIn-ready copy (H.264, same demo):
  `files/project-demos/linkedin-h264/sports-analytics-football-demo.mp4`
- Event log and summary sit next to the demo video
  (`sports-analytics-football-demo_events.log`,
  `sports-analytics-football-demo_summary.txt`).
- Verification: `py_compile` clean; demo read back (900 frames,
  30 fps, 1280×720, 30.0 s) and frame-inspected at 3 s, 12 s and
  20 s — team-coloured boxes with team labels sit on the players,
  the BALL marker sits on the real ball at the maroon player's
  feet at 20 s (fresh detection), and the board shows real numbers
  ("POSSESSION: MAROON", "BLUE 0.0% | MAROON 58.4% | LOOSE 41.6%
  | changes: 2" at 12 s). The H.264 copy verifies as h264.

Real-mode numbers: 900 frames, 300 detection rounds, 821 person
detections, 117 sports-ball detections, 64 player tracks,
possession MAROON 17.5 s (58.3%) / LOOSE 12.5 s (41.7%) / BLUE
0.0 s (0.0%), 5 possession changes, peak 3 blue and 3 maroon
players at once, 4 loop passes. The five changes are all
LOOSE → MAROON (at 2.5, 8.8, 15.1, 21.4 and 27.7 s); each loop
wrap resets possession to LOOSE. BLUE never held the ball for a
full second in this clip — its touches lasted 0.3–0.5 s — so BLUE
reads 0.0 s. That is the real result for this clip, not a bug:
the clip shows maroon controlling the ball (a maroon player
controls it at ~4 s and shoots at ~7 s).

Simulation (rendered pitch, same pipeline) verified as an
internal logic check only: 900 frames, 300 rounds, 3000 person
detections, 289 ball detections, 10 tracks, possession BLUE
15.0 s (50.0%) / MAROON 13.5 s (45.0%) / LOOSE 1.5 s (5.0%),
10 possession changes, peak 5 blue and 5 maroon players at once.
The ball is passed between the two teams every 3 s and the board
flips each time (frame-inspected at 12 s: "POSSESSION: MAROON",
"BLUE 51.5% (6.2s, 5 players) | MAROON 36.0% (4.3s, 5 players)
| LOOSE 12.5% | changes: 4").

## Honest framing — read this before trusting the board

- The camera pans and follows the play, so this is a hard clip for
  centroid tracking: 64 track segments for roughly 5–8 players.
  Identities swap when players cross, and a track's team votes can
  mix (one track read 1 BLUE + 1 MAROON vote before settling).
  Track counts and peak counts are segments, not distinct players.
- The ball is detected in only 39% of rounds (117 of 300). Between
  detections the ball rides with its holder's foot, so while the
  ball is in flight and undetected the BALL marker can sit at a
  player's feet some distance from the real ball — it is labelled
  "BALL (held)" when held and "BALL" on a fresh detection.
- Possession is a nearest-foot heuristic: a player standing close
  to the ball without touching it can be credited, and a pass in
  flight reads as LOOSE. The 120 px radius and the 1.0 s cumulative
  debounce are tuned to this clip's pace, not a standard.
- YOLO returns small false-positive "person" boxes on the
  fence and advertising boards behind the pitch, and occasionally
  two overlapping boxes for one player (or an oversized box in the
  fast-panning opening seconds). They are drawn and counted like
  any other detection; the team vote usually leaves them UNKNOWN.
- The 7.9 s clip loops four times in the 30 s demo, so the same
  passage of play repeats — the numbers describe this one passage,
  not a whole match.

## Bugs found and fixed during verification

1. The simulation maroon torso rendered at V 200, outside the
   classifier's maroon V 25–140 range, so no maroon player was
   ever classified in simulation (peak MAROON 0). The simulated
   maroon was darkened to V 130, inside the measured range.
2. The simulation ball was never detected: `findContours` with
   `RETR_EXTERNAL` returns only the outer pitch-line contour, and
   the ball is a "hole" child inside it, so it is never returned.
   Switched to `RETR_LIST` (and the ball is now the largest
   passing white candidate, so a line fragment cannot win).
3. Possession was judged to the box centre: the nearest player
   was ~150 px from the ball and the board stayed at LOOSE for
   the whole demo. Changed to the foot point (bottom centre of
   the box).
4. A 0.5× match gate was too tight for a panning camera: a
   centroid moves a median 48 px between 0.3 s rounds and 15% of
   true matches fell outside the gate, fragmenting tracks (117
   tracks from ~5 players). Widened to 0.75×; tracks fell to 64.
5. Greedy per-track matching let a stale track steal another
   player's detection and mix the teams' vote tallies (peak BLUE
   fell to 1 even though two blue players are visible at once).
   Matching is now global nearest-first; peak BLUE is 3–4.
6. A held ball left at a fixed spot went stale within a second as
   the holder ran on, flipping the candidate to LOOSE even though
   the same player still had the ball. The held ball now rides
   with its holder's foot — but only while that holder is still
   being re-detected, so a stale track's frozen foot never drags
   it.
7. A strictly continuous 1.0 s debounce never fired: the longest
   continuous candidate stretch measured on this clip is 0.7 s
   (the ball is in flight between almost every touch), so the
   board stayed permanently LOOSE. The debounce is now cumulative
   1.0 s of candidate time, with LOOSE gaps up to 0.9 s pausing
   (not resetting) the count; a different team still restarts it
   at once.
8. A 3.0 s track hold left frozen empty "ghost" boxes behind for
   3 s after a player left the frame. Shortened to 1.5 s (5
   detection rounds), which still bridges YOLO's usual 1–3 round
   misses.
