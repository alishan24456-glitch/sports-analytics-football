#!/usr/bin/env python3
"""
Football (soccer) match analytics.

YOLOv8n person + sports-ball detection (OpenCV DNN, no
torch/ultralytics at run time) with team classification by shirt
colour and a live possession board: which team has the ball,
possession % per team, player counts per team, and a timestamped
event log on possession changes.

What it does:
    * Detection -- YOLOv8n (OpenCV DNN, classes person / sports
      ball) every 3rd frame (10 fps). A centre-distance dedup
      drops the duplicate box YOLO sometimes returns for one
      player, and boxes taller than 90% of the frame are dropped.
    * Team classification -- each person box's torso crop is
      sampled in HSV and classified BLUE vs MAROON vs UNKNOWN.
      A track keeps a vote tally and takes the majority team
      once it has at least 2 votes, so one bad crop (grass,
      another player behind) cannot flip a track's team.
    * Tracking -- centroid tracking with a scale-aware match
      gate, holding a track through up to 3 s of missed
      detections. Track counts are track segments, not distinct
      players: the demo camera pans, so players leave and
      re-enter the frame and tracks fragment.
    * Ball -- YOLO class 'sports ball'. If no ball is detected
      in a round, the last known ball position is held for
      1.5 s, then the ball is unknown until the next detection.
      While held, the ball rides with its holder: the foot
      nearest the ball when it was last seen. A dribbled ball
      moves with the player's feet; a fixed held spot goes stale
      within a second as the holder runs on. The hold still
      expires 1.5 s after the last real detection.
    * Possession -- the team of the player whose FOOT point
      (bottom centre of the box) is nearest the ball centre,
      within 120 px at 1280x720. The foot point, not the box
      centre, is the right measure: the ball sits on the ground
      at a player's feet, while the box centre is mid-body --
      measuring to the centre put the nearest player ~150 px
      from the ball and possession never left LOOSE on the demo
      clip. If no player's foot is within the radius, or the
      ball is unknown, possession is LOOSE / CONTESTED. A
      possession change is only logged once the new team has
      been the candidate for a CUMULATIVE 1.0 s: a LOOSE round
      pauses the count instead of resetting it, because in this
      footage the ball is in flight between almost every touch
      and the longest continuous stretch measured is 0.7 s
      (a strictly continuous 1.0 s debounce leaves the board
      permanently LOOSE). A LOOSE gap over 0.9 s clears the
      count, and a different team restarts it at once.
      Possession time is a nearest-player heuristic, not a
      certified tracking system.

Modes (one pipeline for all of them):
    Real mode   --source <video file | webcam index | pick>
    Simulation  --simulate (a procedural pitch is rendered
                frame by frame and fed through the SAME
                detector, tracker and team classifier; the
                players and ball are colour figures, so the
                sim detector reads rendered pixels only. The
                ball is passed between the two teams so the
                possession board flips.)

Measured on the demo clip (Mixkit football match, 1280x720,
1 fps YOLO scan at t = 1.0 / 4.0 / 7.0 s):
    Blue bibs   -- torso HSV median H 100-110, S 128-235,
                   V 37-162. Threshold: H 90-125, S >= 80.
    Maroon      -- torso HSV median H 170-172, S 159, V 47-50
    shirts         (dark red, hue wraps to the top of the
                   OpenCV range). Threshold: H <= 10 or
                   H >= 160, S >= 70, V 25-140.
    One crop read H 53 (grass inside the torso crop of a
    small, distant player) -- that is UNKNOWN, not a team.
    Ball        -- 24 detections in 63 rounds (~38% of
                   rounds), conf 0.72, about 40x29 px. The
                   small white ball is often missed at
                   distance; loose/contested time dominates
                   the real-mode board and that is the real
                   result, not a bug.
    Persons     -- 183 detections in 63 rounds (~2.9/round).

Looping -- the demo clip (7.9 s) is shorter than the demo,
so --loop wraps it. The camera PANS in this clip, so unlike
a fixed street camera the scene is not the same across the
wrap: tracks are RESET at each wrap (identities cannot
carry across a restart), the possession debounce is reset
and possession falls to LOOSE until players are re-detected.
Cumulative possession seconds keep accumulating. The wrap
is logged.

Usage (Windows CMD):
    pip install -r requirements.txt
    python sports_analytics_football.py --source pick
    python sports_analytics_football.py
    python sports_analytics_football.py --source 0
    python sports_analytics_football.py --source match.mp4 --loop --output football.mp4
    python sports_analytics_football.py --simulate --output sim-demo.mp4
    python sports_analytics_football.py --simulate --duration 28 --output demo.mp4

Notes:
    - Running with no arguments (or --source pick) opens a
      file-picker dialog to choose a video.
    - The event log and summary are written next to the
      output video unless --events / --summary say otherwise.

Author: Abdul Hanan
"""

import argparse
import math
import os
import sys
import time
import urllib.request
from collections import deque

import cv2
import numpy as np

WORK_W = 1280
WORK_H = 720
VIDEO_H = 600          # video area on the canvas; board below it
BOARD_H = 120
CANVAS_H = VIDEO_H + BOARD_H
SIM_FPS = 30.0

# YOLOv8n (OpenCV DNN, no torch at run time).
YOLO_URL = ("https://github.com/ultralytics/assets/releases/"
            "download/v8.3.0/yolov8n.pt")
PERSON_CLASS = 0
BALL_CLASS = 32
CONF = 0.35
NMS_THRESH = 0.45
DETECT_EVERY = 3        # run YOLO every 3rd frame (10 fps)
DEDUP_DIST_PX = 80      # centres closer than this = one player
MIN_PERSON_H = 45       # a real player box is at least this tall

# Team classification (HSV, measured on the demo clip -- see header).
BLUE_HUE = (90, 125)
BLUE_MIN_S = 80
MAROON_MIN_S = 70
MAROON_V = (25, 140)
TEAM_VOTES_MIN = 2      # votes before a track takes a team

# Tracker / possession tuning.
MATCH_GATE_FRAC = 0.75  # match gate: three quarters of the bigger
                        # box's size. 0.5 was too tight here: the
                        # camera pans and players run, so a
                        # centroid moves a median 48 px between
                        # 0.3 s rounds and 15% of true matches fell
                        # outside a 0.5 gate, fragmenting tracks
                        # (19 tracks from ~5 players in 2.3 s).
HOLD_S = 1.5            # hold a track through missed detections.
                        # 3.0 s was tried first: on this panning
                        # camera a player who leaves the frame
                        # leaves a frozen empty "ghost" box behind
                        # for 3 s. 1.5 s (5 detection rounds)
                        # clears ghosts faster while still bridging
                        # YOLO's usual 1-3 round misses.
BALL_HOLD_S = 1.5       # hold the last ball position this long
POSSESSION_RADIUS_PX = 120.0   # nearest player within this = has the ball
POSSESSION_DEBOUNCE_S = 1.0    # cumulative candidate time to log a change
LOOSE_GAP_MAX_S = 0.9          # a LOOSE gap this long clears the pending count
ROUND_DT = 1.0 / 10.0          # detection rounds run at 10 fps

# Team colours (BGR) for boxes and the board.
TEAM_COLOUR = {
    "BLUE": (255, 140, 0),      # light blue
    "MAROON": (60, 40, 210),    # dark red
    "UNKNOWN": (170, 170, 170),
}

# Simulation figure colours (BGR) -- distinct saturated hues so
# the colour-blob detector can tell the teams apart, and a white
# ball. The rendered torso hues sit inside the real-mode
# classification thresholds (blue H ~100, maroon H ~0), so the
# SAME torso classifier runs on simulation pixels.
SIM_BLUE = (255, 140, 0)        # blue torso
SIM_MAROON = (30, 30, 130)      # dark-red torso (V 130, inside
                                 # the maroon classifier's V 25-140)
SIM_SKIN = (150, 190, 230)      # head
SIM_DARK = (30, 30, 30)         # legs / outline
SIM_BALL = (245, 245, 245)      # white ball


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def pick_file():
    """Open a file-picker dialog so the user can choose a video file."""
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        try:
            path = filedialog.askopenfilename(
                title="Choose a video file",
                filetypes=[("Video files",
                            "*.mp4 *.avi *.mov *.mkv *.webm *.m4v"),
                           ("All files", "*.*")],
            )
        finally:
            root.destroy()
    except Exception:
        return None
    return path or None


def open_source(source):
    """Return a cv2.VideoCapture for a path, webcam index or picker."""
    if source == "pick":
        path = pick_file()
        if not path:
            print("No file chosen. Pass --source <video file> or a "
                  "webcam index (e.g. --source 0).")
            sys.exit(1)
        source = path
    if isinstance(source, str) and source.isdigit():
        source = int(source)
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"Could not open video source: {source!r}")
        sys.exit(1)
    return cap


# ---------------------------------------------------------------------------
# Detection sources -- real mode (YOLOv8 via OpenCV DNN) and
# simulation (colour blobs). Both return
#   persons: [x, y, w, h, conf, "person"]
#   ball:    [x, y, w, h, conf, "sports ball"] or None
# in working-frame coordinates.
# ---------------------------------------------------------------------------
def ensure_weights(path):
    """Return a usable yolov8n.onnx path, exporting it if needed."""
    if os.path.exists(path):
        return path
    print(f"Weights not found at {path}; trying Ultralytics export ...")
    try:
        from ultralytics import YOLO
        pt = os.path.join(os.path.dirname(path) or ".", "yolov8n.pt")
        if not os.path.exists(pt):
            print("Downloading yolov8n.pt ...")
            urllib.request.urlretrieve(YOLO_URL, pt)
        print("Exporting yolov8n.pt -> yolov8n.onnx (one-time) ...")
        YOLO(pt).export(format="onnx", imgsz=640)
        exported = os.path.join(os.path.dirname(path) or ".", "yolov8n.onnx")
        if os.path.exists(exported) and exported != path:
            os.replace(exported, path)
        return path
    except Exception as exc:  # noqa: BLE001 - report and stop cleanly
        print(f"Could not obtain weights: {exc}")
        print("Download yolov8n.onnx and place it next to this script, or")
        print("install ultralytics (`pip install ultralytics`) and re-run.")
        sys.exit(1)


class YoloFootballDetector:
    """YOLOv8n person + sports-ball detection through OpenCV DNN."""

    def __init__(self, weights_path):
        self.net = cv2.dnn.readNetFromONNX(ensure_weights(weights_path))

    def detect(self, frame):
        blob = cv2.dnn.blobFromImage(frame, 1 / 255.0, (640, 640),
                                     swapRB=True, crop=False)
        self.net.setInput(blob)
        # YOLOv8 ONNX output is [1, 84, N]: 4 box coords + 80 class
        # scores, NO objectness channel -- confidence is the max
        # class score, class is its argmax.
        out = self.net.forward()[0].T  # [8400, 84]
        scores = out[:, 4:].max(axis=1)
        classes = out[:, 4:].argmax(axis=1)
        h, w = frame.shape[:2]
        persons = []
        balls = []
        for (cx, cy, bw, bh), s, c in zip(out[:, :4], scores, classes):
            if s < CONF or int(c) not in (PERSON_CLASS, BALL_CLASS):
                continue
            box = [float((cx - bw / 2) * w / 640),
                   float((cy - bh / 2) * h / 640),
                   float(bw * w / 640), float(bh * h / 640),
                   float(s),
                   "person" if int(c) == PERSON_CLASS else "sports ball"]
            # A box taller than 90% of the frame is YOLO
            # hallucinating on the background, not a player.
            if box[3] > 0.90 * h:
                continue
            if box[5] == "person" and box[3] < MIN_PERSON_H:
                continue
            (persons if box[5] == "person" else balls).append(box)
        if persons:
            idx = cv2.dnn.NMSBoxes([b[:4] for b in persons],
                                   [b[4] for b in persons], CONF,
                                   NMS_THRESH)
            persons = [persons[int(i)] for i in idx.flatten()] \
                if len(idx) else []
        if balls:
            idx = cv2.dnn.NMSBoxes([b[:4] for b in balls],
                                   [b[4] for b in balls], CONF,
                                   NMS_THRESH)
            balls = [balls[int(i)] for i in idx.flatten()] \
                if len(idx) else []
        # Centre-distance dedup: YOLO sometimes returns two boxes
        # for one player. Keep the higher-confidence box.
        persons.sort(key=lambda b: -b[4])
        deduped = []
        for b in persons:
            cx, cy = b[0] + b[2] / 2, b[1] + b[3] / 2
            if any(math.hypot(cx - (d[0] + d[2] / 2),
                              cy - (d[1] + d[3] / 2)) < DEDUP_DIST_PX
                   for d in deduped):
                continue
            deduped.append(b)
        ball = max(balls, key=lambda b: b[4]) if balls else None
        return deduped, ball


def classify_team(frame, box):
    """Classify a person box BLUE / MAROON / UNKNOWN from its torso.

    Samples the torso crop (middle 40% of the width, y 25-60% of
    the box height) and reads the median HSV. Blue bibs measure
    H 100-110, maroon shirts H 170-172 (dark red, hue wraps to
    the top of the OpenCV range) with low value.
    """
    x, y, bw, bh = box[:4]
    tx0 = int(x + bw * 0.30)
    tx1 = int(x + bw * 0.70)
    ty0 = int(y + bh * 0.25)
    ty1 = int(y + bh * 0.60)
    tx0 = max(0, tx0)
    ty0 = max(0, ty0)
    tx1 = min(frame.shape[1], tx1)
    ty1 = min(frame.shape[0], ty1)
    if tx1 - tx0 < 4 or ty1 - ty0 < 4:
        return "UNKNOWN"
    hsv = cv2.cvtColor(frame[ty0:ty1, tx0:tx1], cv2.COLOR_BGR2HSV)
    med = np.median(hsv.reshape(-1, 3), axis=0)
    hue, sat, val = float(med[0]), float(med[1]), float(med[2])
    if BLUE_HUE[0] <= hue <= BLUE_HUE[1] and sat >= BLUE_MIN_S:
        return "BLUE"
    if (hue <= 10 or hue >= 160) and sat >= MAROON_MIN_S \
            and MAROON_V[0] <= val <= MAROON_V[1]:
        return "MAROON"
    return "UNKNOWN"


def sim_detect(frame):
    """Colour-blob person/ball source for the rendered pitch.

    Blue and maroon torso masks give the person boxes (the torso
    contour is expanded to a full-figure box, so the shared torso
    classifier samples the rendered shirt), and a white mask with
    a circularity/area filter gives the ball. White pitch lines
    are excluded by the area and aspect filters.
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    persons = []
    masks = {
        "blue": cv2.inRange(
            hsv, np.array([90, 80, 30]), np.array([125, 255, 255])),
        "maroon": cv2.bitwise_or(
            cv2.inRange(hsv, np.array([0, 70, 25]),
                        np.array([10, 255, 140])),
            cv2.inRange(hsv, np.array([160, 70, 25]),
                        np.array([179, 255, 140]))),
    }
    for mask in masks.values():
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        # RETR_LIST, not RETR_EXTERNAL: the ball (and any blob
        # inside the pitch-line rectangle) is a hole child of the
        # outer line contour under RETR_EXTERNAL and is never
        # returned. The same applies to the ball mask below.
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST,
                                       cv2.CHAIN_APPROX_SIMPLE)
        for c in contours:
            if cv2.contourArea(c) < 500:
                continue
            tx, ty, tw, th = cv2.boundingRect(c)
            # Expand the torso contour to a full-figure box: head
            # above, legs below. The torso crop of this box lands
            # back on the rendered shirt (see classify_team).
            persons.append([float(tx - 0.15 * tw),
                            float(ty - 0.55 * th),
                            float(1.3 * tw), float(2.6 * th),
                            1.0, "person"])
    # Ball: near-white, small, roughly circular.
    white = cv2.inRange(hsv, np.array([0, 0, 200]),
                        np.array([179, 50, 255]))
    contours, _ = cv2.findContours(white, cv2.RETR_LIST,
                                   cv2.CHAIN_APPROX_SIMPLE)
    ball = None
    best_area = 0.0
    for c in contours:
        area = cv2.contourArea(c)
        if area < 150 or area > 700:
            continue
        x, y, w, h = cv2.boundingRect(c)
        if w < 12 or h < 12 or not (0.7 <= w / max(h, 1) <= 1.4):
            continue
        if area / max(w * h, 1) < 0.6:
            continue
        # Several small white bits can pass the filters (a line
        # fragment near a player); the ball is the biggest of them.
        if area > best_area:
            best_area = area
            ball = [float(x), float(y), float(w), float(h), 1.0,
                    "sports ball"]
    return persons, ball


# ---------------------------------------------------------------------------
# Tracker -- centroid tracking + team votes + possession
# ---------------------------------------------------------------------------
class FootballTracker:
    """Centroid tracker with per-track team votes and a possession
    board. Possession is the team of the player whose foot point
    is nearest the ball, within POSSESSION_RADIUS_PX; LOOSE
    otherwise. Changes need a cumulative POSSESSION_DEBOUNCE_S
    of candidate time (LOOSE gaps pause, not reset, the count).
    """

    def __init__(self):
        self.tracks = {}       # id -> dict
        self.next_id = 1
        self.events = []       # (t, text)
        self.possession = "LOOSE"
        self.possession_seconds = {"BLUE": 0.0, "MAROON": 0.0,
                                   "LOOSE": 0.0}
        self.pending_team = None
        self.pending_hold = 0.0
        self.loose_gap = 0.0
        self.possession_changes = 0
        self.last_ball = None  # (cx, cy, t_detected)
        self.ball_holder = None  # track id the held ball rides with
        self.person_detections = 0
        self.ball_detections = 0
        self.detection_rounds = 0
        self.peak_blue = 0
        self.peak_maroon = 0

    def _log(self, t, text):
        self.events.append((t, text))

    def on_loop(self, t):
        """Video wrapped to frame 0. The camera pans in this clip,
        so the scene is NOT the same across the wrap: identities
        cannot carry over. Tracks are reset, the possession
        debounce is reset and possession falls to LOOSE until
        players are re-detected. Cumulative possession seconds
        keep accumulating."""
        self.tracks.clear()
        if self.possession != "LOOSE":
            self._log(t, f"LOOP -- video wrapped, tracks reset "
                         f"(moving camera); possession {self.possession} "
                         f"-> LOOSE")
            self.possession = "LOOSE"
        else:
            self._log(t, "LOOP -- video wrapped, tracks reset "
                         "(moving camera)")
        self.pending_team = None
        self.pending_hold = 0.0
        self.loose_gap = 0.0
        self.last_ball = None
        self.ball_holder = None

    def _nearest_foot(self, bx, by):
        """Track id whose foot point is nearest (bx, by) within
        the possession radius, or None."""
        best, best_d = None, None
        for tr in self.tracks.values():
            fx = tr["box"][0] + tr["box"][2] / 2
            fy = tr["box"][1] + tr["box"][3]
            d = math.hypot(bx - fx, by - fy)
            if d <= POSSESSION_RADIUS_PX \
                    and (best_d is None or d < best_d):
                best, best_d = tr["id"], d
        return best

    def _team_of(self, tr):
        votes = tr["votes"]
        if votes["BLUE"] >= TEAM_VOTES_MIN \
                and votes["BLUE"] > votes["MAROON"]:
            return "BLUE"
        if votes["MAROON"] >= TEAM_VOTES_MIN \
                and votes["MAROON"] > votes["BLUE"]:
            return "MAROON"
        return "UNKNOWN"

    def _update_possession(self, t):
        """Judge possession from the (possibly held) ball and the
        nearest tracked player's FOOT point (bottom centre of the
        box -- the ball sits on the ground at a player's feet,
        while the box centre is mid-body and ~150 px away).

        Debounce: a team must be the candidate for a CUMULATIVE
        1.0 s before possession flips to it. A LOOSE round does
        not reset the count, it pauses it -- in this footage the
        ball is in flight between almost every touch, so a
        strictly continuous 1.0 s never happens (the longest
        continuous stretch measured is 0.7 s) and a continuous
        debounce leaves the board permanently LOOSE. A LOOSE gap
        longer than 0.9 s clears the pending count (the play has
        genuinely broken down), and a different team restarts it
        at once. Flipping back to LOOSE needs 1.0 s of LOOSE
        rounds, reset by any round where a team has the ball.
        """
        candidate = "LOOSE"
        if self.last_ball is not None:
            bx, by, _bt = self.last_ball
            best_team, best_d = None, None
            for tr in self.tracks.values():
                team = self._team_of(tr)
                if team == "UNKNOWN":
                    continue
                fx = tr["box"][0] + tr["box"][2] / 2
                fy = tr["box"][1] + tr["box"][3]
                d = math.hypot(bx - fx, by - fy)
                if d <= POSSESSION_RADIUS_PX \
                        and (best_d is None or d < best_d):
                    best_team, best_d = team, d
            if best_team is not None:
                candidate = best_team

        if self.pending_team is None:
            self.pending_team = candidate
            self.pending_hold = ROUND_DT
            self.loose_gap = 0.0
        elif candidate == self.pending_team:
            self.pending_hold += ROUND_DT
            self.loose_gap = 0.0
        elif candidate == "LOOSE" and self.pending_team != "LOOSE":
            # Ball in flight / contested: pause the count.
            self.loose_gap += ROUND_DT
            if self.loose_gap > LOOSE_GAP_MAX_S:
                self.pending_team = None
                self.pending_hold = 0.0
                self.loose_gap = 0.0
        else:
            # A different team (or a team after LOOSE): restart.
            self.pending_team = candidate
            self.pending_hold = ROUND_DT
            self.loose_gap = 0.0

        if self.pending_team is not None \
                and self.pending_hold >= POSSESSION_DEBOUNCE_S \
                and self.pending_team != self.possession:
            old = self.possession
            self.possession = self.pending_team
            self.possession_changes += 1
            self.pending_team = None
            self.pending_hold = 0.0
            self.loose_gap = 0.0
            self._log(t, f"POSSESSION {old} -> {self.possession}")

    def update(self, persons, ball, frame, t):
        """One detection round: match, vote teams, judge possession."""
        self.detection_rounds += 1
        self.person_detections += len(persons)

        # -- match detections to tracks: global nearest-first.
        # Each track used to grab its own nearest detection, so a
        # stale track could steal the box of a player standing
        # nearer to another track -- an identity swap that also
        # mixed the teams' vote tallies (peak BLUE fell to 1 even
        # though two blue players are visible at once). Now all
        # in-gate pairs are sorted by distance and assigned
        # nearest first.
        pairs = []
        for tr in self.tracks.values():
            for i, b in enumerate(persons):
                cx, cy = b[0] + b[2] / 2, b[1] + b[3] / 2
                d = math.hypot(cx - tr["cx"], cy - tr["cy"])
                gate = MATCH_GATE_FRAC * max(tr["box"][2], tr["box"][3],
                                             b[2], b[3])
                if d < gate:
                    pairs.append((d, tr["id"], i))
        pairs.sort(key=lambda p: p[0])
        used_tracks = set()
        used = set()
        for _d, tid, i in pairs:
            if tid in used_tracks or i in used:
                continue
            used_tracks.add(tid)
            used.add(i)
            tr = self.tracks[tid]
            b = persons[i]
            old = tr["box"]
            tr["box"] = [0.5 * old[j] + 0.5 * b[j] for j in range(4)]
            tr["cx"] = tr["box"][0] + tr["box"][2] / 2
            tr["cy"] = tr["box"][1] + tr["box"][3] / 2
            tr["last_seen"] = t
            team = classify_team(frame, b)
            if team != "UNKNOWN":
                tr["votes"][team] += 1
        # -- new tracks for unmatched detections.
        for i, b in enumerate(persons):
            if i in used:
                continue
            cx, cy = b[0] + b[2] / 2, b[1] + b[3] / 2
            team = classify_team(frame, b)
            votes = {"BLUE": 0, "MAROON": 0}
            if team != "UNKNOWN":
                votes[team] = 1
            self.tracks[self.next_id] = {
                "id": self.next_id, "box": b[:4], "cx": cx, "cy": cy,
                "born": t, "last_seen": t, "votes": votes,
            }
            self.next_id += 1
        # -- drop stale tracks.
        for tid in [k for k, tr in self.tracks.items()
                    if t - tr["last_seen"] > HOLD_S]:
            self.tracks.pop(tid)

        # -- ball: fresh detection, expiry, or "rides with the
        # holder". A dribbled ball moves with the player's feet
        # but YOLO only sees it in ~38% of rounds, so a held ball
        # left at a fixed spot goes stale within a second as the
        # holder runs on -- and the possession candidate flips to
        # LOOSE even though the same player still has the ball.
        # So when the ball is detected, the nearest foot (within
        # the possession radius) becomes its holder, and while
        # held the ball follows that track's foot. The hold still
        # expires BALL_HOLD_S after the last real detection, and
        # the next detection re-anchors the ball and re-picks the
        # holder -- so after a pass the ball can ride with the
        # passer for at most the hold window. The original
        # detection time is kept, so following never extends the
        # hold. If the holder's track dies, the ball falls back
        # to the foot nearest the last seen position.
        if ball is not None:
            self.ball_detections += 1
            self.last_ball = (ball[0] + ball[2] / 2,
                              ball[1] + ball[3] / 2, t)
            self.ball_holder = self._nearest_foot(
                self.last_ball[0], self.last_ball[1])
        elif self.last_ball is not None:
            if t - self.last_ball[2] > BALL_HOLD_S:
                self.last_ball = None
                self.ball_holder = None
            else:
                holder = self.tracks.get(self.ball_holder) \
                    if self.ball_holder is not None else None
                # Only ride with a holder that is still being
                # re-detected: a stale track's frozen foot would
                # drag the ball to a player who has left the
                # frame. (A stale holder leaves the ball fixed
                # at its last position until the hold expires.)
                if holder is not None \
                        and t - holder["last_seen"] <= 0.31:
                    fx = holder["box"][0] + holder["box"][2] / 2
                    fy = holder["box"][1] + holder["box"][3]
                    self.last_ball = (fx, fy, self.last_ball[2])
                else:
                    bx, by, bt = self.last_ball
                    near = self._nearest_foot(bx, by)
                    if near is not None:
                        tr = self.tracks[near]
                        fx = tr["box"][0] + tr["box"][2] / 2
                        fy = tr["box"][1] + tr["box"][3]
                        self.last_ball = (fx, fy, bt)
        # -- peak simultaneous players per team.
        blue = sum(1 for tr in self.tracks.values()
                   if self._team_of(tr) == "BLUE")
        maroon = sum(1 for tr in self.tracks.values()
                     if self._team_of(tr) == "MAROON")
        self.peak_blue = max(self.peak_blue, blue)
        self.peak_maroon = max(self.peak_maroon, maroon)
        # -- possession from this round's picture.
        self._update_possession(t)

    def summary(self, duration_s, frames, loop_passes):
        total = max(sum(self.possession_seconds.values()), 1e-9)
        return {
            "frames": frames,
            "duration_s": round(duration_s, 1),
            "detection_rounds": self.detection_rounds,
            "person_detections": self.person_detections,
            "ball_detections": self.ball_detections,
            "tracks": self.next_id - 1,
            "possession_seconds": dict(self.possession_seconds),
            "possession_pct": {
                k: round(100.0 * v / total, 1)
                for k, v in self.possession_seconds.items()},
            "possession_changes": self.possession_changes,
            "peak_blue": self.peak_blue,
            "peak_maroon": self.peak_maroon,
            "loop_passes": loop_passes,
            "events": self.events,
        }


# ---------------------------------------------------------------------------
# Simulation -- rendered pitch, same pixel pipeline
# ---------------------------------------------------------------------------
class PitchSim:
    """A small-sided pitch seen from a fixed camera. Two teams of
    five (blue bibs left, maroon right) stand spread out; the
    white ball is passed between the teams every 3 s, so the
    possession board flips. Players wander a few pixels so the
    tracker has to work, but stay far enough apart that the ball
    is always nearest to its holder.
    """

    BLUE_SPOTS = [(180, 180), (300, 360), (200, 540),
                  (450, 200), (480, 520)]
    MAROON_SPOTS = [(1100, 180), (980, 360), (1080, 540),
                    (830, 200), (800, 520)]
    PASS_EVERY_S = 3.0
    PASS_TRAVEL_S = 0.8

    def __init__(self, w=WORK_W, h=WORK_H, fps=SIM_FPS):
        self.w = w
        self.h = h
        self.fps = fps
        self.t = 0.0
        # Pass order alternates teams: B0, M0, B1, M1, ...
        self.order = []
        for i in range(5):
            self.order.append(("BLUE", i))
            self.order.append(("MAROON", i))

    def _player_pos(self, team, i, t):
        base = (self.BLUE_SPOTS if team == "BLUE"
                else self.MAROON_SPOTS)[i]
        # Gentle wander, different phase per player.
        ph = (i * 1.7 + (0.0 if team == "BLUE" else 0.9))
        return (base[0] + 12 * math.sin(t * 0.5 + ph),
                base[1] + 10 * math.cos(t * 0.4 + ph))

    def _ball_pos(self, t):
        """Ball holder index in the pass order, interpolated
        during the 0.8 s pass travel."""
        step = int(t // self.PASS_EVERY_S)
        phase = (t % self.PASS_EVERY_S) / self.PASS_TRAVEL_S
        cur = self.order[step % len(self.order)]
        if phase >= 1.0:
            return self._player_pos(*cur, t)
        prev = self.order[(step - 1) % len(self.order)]
        p0 = self._player_pos(*prev, t)
        p1 = self._player_pos(*cur, t)
        return (p0[0] + (p1[0] - p0[0]) * phase,
                p0[1] + (p1[1] - p0[1]) * phase)

    def _draw_player(self, img, cx, cy, torso_bgr):
        cx, cy = int(cx), int(cy)
        # Legs (dark), torso (team colour), head (skin).
        cv2.rectangle(img, (cx - 13, cy + 20), (cx - 2, cy + 52),
                      SIM_DARK, -1)
        cv2.rectangle(img, (cx + 2, cy + 20), (cx + 13, cy + 52),
                      SIM_DARK, -1)
        cv2.rectangle(img, (cx - 17, cy - 22), (cx + 17, cy + 22),
                      torso_bgr, -1)
        cv2.rectangle(img, (cx - 17, cy - 22), (cx + 17, cy + 22),
                      SIM_DARK, 1)
        cv2.circle(img, (cx, cy - 32), 10, SIM_SKIN, -1)
        cv2.circle(img, (cx, cy - 32), 10, SIM_DARK, 1)

    def frame(self):
        img = np.zeros((self.h, self.w, 3), dtype=np.uint8)
        # Pitch with mowing stripes.
        img[:] = (40, 140, 60)
        for i in range(8):
            if i % 2 == 0:
                cv2.rectangle(img, (i * 160, 0), ((i + 1) * 160, self.h),
                              (45, 155, 68), -1)
        # Pitch lines (light, thin -- the ball filter excludes
        # them by area and aspect).
        cv2.rectangle(img, (60, 40), (1220, 680), (230, 230, 230), 3)
        cv2.line(img, (640, 40), (640, 680), (230, 230, 230), 3)
        cv2.circle(img, (640, 360), 90, (230, 230, 230), 3)
        cv2.rectangle(img, (60, 220), (220, 500), (230, 230, 230), 3)
        cv2.rectangle(img, (1060, 220), (1220, 500), (230, 230, 230), 3)
        cv2.rectangle(img, (60, 300), (120, 420), (230, 230, 230), 3)
        cv2.rectangle(img, (1160, 300), (1220, 420), (230, 230, 230), 3)

        for i in range(5):
            bx, by = self._player_pos("BLUE", i, self.t)
            self._draw_player(img, bx, by, SIM_BLUE)
            mx, my = self._player_pos("MAROON", i, self.t)
            self._draw_player(img, mx, my, SIM_MAROON)
        ball_x, ball_y = self._ball_pos(self.t)
        cv2.circle(img, (int(ball_x), int(ball_y + 30)), 9,
                   SIM_BALL, -1)
        cv2.circle(img, (int(ball_x), int(ball_y + 30)), 9,
                   (60, 60, 60), 1)
        self.t += 1.0 / self.fps
        return img


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------
def draw_canvas(det_frame, tracker, elapsed, mode_label):
    """Video (1280x600) on top, board (1280x120) below."""
    video = cv2.resize(det_frame, (WORK_W, VIDEO_H))
    canvas = np.zeros((CANVAS_H, WORK_W, 3), dtype=np.uint8)
    canvas[0:VIDEO_H] = video
    canvas[VIDEO_H:CANVAS_H] = (18, 18, 18)
    cv2.line(canvas, (0, VIDEO_H), (WORK_W, VIDEO_H), (90, 90, 90), 1)

    poss = tracker.possession
    pcol = TEAM_COLOUR.get(poss, (200, 200, 200))
    secs = tracker.possession_seconds
    total = max(sum(secs.values()), 1e-9)
    blue_n = sum(1 for tr in tracker.tracks.values()
                 if tracker._team_of(tr) == "BLUE")
    maroon_n = sum(1 for tr in tracker.tracks.values()
                   if tracker._team_of(tr) == "MAROON")
    banner = f"POSSESSION: {poss}" if poss != "LOOSE" \
        else "POSSESSION: LOOSE / CONTESTED"
    line1 = (f"FOOTBALL ANALYTICS  |  {mode_label}  |  t={elapsed:5.1f}s  |  "
             f"{banner}")
    line2 = (f"BLUE {100 * secs['BLUE'] / total:4.1f}% "
             f"({secs['BLUE']:4.1f}s, {blue_n} players)  |  "
             f"MAROON {100 * secs['MAROON'] / total:4.1f}% "
             f"({secs['MAROON']:4.1f}s, {maroon_n} players)  |  "
             f"LOOSE {100 * secs['LOOSE'] / total:4.1f}%  |  "
             f"changes: {tracker.possession_changes}")
    cv2.putText(canvas, line1, (16, VIDEO_H + 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.62, pcol, 2)
    cv2.putText(canvas, line2, (16, VIDEO_H + 62),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (225, 225, 225), 1)
    if tracker.events:
        line3 = "  |  ".join(f"{t:4.1f}s {txt}"
                             for t, txt in tracker.events[-2:])
        cv2.putText(canvas, line3, (16, VIDEO_H + 94),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)
    return canvas


def overlay_result(frame, tracker, t):
    """Team-coloured boxes + labels, ball marker, last-seen ball."""
    out = frame.copy()
    for tr in tracker.tracks.values():
        team = tracker._team_of(tr)
        colour = TEAM_COLOUR[team]
        x, y, bw, bh = [int(v) for v in tr["box"]]
        cv2.rectangle(out, (x, y), (x + bw, y + bh), colour, 2)
        tag = f"#{tr['id']} {team}" if bw >= 90 else f"#{tr['id']}"
        lx = max(5, min(x + 4, out.shape[1] - 260))
        ly = y + 24
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX,
                                      0.55, 2)
        cv2.rectangle(out, (lx - 4, ly - th - 6), (lx + tw + 4, ly + 6),
                      (15, 15, 15), -1)
        cv2.putText(out, tag, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, colour, 2)
    # Ball: filled marker while freshly detected, hollow marker
    # while held from the last detection (up to BALL_HOLD_S).
    if tracker.last_ball is not None:
        bx, by, bt = tracker.last_ball
        held = (t - bt) > 0.5
        cv2.circle(out, (int(bx), int(by)), 14, (255, 255, 255),
                   2 if held else -1)
        label = "BALL (held)" if held else "BALL"
        cv2.putText(out, label, (int(bx) + 18, int(by) + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(
        description="Football match analytics -- team classification "
                    "and possession board.")
    ap.add_argument("--source", default="pick",
                    help="video file, webcam index, or 'pick' "
                         "(default: pick = file-picker dialog)")
    ap.add_argument("--simulate", action="store_true",
                    help="run on the rendered pitch instead of a "
                         "video file")
    ap.add_argument("--duration", type=float, default=30.0,
                    help="stop after this many seconds of video "
                         "(default 30)")
    ap.add_argument("--loop", action="store_true",
                    help="loop the input video until --duration; "
                         "tracks reset at each wrap (moving camera)")
    ap.add_argument("--no-display", action="store_true",
                    help="do not open a display window")
    ap.add_argument("--output", default="output.mp4",
                    help="output video path (default output.mp4)")
    ap.add_argument("--events", default=None,
                    help="event log path (default: <output>_events.log)")
    ap.add_argument("--summary", default=None,
                    help="summary path (default: <output>_summary.txt)")
    args = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    weights = os.path.join(here, "yolov8n.onnx")
    events_path = args.events or os.path.splitext(args.output)[0] + "_events.log"
    summary_path = args.summary or os.path.splitext(args.output)[0] + "_summary.txt"

    sim = PitchSim() if args.simulate else None
    cap = None
    total_frames = None
    if sim is None:
        cap = open_source(args.source)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    max_frames = int(args.duration * SIM_FPS)

    writer = cv2.VideoWriter(
        args.output, cv2.VideoWriter_fourcc(*"mp4v"), SIM_FPS,
        (WORK_W, CANVAS_H))
    if not writer.isOpened():
        print(f"Could not open video writer for {args.output!r}")
        sys.exit(1)

    detector = None if args.simulate else YoloFootballDetector(weights)
    tracker = FootballTracker()
    if not args.no_display:
        cv2.namedWindow("Football analytics", cv2.WINDOW_NORMAL)

    frame_no = 0
    t = 0.0
    started = time.time()
    mode_label = "SIMULATION" if args.simulate else "REAL MODE"
    loop_passes = 0

    while frame_no < max_frames:
        if sim is not None:
            raw = sim.frame()
        else:
            ok, raw = cap.read()
            if not ok:
                if args.loop and total_frames:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    loop_passes += 1
                    tracker.on_loop(t)
                    continue
                break
        frame = cv2.resize(raw, (WORK_W, WORK_H))

        if frame_no % DETECT_EVERY == 0:
            if sim is not None:
                persons, ball = sim_detect(frame)
            else:
                persons, ball = detector.detect(frame)
            tracker.update(persons, ball, frame, t)

        # Possession time accrues every frame at 1/30 s.
        tracker.possession_seconds[tracker.possession] += 1.0 / SIM_FPS

        shown = overlay_result(frame, tracker, t)
        canvas = draw_canvas(shown, tracker, t, mode_label)
        writer.write(canvas)
        if not args.no_display:
            cv2.imshow("Football analytics", canvas)
            if cv2.waitKey(1) & 0xFF in (ord("q"), ord("Q")):
                break
        frame_no += 1
        t = frame_no / SIM_FPS

    writer.release()
    if cap is not None:
        cap.release()
    if not args.no_display:
        cv2.destroyAllWindows()

    summ = tracker.summary(t, frame_no, loop_passes)
    with open(events_path, "w", encoding="utf-8") as fh:
        for et, text in tracker.events:
            fh.write(f"{et:7.1f}s  {text}\n")
    with open(summary_path, "w", encoding="utf-8") as fh:
        fh.write("Football match analytics\n")
        fh.write(f"mode: {mode_label}\n")
        fh.write(f"duration: {summ['duration_s']} s "
                 f"({summ['frames']} frames)\n")
        fh.write(f"detection rounds: {summ['detection_rounds']}\n")
        fh.write(f"person detections: {summ['person_detections']}\n")
        fh.write(f"sports-ball detections: {summ['ball_detections']}\n")
        fh.write(f"player tracks: {summ['tracks']}\n")
        fh.write(f"possession BLUE: {summ['possession_seconds']['BLUE']:.1f} s "
                 f"({summ['possession_pct']['BLUE']}%)\n")
        fh.write(f"possession MAROON: {summ['possession_seconds']['MAROON']:.1f} s "
                 f"({summ['possession_pct']['MAROON']}%)\n")
        fh.write(f"possession LOOSE: {summ['possession_seconds']['LOOSE']:.1f} s "
                 f"({summ['possession_pct']['LOOSE']}%)\n")
        fh.write(f"possession changes: {summ['possession_changes']}\n")
        fh.write(f"peak players BLUE: {summ['peak_blue']}  "
                 f"MAROON: {summ['peak_maroon']}\n")
        fh.write(f"loop passes: {summ['loop_passes']} "
                 f"(tracks reset at each wrap)\n")
        fh.write("events:\n")
        for et, text in tracker.events:
            fh.write(f"  {et:7.1f}s  {text}\n")

    wall = time.time() - started
    print(f"Done: {frame_no} frames in {t:.1f} s of video "
          f"({wall:.0f} s wall time)")
    print(f"  rounds: {summ['detection_rounds']} | persons: "
          f"{summ['person_detections']} | balls: "
          f"{summ['ball_detections']} | tracks: {summ['tracks']}")
    print(f"  possession BLUE {summ['possession_seconds']['BLUE']:.1f}s "
          f"({summ['possession_pct']['BLUE']}%) | MAROON "
          f"{summ['possession_seconds']['MAROON']:.1f}s "
          f"({summ['possession_pct']['MAROON']}%) | LOOSE "
          f"{summ['possession_seconds']['LOOSE']:.1f}s "
          f"({summ['possession_pct']['LOOSE']}%) | changes: "
          f"{summ['possession_changes']}")
    print(f"  peak BLUE {summ['peak_blue']} MAROON {summ['peak_maroon']} | "
          f"loops: {summ['loop_passes']}")
    print(f"  video: {args.output}")
    print(f"  events: {events_path}")
    print(f"  summary: {summary_path}")


if __name__ == "__main__":
    main()
