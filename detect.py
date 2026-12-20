"""Detect road hazards and rider/pedestrian exposure in bus-camera footage.

    python detect.py clip.mp4 [more.mp4 ...] [--gps track.csv] [--bus bus_04]

Every event comes from a model detection; nothing is generated at random. If a
model or video is missing the program stops. Without --gps (CSV columns: t,lat,lng,
t in seconds) positions are placeholders and are marked gps_source="simulated".
Writes raw/<clip>.json and output/<clip>_annotated.mp4, then ranks all runs.
"""
import argparse
import csv
import json
import re
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
PERSON, BICYCLE, CAR, MOTORCYCLE, BUS, TRUCK = 0, 1, 2, 3, 5, 7
TWO_WHEELERS, VEHICLES = (BICYCLE, MOTORCYCLE), (CAR, BUS, TRUCK)
SAMPLE_FPS = 10        # frames analysed per second of video
SEGMENT_SECONDS = 3    # exposure is summarised per segment
MIN_TRACK_FRAMES = 4   # a pothole must persist this many analysed frames
POTHOLE_CONF, ROAD_CONF = 0.35, 0.35


class GpsTrack:
    """Interpolates a recorded GPS log, or returns marked placeholder positions."""

    def __init__(self, path=None):
        self.source = "recorded" if path else "simulated"
        if path:
            with open(path, newline="") as f:
                rows = sorted((float(r["t"]), float(r["lat"]), float(r["lng"])) for r in csv.DictReader(f))
            if not rows:
                raise SystemExit(f"GPS file has no rows: {path}")
            self.t, self.lat, self.lng = map(np.array, zip(*rows))

    def at(self, t):
        if self.source == "simulated":   # straight line at about 20 km/h
            return {"lat": round(11.0168 + t * 5e-5, 6), "lng": 76.9558}
        return {"lat": round(float(np.interp(t, self.t, self.lat)), 6),
                "lng": round(float(np.interp(t, self.t, self.lng)), 6)}


def is_rider(person, two_wheeler):
    """A person is a rider if their feet-centre falls on or just above the vehicle box."""
    px, py = (person[0] + person[2]) / 2, person[3]
    x1, y1, x2, y2 = two_wheeler
    h = y2 - y1
    return x1 <= px <= x2 and y1 - 0.1 * h <= py <= y2 + 0.2 * h


def is_close(person, vehicle):
    """Image-space proximity: feet within one body height of the vehicle's base.
    This is a proxy for exposure, not a measured distance or a near-miss."""
    h = person[3] - person[1]
    px = (person[0] + person[2]) / 2
    dx = max(vehicle[0] - px, 0, px - vehicle[2])
    return dx < h and abs(person[3] - vehicle[3]) < 0.5 * h


def pothole_size(area_fraction):
    return "large" if area_fraction > 0.03 else "medium" if area_fraction > 0.008 else "small"


def draw(frame, box, text, colour):
    x1, y1, x2, y2 = map(int, box)
    cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)
    cv2.putText(frame, text, (x1, max(16, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 2)


def process(video, gps, bus, device):
    from ultralytics import YOLO
    from pothole_weights import load
    road, holes = YOLO(str(ROOT / "yolov8n.pt")), load(ROOT / "pothole_model.pt")
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    step = max(1, round(fps / SAMPLE_FPS))
    run = re.sub(r"\W+", "_", video.stem)
    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    (ROOT / "output").mkdir(exist_ok=True)
    writer, tracks, segments = None, defaultdict(list), defaultdict(list)
    n = used = 0
    start = time.perf_counter()

    while True:
        if not cap.grab():
            break
        n += 1
        if (n - 1) % step:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            break
        scale = min(1.0, 1280 / max(frame.shape[:2]))
        frame = cv2.resize(frame, None, fx=scale, fy=scale)
        height, width = frame.shape[:2]
        t = (n - 1) / fps
        used += 1

        r = road.predict(frame, conf=ROAD_CONF, imgsz=960, device=device, verbose=False,
                         classes=[PERSON, *TWO_WHEELERS, *VEHICLES])[0].boxes
        found = [(int(c), b, float(p)) for c, b, p in
                 zip(r.cls.tolist(), r.xyxy.tolist(), r.conf.tolist())]
        p = holes.track(frame, conf=POTHOLE_CONF, persist=True, device=device, verbose=False)[0].boxes
        hole_boxes = ([] if p.id is None else
                      list(zip(p.id.int().tolist(), p.xyxy.tolist(), p.conf.tolist())))

        two = [b for c, b, _ in found if c in TWO_WHEELERS]
        cars = [b for c, b, _ in found if c in VEHICLES]
        people = [(b, q) for c, b, q in found if c == PERSON]
        walkers = [(b, q) for b, q in people if not any(is_rider(b, w) for w in two)]
        close = [b for b, _ in walkers if any(is_close(b, v) for v in cars)]
        segments[int(t // SEGMENT_SECONDS)].append(
            dict(t=t, ped=len(walkers), two=len(two), veh=len(cars), close=len(close),
                 conf=[q for _, q in walkers]))
        for tid, b, q in hole_boxes:
            tracks[tid].append((t, q, (b[2] - b[0]) * (b[3] - b[1]) / (width * height)))

        for b in cars:
            draw(frame, b, "vehicle", (170, 170, 170))
        for b in two:
            draw(frame, b, "two-wheeler", (0, 200, 255))
        for b, _ in walkers:
            near = b in close
            draw(frame, b, "pedestrian near vehicle" if near else "pedestrian",
                 (0, 0, 255) if near else (0, 220, 0))
        for tid, b, q in hole_boxes:
            draw(frame, b, f"pothole {q:.0%}", (255, 0, 200))
        if writer is None:
            writer = cv2.VideoWriter(str(ROOT / "output" / f"{run}_annotated.mp4"),
                                     cv2.VideoWriter_fourcc(*"mp4v"), fps / step, (width, height))
        writer.write(frame)

    cap.release()
    if writer:
        writer.release()
    if not used:
        raise SystemExit(f"No frames could be read from {video}")
    elapsed = time.perf_counter() - start

    def event(kind, key, t, conf, data):
        return {"event_id": f"{run}_{key}", "event_type": kind, "timestamp": stamp,
                "video_time_s": round(t, 1), "gps": gps.at(t), "gps_source": gps.source,
                "bus_id": bus, "pass_id": f"{bus}:{run}", "confidence": round(conf, 2), "data": data}

    events = []
    for tid, seen in tracks.items():
        if len(seen) >= MIN_TRACK_FRAMES:
            area = max(s[2] for s in seen)
            events.append(event("pothole", f"pothole_{tid}", seen[-1][0], float(np.mean([s[1] for s in seen])),
                                {"size": pothole_size(area), "area_fraction": round(area, 4),
                                 "frames_seen": len(seen)}))
    for i, rows in sorted(segments.items()):
        mid = rows[len(rows) // 2]["t"]
        mean = lambda k: round(float(np.mean([x[k] for x in rows])), 2)
        counts = {"pedestrians": mean("ped"), "two_wheelers": mean("two"), "vehicles": mean("veh")}
        # Measurement: the count itself has no single confidence, so report the detector threshold.
        events.append(event("vehicle_count", f"count_{i}", mid, ROAD_CONF, counts))
        near = [x for x in rows if x["close"]]
        if len(near) >= MIN_TRACK_FRAMES:
            events.append(event("pedestrian_exposure", f"ped_{i}", mid,
                                float(np.mean([q for x in rows for q in x["conf"]])),
                                {**counts, "max_near_vehicle": max(x["close"] for x in near),
                                 "share_of_time_near_vehicle": round(len(near) / len(rows), 2)}))
    (ROOT / "raw").mkdir(exist_ok=True)
    (ROOT / "raw" / f"{run}.json").write_text(json.dumps(events, indent=2))
    summary = {"clip": video.name, "video_s": round(n / fps, 1), "frames_analysed": used,
               "processing_s": round(elapsed, 1), "speed_x_realtime": round(n / fps / elapsed, 2),
               "potholes": sum(e["event_type"] == "pothole" for e in events),
               "pedestrian_exposure_segments": sum(e["event_type"] == "pedestrian_exposure" for e in events),
               "peak_pedestrians": max(x["ped"] for s in segments.values() for x in s),
               "peak_two_wheelers": max(x["two"] for s in segments.values() for x in s),
               "gps": gps.source}
    print(json.dumps(summary))
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("videos", nargs="+", type=Path)
    ap.add_argument("--gps")
    ap.add_argument("--bus", default="bus_04")
    ap.add_argument("--device", default=None, help="e.g. 0 or cpu; default picks automatically")
    a = ap.parse_args()
    if a.gps and len(a.videos) > 1:
        ap.error("--gps applies to one video at a time")
    for v in a.videos:
        if not v.exists():
            ap.error(f"video not found: {v}")
    gps = GpsTrack(a.gps)
    summaries = [process(v, gps, a.bus, a.device) for v in a.videos]
    (ROOT / "output" / "run_summary.json").write_text(json.dumps(summaries, indent=2))
    from integration_pipeline import run_pipeline
    run_pipeline()


if __name__ == "__main__":
    main()
