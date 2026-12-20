"""Rank hazards by risk to pedestrians and two-wheeler riders.

risk = 0.4 hazard + 0.4 exposure + 0.2 recurrence

hazard      how dangerous the spot is (pothole size, pedestrians close to vehicles)
exposure    pedestrians + two-wheelers measured within 100 m, capped at 10
recurrence  separate bus passes that saw it, capped at 3
The weights are our engineering judgement; they are not fitted to crash data.
"""
import json
import os

from verification import comparable, haversine

WEIGHTS = {"hazard": 0.4, "exposure": 0.4, "recurrence": 0.2}
EXPOSURE_RADIUS_M, EXPOSURE_CAP, PASS_CAP = 100, 10, 3
SIZE_HAZARD = {"small": 0.4, "medium": 0.7, "large": 1.0}


def hazard(event):
    data = event.get("data", {})
    if event["event_type"] == "pothole":
        return SIZE_HAZARD[data["size"]]
    if event["event_type"] == "pedestrian_exposure":
        return 0.4 + 0.6 * data["share_of_time_near_vehicle"]
    raise ValueError(f"No hazard rule for {event['event_type']}")


def exposure(event, counts):
    g = event["gps"]
    near = [c["data"]["pedestrians"] + c["data"]["two_wheelers"] for c in counts
            if comparable(event, c) and haversine(g["lat"], g["lng"], c["gps"]["lat"], c["gps"]["lng"]) <= EXPOSURE_RADIUS_M]
    return min(1.0, sum(near) / len(near) / EXPOSURE_CAP) if near else 0.0


def score(event, counts):
    parts = {"hazard": hazard(event), "exposure": exposure(event, counts),
             "recurrence": min(1.0, event["confirmation_count"] / PASS_CAP)}
    return {**event, "severity_score": round(sum(WEIGHTS[k] * v for k, v in parts.items()), 3),
            "scoring_breakdown": {k: round(v, 3) for k, v in parts.items()}}


def score_events(confirmed_file, output_file):
    with open(confirmed_file, encoding="utf-8") as f:
        events = json.load(f)
    with open(os.path.join(os.path.dirname(confirmed_file), "vehicle_density.json"), encoding="utf-8") as f:
        counts = json.load(f)
    ranked = sorted((score(e, counts) for e in events), key=lambda e: e["severity_score"], reverse=True)
    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(ranked, f, indent=2)
    print(f"[SCORING] Ranked {len(ranked)} sites -> {output_file}")
