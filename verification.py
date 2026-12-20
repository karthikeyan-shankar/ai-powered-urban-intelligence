"""Merge repeat sightings into sites and count how many separate bus passes saw each.

A site is "confirmed" only when at least two different passes report it. Several
detections in one pass are one sighting, so one clip can never confirm itself.
"""
import json
import math
import os

CONFIRMATION_THRESHOLD = 2
PROXIMITY_RADIUS_METERS = 15
SIZE_ORDER = {"small": 0, "medium": 1, "large": 2}


def haversine(lat1, lon1, lat2, lon2):
    """Distance in metres between two points."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (math.sin((p2 - p1) / 2) ** 2
         + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2)
    return 2 * 6371000 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def comparable(a, b):
    """Placeholder positions only mean something within their own clip."""
    return a["pass_id"] == b["pass_id"] or a["gps_source"] == b["gps_source"] == "recorded"


def cluster_events(events):
    clusters = []
    for e in events:
        lat, lng = e["gps"]["lat"], e["gps"]["lng"]
        for c in clusters:
            if c["event_type"] == e["event_type"] and comparable(c["events"][0], e) and haversine(
                    lat, lng, c["center"]["lat"], c["center"]["lng"]) <= PROXIMITY_RADIUS_METERS:
                c["events"].append(e)
                n = len(c["events"])
                c["center"]["lat"] += (lat - c["center"]["lat"]) / n
                c["center"]["lng"] += (lng - c["center"]["lng"]) / n
                break
        else:
            clusters.append({"event_type": e["event_type"], "center": {"lat": lat, "lng": lng}, "events": [e]})
    return clusters


def worst(events):
    if events[0]["event_type"] == "pothole":
        return max(events, key=lambda e: (SIZE_ORDER[e["data"]["size"]], e["confidence"]))
    return max(events, key=lambda e: e["data"]["share_of_time_near_vehicle"])


def merge(cluster):
    events = cluster["events"]
    # Placeholder positions cannot show that two clips saw the same place.
    recorded = {e["pass_id"] for e in events if e.get("gps_source") == "recorded"}
    passes = max(1, len(recorded))
    return {**worst(events), "gps": cluster["center"],
            "status": "confirmed" if passes >= CONFIRMATION_THRESHOLD else "needs second pass",
            "confidence": round(sum(e["confidence"] for e in events) / len(events), 2),
            "detections_merged": len(events), "confirmation_count": passes,
            "confirming_buses": sorted({e["bus_id"] for e in events})}


def verify_events(raw_events_file, output_file):
    with open(raw_events_file, encoding="utf-8") as f:
        events = json.load(f)
    counts = [e for e in events if e["event_type"] == "vehicle_count"]
    sites = [merge(c) for c in cluster_events([e for e in events if e["event_type"] != "vehicle_count"])]
    folder = os.path.dirname(output_file)
    os.makedirs(folder, exist_ok=True)
    for path, data in ((os.path.join(folder, "vehicle_density.json"), counts), (output_file, sites)):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
    print(f"[VERIFICATION] {len(events) - len(counts)} detections -> {len(sites)} sites, "
          f"{sum(s['status'] == 'confirmed' for s in sites)} confirmed by 2+ passes")
