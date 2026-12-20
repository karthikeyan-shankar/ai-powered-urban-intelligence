import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from detect import is_close, is_rider
from scoring import score
from verification import cluster_events, merge


def hole(p, lat=11.0, size="medium", gps="recorded"):
    return {"event_type": "pothole", "gps": {"lat": lat, "lng": 77.0}, "gps_source": gps, "pass_id": p,
            "bus_id": p, "confidence": .5, "data": {"size": size}}


def count(n, lat=11.0, p="a", gps="recorded"):
    return {"pass_id": p, "gps_source": gps, "gps": {"lat": lat, "lng": 77.0}, "data": {"pedestrians": n, "two_wheelers": 0}}


def sites(*e):
    return [merge(c) for c in cluster_events(e)]


def test_one_pass_cannot_confirm_itself():
    s, = sites(hole("a"), hole("a"), hole("a"))
    assert s["status"] == "needs second pass" and s["confirmation_count"] == 1


def test_two_passes_confirm_and_keep_worst_size():
    s, = sites(hole("a", size="large"), hole("b", size="small"))
    assert s["status"] == "confirmed" and s["data"]["size"] == "large"


def test_simulated_gps_never_confirms():
    assert sites(hole("a", gps="simulated"), hole("b", gps="simulated"))[0]["status"] != "confirmed"


def test_simulated_clips_do_not_share_exposure():
    s, = sites(hole("a", gps="simulated"))
    assert score(s, [count(8, p="b", gps="simulated")])["scoring_breakdown"]["exposure"] == 0
    assert score(s, [count(8, p="a", gps="simulated")])["scoring_breakdown"]["exposure"] == 0.8


def test_far_apart_sites_stay_separate():
    assert len(sites(hole("a"), hole("a", lat=11.001))) == 2


def test_more_people_raise_the_rank_of_the_same_pothole():
    s, = sites(hole("a"))
    assert score(s, [count(8)])["severity_score"] > score(s, [count(0)])["severity_score"]
    assert score(s, [count(8, lat=12)])["scoring_breakdown"]["exposure"] == 0


def test_rider_and_proximity_geometry():
    assert is_rider([10, 0, 30, 60], [0, 30, 40, 80])
    assert not is_rider([100, 0, 120, 60], [0, 30, 40, 80])
    assert is_close([100, 0, 120, 60], [130, 10, 300, 62])
    assert not is_close([100, 0, 120, 60], [400, 10, 600, 62])
