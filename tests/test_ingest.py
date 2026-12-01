"""Offline tests for ingest.py (no internet connection needed)."""
from datetime import datetime

from src import config, ingest

HEADER = "time,latitude,longitude,depth,mag,id\n"


def _fake_get_factory():
    """Fake API: one event per day inside the window [start, end)."""
    def fake_get(session, params):
        start = datetime.fromisoformat(params["starttime"])
        end = datetime.fromisoformat(params["endtime"])
        rows, d = [], start
        while d < end:
            rows.append(f"{d.isoformat()}Z,-2.0,100.0,10,5.0,ev{d:%Y%m%d}\n")
            d = datetime.fromordinal(d.toordinal() + 1)
        return (HEADER + "".join(rows)) if rows else ""
    return fake_get


def test_build_params_uses_bbox_and_threshold():
    p = ingest.build_params(datetime(2020, 1, 1), datetime(2021, 1, 1), 4.0)
    assert p["minlatitude"] == config.BBOX["min_lat"]
    assert p["maxlongitude"] == config.BBOX["max_lon"]
    assert p["minmagnitude"] == 4.0
    assert p["eventtype"] == "earthquake"


def test_n_rows():
    assert ingest.n_rows("") == 0
    assert ingest.n_rows(HEADER) == 0
    assert ingest.n_rows(HEADER + "a,b,c,d,e,f\n") == 1


def test_merge_csv_single_header():
    a = HEADER + "t1,1,1,1,4.5,ev1\n"
    b = HEADER + "t2,2,2,2,4.6,ev2\n"
    merged = ingest.merge_csv([a, "", b])
    assert merged.count("time,latitude") == 1
    assert ingest.n_rows(merged) == 2


def test_fetch_window_splits_when_limit_reached(monkeypatch):
    monkeypatch.setattr(ingest, "_get", _fake_get_factory())
    monkeypatch.setattr(ingest, "API_LIMIT", 3)
    text = ingest.fetch_window(None, datetime(2020, 1, 1), datetime(2020, 1, 9), 4.0)
    ids = [ln.split(",")[-1] for ln in text.splitlines()[1:]]
    assert len(ids) == 8                 # 8 days = 8 events, none lost
    assert len(set(ids)) == 8            # no duplicates caused by the split


def test_fetch_window_no_split_below_limit(monkeypatch):
    monkeypatch.setattr(ingest, "_get", _fake_get_factory())
    text = ingest.fetch_window(None, datetime(2020, 1, 1), datetime(2020, 1, 4), 4.0)
    assert ingest.n_rows(text) == 3