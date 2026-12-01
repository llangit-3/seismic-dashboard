import numpy as np
import pandas as pd

from src import clean


def _row(**kw):
    base = {"id": "us1", "time": "2020-01-01T00:00:00.000Z", "latitude": -2.0,
            "longitude": 100.0, "depth": 10.0, "mag": 5.0, "magType": "mww",
            "updated": "2020-02-01T00:00:00.000Z", "type": "earthquake",
            "status": "reviewed", "place": "somewhere", "net": "us"}
    base.update(kw)
    return base


def _run(rows):
    return clean.clean(pd.DataFrame(rows))


def test_valid_row_is_kept():
    df, rep = _run([_row()])
    assert len(df) == 1
    assert df.loc[0, "mag_type_group"] == "Mw"
    assert df.loc[0, "year"] == 2020


def test_drops_missing_required():
    df, _ = _run([_row(id="a"), _row(id="b", mag=np.nan)])
    assert df["id"].tolist() == ["a"]


def test_drops_invalid_and_out_of_region_coordinates():
    df, _ = _run([_row(id="ok"), _row(id="lat95", latitude=95.0),
                  _row(id="far", latitude=20.0)])
    assert df["id"].tolist() == ["ok"]


def test_drops_non_earthquake_and_future():
    df, _ = _run([_row(id="ok"), _row(id="blast", type="explosion"),
                  _row(id="future", time="2999-01-01T00:00:00.000Z")])
    assert df["id"].tolist() == ["ok"]


def test_depth_rules():
    df, rep = _run([_row(id="ok"), _row(id="neg_small", depth=-1.0),
                    _row(id="neg_big", depth=-50.0), _row(id="too_deep", depth=900.0)])
    assert sorted(df["id"]) == ["neg_small", "ok"]
    assert df.loc[df["id"] == "neg_small", "depth"].iloc[0] == 0.0
    clip = next(s for s in rep["steps"] if s["step"] == "clip_negative_depth")
    assert clip["modified"] == 1


def test_magnitude_below_threshold_dropped():
    df, _ = _run([_row(id="ok"), _row(id="small", mag=3.0)])
    assert df["id"].tolist() == ["ok"]


def test_duplicate_ids_keep_latest_update():
    df, _ = _run([
        _row(id="dup", mag=5.0, updated="2020-02-01T00:00:00.000Z"),
        _row(id="dup", mag=5.4, updated="2020-03-01T00:00:00.000Z"),
    ])
    assert len(df) == 1
    assert df.loc[0, "mag"] == 5.4


def test_magtype_groups():
    s = pd.Series(["mww", "mwc", "mb", "ml", "ms_20", "md", "xyz", None])
    assert clean.magtype_group(s).tolist() == [
        "Mw", "Mw", "mb", "ML", "Ms", "Md", "other", "unknown"]


def test_output_sorted_by_time():
    df, _ = _run([_row(id="b", time="2021-01-01T00:00:00.000Z"),
                  _row(id="a", time="2019-01-01T00:00:00.000Z")])
    assert df["id"].tolist() == ["a", "b"]


def test_report_accounts_for_every_removed_row():
    rows = [_row(id="ok"), _row(id="m", mag=np.nan), _row(id="far", latitude=30.0),
            _row(id="dup"), _row(id="small", mag=3.0)]
    df, rep = _run(rows)
    assert sum(s["removed"] for s in rep["steps"]) == len(rows) - len(df)
    assert rep["summary"]["rows_removed_total"] == len(rows) - len(df)