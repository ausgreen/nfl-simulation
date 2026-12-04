import io

import pandas as pd

from nflsim import nflverse as N
from nflsim.data import load


def test_fetch_injuries_replaces_the_fetched_seasons_and_keeps_the_rest(tmp_path, monkeypatch):
    (tmp_path / "nflverse").mkdir()
    row = dict(season=2025, game_type="REG", week=1, team="LA", gsis_id="a", position="WR", full_name="Old Report",
               report_status="Out", practice_status="", report_primary_injury="Knee")
    pd.DataFrame([row, dict(row, season=2026, full_name="Stale")]).to_csv(tmp_path / "nflverse" / "injuries.csv", index=False)
    fresh = pd.DataFrame([dict(row, season=2026, week=w, full_name=f"Week {w}", season_type="REG", first_name="")
                          for w in (12, 13)])

    def download(url):
        assert url == N.INJURIES_URL.format(season=2026)
        b = io.BytesIO()
        fresh.to_parquet(b)
        return b.getvalue()

    monkeypatch.setattr(N, "_download", download)
    N.fetch_injuries(load(tmp_path), [2026], log=lambda *_: None)
    d = pd.read_csv(tmp_path / "nflverse" / "injuries.csv")
    assert list(d.columns) == N.INJURIES_COLUMNS
    assert list(d.full_name) == ["Old Report", "Week 12", "Week 13"]
