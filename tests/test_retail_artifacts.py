import json
from pathlib import Path

import numpy as np

from omq.research.retail_artifacts import prepare_retail_artifacts

ROOT = Path(__file__).resolve().parents[1]


def test_preparation_writes_parent_consumable_arrays_and_schedules(
    tmp_path: Path,
) -> None:
    # Given / When
    prepare_retail_artifacts(tmp_path, ROOT)

    # Then
    schema = json.loads((tmp_path / "retail_program.schema.json").read_text())
    schedules = json.loads((tmp_path / "retail_schedules.json").read_text())
    audit = json.loads((tmp_path / "retail_market_audit.json").read_text())
    with np.load(tmp_path / "retail_market.npz", allow_pickle=False) as market:
        assert market["tickers"].tolist() == schema["asset_order"]
        assert market["actual_price_usd"].shape == (4678, 8)
        assert market["share_multiplier"].shape == (4678, 8)
    assert set(schedules) == {
        "F1_BASE_MONTHLY",
        "F1_EXPANDED_MONTHLY",
        "F2_EXPANDED_WEEKLY",
    }
    assert len(schedules["F1_BASE_MONTHLY"]["decision_dates"]) == 211
    assert len(schedules["F2_EXPANDED_WEEKLY"]["decision_dates"]) == 918
    assert audit["whole_share_native_compatible"] is False
    assert audit["source_daily_rows"] == 39_896
    assert audit["source_distribution_rows"] == 878
    assert audit["corporate_actions"] == [{
        "effective_close_kst": "2017-12-01T06:00:00+09:00",
        "price_factor": 2.0,
        "retx": 0.0,
        "share_multiplier": 0.5,
        "ticker": "BIL",
    }]
