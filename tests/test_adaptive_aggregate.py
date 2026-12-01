from pathlib import Path

import pandas as pd
import pytest

from omq.research.adaptive_aggregate import account_names, investor_verdicts, load_accounts, primary_panel
from omq.research.risk_program_inference import InferenceInputError


def test_partial_account_tree_cannot_be_published_as_a_complete_experiment(tmp_path: Path) -> None:
    assert len(account_names()) == 113
    with pytest.raises(InferenceInputError, match="33191 account jobs"):
        _ = load_accounts(tmp_path)


def test_investor_comparison_never_borrows_another_accounting_baseline() -> None:
    records = pd.DataFrame([
        {"policy": name, "status": status, "first": "2000-01", "last": "2025-12",
         "accounting": accounting, "xirr": xirr, "vol": vol, "mdd": mdd, "cvar95": cvar}
        for name, status, accounting, xirr, vol, mdd, cvar in (
            ("SPY", "complete", "taxed", .10, .2, -.4, -.03),
            ("QQQ", "complete", "taxed", .15, .3, -.6, -.05),
            ("P01_W", "complete", "taxed", .16, .19, -.3, -.02),
            ("P02_W", "complete", "gross", .30, .01, -.01, -.001),
            ("P03_W", "failed", "taxed", .40, .01, -.01, -.001),
        )
    ])
    result = investor_verdicts(records).set_index("policy")
    assert result.loc["P01_W", "strict_goal"]
    assert not result.loc["P02_W", "evaluated"]
    assert not result.loc["P03_W", "evaluated"]


def test_missing_primary_accounts_preserve_all_seventytwo_comparisons(tmp_path: Path) -> None:
    records = pd.DataFrame(columns=["policy", "first", "last", "accounting", "status"])
    panel = primary_panel(tmp_path, records)
    assert panel.improvements.shape == (312, 72)
    assert not any(panel.completed)
