from pathlib import Path
from typing import Literal

import pytest

from scripts import prepare_adaptive_signals
from omq.research.adaptive_registry import MARKET_MODELS


@pytest.mark.parametrize("model", MARKET_MODELS)
def test_all_registered_market_models_reach_the_cli_cache(
    model: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[str] = []

    def fingerprint(_root: Path) -> str:
        return "synthetic-source"

    def cached(_directory: Path, candidate: str, source: str) -> Literal["complete"]:
        assert source == "synthetic-source"
        seen.append(candidate)
        return "complete"

    monkeypatch.setattr("sys.argv", ["prepare_adaptive_signals", model])
    monkeypatch.setattr(prepare_adaptive_signals, "preparation_fingerprint", fingerprint)
    monkeypatch.setattr(prepare_adaptive_signals, "cache_status", cached)
    prepare_adaptive_signals.main()
    assert seen == [model]
