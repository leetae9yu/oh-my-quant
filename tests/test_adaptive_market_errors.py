from collections.abc import Iterator
from contextlib import contextmanager

import pytest

from omq.research.adaptive_market_inputs import MarketDataError


def test_market_data_error_keeps_its_type_through_context_manager() -> None:
    @contextmanager
    def scope() -> Iterator[None]:
        yield

    with pytest.raises(MarketDataError, match="invalid market"):
        with scope():
            raise MarketDataError("invalid market")
