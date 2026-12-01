"""Validated WRDS retail ETF data and native-engine market construction."""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Final, override

import numpy as np
import pandas as pd  # noqa: PANDAS_OK
from numpy.typing import NDArray

from omq.data.panel import kst_closes
from omq.engine.portfolio_dca import PortfolioMarket

TICKERS: Final = ("SPY", "QQQ", "GLD", "BIL", "TLT", "IEF", "IWM", "EFA")
EXPECTED_PERMNOS: Final = {
    "SPY": 84398, "QQQ": 86755, "GLD": 90448, "BIL": 92027,
    "TLT": 89468, "IEF": 89469, "IWM": 88222, "EFA": 89129,
}
SPLIT_DETECTION_TOLERANCE: Final = 0.01
RETX_CONSISTENCY_TOLERANCE: Final = 0.01


class RetailMarketError(ValueError):
    __slots__ = ("code", "detail")

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail

    @override
    def __str__(self) -> str:
        return f"{self.code}: {self.detail}"


@dataclass(frozen=True, slots=True)
class CorporateAction:
    ticker: str
    effective_close_kst: pd.Timestamp
    price_factor: float
    share_multiplier: float
    retx: float


@dataclass(frozen=True, slots=True)
class PriceAudit:
    ticker: str
    first_close_kst: pd.Timestamp
    last_close_kst: pd.Timestamp
    observations: int
    max_retx_error: float
    max_retx_error_close_kst: pd.Timestamp
    distributions: int


@dataclass(frozen=True, slots=True)
class RetailMarket:
    """Economic market plus actual fill prices and corporate-action instructions.

    ``native`` uses current-share-equivalent prices so fractional-share native
    accounting remains continuous. ``actual_price_usd`` is the unadjusted
    per-share close required for whole-share fills. At each non-unit
    ``share_multiplier``, holdings must be multiplied before that close is
    valued. The native executor accepts explicit ``share_multipliers``; callers
    must also replace its economic prices with ``actual_price_usd`` for fills.
    Passing the unadapted ``native`` market is not a whole-share replay.
    """

    native: PortfolioMarket
    actual_price_usd: NDArray[np.float64]
    total_returns: NDArray[np.float64]
    price_returns: NDArray[np.float64]
    share_multiplier: NDArray[np.float64]
    corporate_actions: tuple[CorporateAction, ...]
    audits: tuple[PriceAudit, ...]
    permnos: Mapping[str, int]
    source_daily_rows: int
    source_distribution_rows: int

    def require_whole_share_support(self) -> None:
        """Reject unadapted execution when explicit share-unit handling is needed."""
        if self.corporate_actions:
            actions = ", ".join(
                f"{row.ticker}@{row.effective_close_kst.date()}"
                for row in self.corporate_actions
            )
            raise RetailMarketError(
                "corporate_action_hook_required",
                f"whole-share replay must apply share multipliers: {actions}",
            )


def _fx_arrays(
    raw_fx: pd.DataFrame,
    closes: pd.DatetimeIndex,
) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]:
    actual = raw_fx.loc[raw_fx["exrattpd"] == "AR"]
    quotes = actual.pivot(index="date", columns="tocurd", values="exratd")
    rate = quotes["KRW"].div(quotes["USD"]).dropna().sort_index()
    rate.index = kst_closes(pd.DatetimeIndex(rate.index))
    rate_index = pd.DatetimeIndex(rate.index)
    fx_index = (
        rate_index.tz_convert("UTC").tz_localize(None)
        .to_numpy(dtype="datetime64[ns]").view(np.int64)
    )
    close_ns = (
        closes.tz_convert("UTC").tz_localize(None)
        .to_numpy(dtype="datetime64[ns]").view(np.int64)
    )
    positions = np.searchsorted(fx_index, close_ns, side="right") - 1
    if (positions < 0).any():
        raise RetailMarketError("fx_coverage", "FX starts after the first ETF close")
    values = rate.to_numpy(dtype=np.float64)
    return fx_index, values, values[positions]


def construct_retail_market(
    daily: pd.DataFrame,
    distributions: pd.DataFrame,
    raw_fx: pd.DataFrame,
    symbols: Mapping[str, int],
) -> RetailMarket:
    """Parse raw WRDS rows into a causal market with explicit split evidence."""
    resolved = {str(ticker): int(permno) for ticker, permno in symbols.items()}
    if resolved != EXPECTED_PERMNOS:
        raise RetailMarketError("symbol_identity", f"unexpected symbol map: {resolved}")
    required = {"permno", "date", "ticker", "ret", "retx", "prc", "div"}
    if not required.issubset(daily.columns):
        raise RetailMarketError("daily_schema", f"missing columns: {required - set(daily)}")

    frames: dict[str, pd.DataFrame] = {}
    common_dates: pd.DatetimeIndex | None = None
    for ticker in TICKERS:
        frame = (
            daily.loc[daily["permno"] == resolved[ticker]]
            .sort_values("date").set_index("date")
        )
        if frame.empty or frame.index.has_duplicates:
            raise RetailMarketError("daily_identity", f"invalid rows for {ticker}")
        dates = pd.DatetimeIndex(frame.index)
        common_dates = dates if common_dates is None else common_dates.intersection(dates)
        frames[ticker] = frame
    if common_dates is None or len(common_dates) < 253:
        raise RetailMarketError("common_history", "fewer than 253 common daily observations")
    common_dates = common_dates.sort_values()

    actual = np.column_stack([
        frames[ticker].reindex(common_dates)["prc"].abs().to_numpy(dtype=np.float64)
        for ticker in TICKERS
    ])
    retx = np.column_stack([
        frames[ticker].reindex(common_dates)["retx"].to_numpy(dtype=np.float64)
        for ticker in TICKERS
    ])
    total = np.column_stack([
        frames[ticker].reindex(common_dates)["ret"].to_numpy(dtype=np.float64)
        for ticker in TICKERS
    ])
    complete = (
        np.isfinite(actual).all(axis=1)
        & np.isfinite(retx).all(axis=1)
        & np.isfinite(total).all(axis=1)
    )
    common_dates = common_dates[complete]
    actual, retx, total = actual[complete], retx[complete], total[complete]
    closes = kst_closes(common_dates)
    if len(closes) < 253:
        raise RetailMarketError("daily_values", "fewer than 253 complete common rows")
    if (actual <= 0).any() or (retx <= -1).any() or (total <= -1).any():
        raise RetailMarketError("daily_values", "prices and gross returns must be positive")

    adjusted_actual = actual.copy()
    multipliers = np.ones_like(actual)
    actions: list[CorporateAction] = []
    for asset, ticker in enumerate(TICKERS):
        raw_ratio = actual[1:, asset] / actual[:-1, asset]
        factors = raw_ratio / (1 + retx[1:, asset])
        for offset in np.flatnonzero(
            np.abs(np.log(factors)) > SPLIT_DETECTION_TOLERANCE
        ).tolist():
            row = int(offset) + 1
            factor = float(factors.item(offset))
            adjusted_actual[:row, asset] *= factor
            multipliers[row, asset] = 1 / factor
            actions.append(CorporateAction(
                ticker, closes[row], factor, 1 / factor,
                float(retx.item((row, asset))),
            ))

    dividend = total - retx
    if (dividend < -1e-12).any():
        raise RetailMarketError("distribution_return", "total return is below price return")
    dividend[dividend < 1e-12] = 0.0
    dist = distributions.copy()
    dist["ex_date"] = pd.to_datetime(dist["ex_date"])
    dist["pay_date"] = pd.to_datetime(dist["pay_date"])
    daily_dividends = daily.loc[daily["div"] > 0, ["permno", "date", "div"]]
    merged = dist.merge(
        daily_dividends,
        left_on=["permno", "ex_date"],
        right_on=["permno", "date"],
        how="outer",
        indicator=True,
    )
    if (merged["_merge"] != "both").any() or not np.allclose(
        merged["amount"], merged["div"], rtol=0, atol=1e-4,
    ):
        raise RetailMarketError(
            "distribution_identity", "ordinary distributions do not match daily amounts",
        )

    date_positions = {date: row for row, date in enumerate(common_dates)}
    payment: dict[tuple[int, int], pd.Timestamp] = {}
    for asset, ticker in enumerate(TICKERS):
        rows = dist.loc[dist["permno"] == resolved[ticker]]
        ex_dates = pd.DatetimeIndex(rows["ex_date"])
        pay_dates = pd.DatetimeIndex(rows["pay_date"])
        for ex_date, pay_date in zip(ex_dates, pay_dates, strict=True):
            if ex_date in date_positions:
                payment[(date_positions[ex_date], asset)] = kst_closes(
                    pd.DatetimeIndex([pay_date])
                )[0]
    expected_payments = set(map(tuple, np.argwhere(dividend > 0)))
    if set(payment) != expected_payments:
        raise RetailMarketError(
            "payment_coverage", "every positive distribution needs exactly one payment date",
        )

    errors = np.abs(adjusted_actual[1:] / adjusted_actual[:-1] - 1 - retx[1:])
    if float(errors.max()) > RETX_CONSISTENCY_TOLERANCE:
        raise RetailMarketError(
            "retx_consistency", f"maximum adjusted-price error is {errors.max():.6g}",
        )
    economic = np.empty_like(actual)
    economic[-1] = actual[-1]
    for row in range(len(economic) - 2, -1, -1):
        economic[row] = economic[row + 1] / (1 + retx[row + 1])
    fx_index, fx_values, fx_close = _fx_arrays(raw_fx, closes)
    audits = tuple(
        PriceAudit(
            ticker, closes[0], closes[-1], len(closes),
            float(errors[:, asset].max().item()),
            closes[int(errors[:, asset].argmax().item()) + 1],
            int((dividend[:, asset] > 0).sum().item()),
        )
        for asset, ticker in enumerate(TICKERS)
    )
    native = PortfolioMarket(
        closes, TICKERS, economic, dividend, payment,
        fx_index, fx_values, fx_close,
    )
    return RetailMarket(
        native, actual, total, retx, multipliers, tuple(actions), audits,
        MappingProxyType(resolved), len(daily), len(distributions),
    )


def load_retail_market(root: Path) -> RetailMarket:
    """Load the four immutable local sources used by F1/F2 preparation."""
    raw = root / "data/raw"
    symbols = json.loads((raw / "retail_universe_symbols.json").read_text())
    return construct_retail_market(
        pd.read_parquet(raw / "retail_universe_daily.parquet"),
        pd.read_parquet(raw / "retail_universe_distributions.parquet"),
        pd.read_parquet(raw / "fx_gbp_daily.parquet"),
        symbols,
    )
