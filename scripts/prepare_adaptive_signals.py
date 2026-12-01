"""Prepare one registered market-only model, keeping failures as failed slots."""

import argparse
import json
from pathlib import Path
from time import perf_counter
from typing import cast

import numpy as np
import pandas as pd

from omq.research.adaptive_allocation import prepare_allocation_signals
from omq.research.adaptive_features import feature_panel
from omq.research.adaptive_feedback import prepare_expert_signals, prepare_quantile_feedback
from omq.research.adaptive_market import load_adaptive_market
from omq.research.adaptive_math import MVO_CERTIFICATES, AdaptiveNumericalError
from omq.research.adaptive_prediction import prepare_prediction_signals
from omq.research.adaptive_registry import MARKET_MODELS, Cadence, decision_dates
from omq.research.adaptive_signal_io import cache_status, load_signals, preparation_fingerprint, save_signals

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "data/processed/adaptive_models/signals"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument("model", choices=MARKET_MODELS)
    model = cast(str, parser.parse_args().model)
    fingerprint = preparation_fingerprint(ROOT)
    version = OUTPUT / fingerprint
    status = cache_status(OUTPUT, model, fingerprint)
    if status != "missing":
        print(f"ADAPTIVE SIGNAL CACHED model={model} status={status} fingerprint={fingerprint}", flush=True)
        return
    bundle = load_adaptive_market()
    features = feature_panel(bundle)
    start = perf_counter()
    print(f"ADAPTIVE SIGNAL START model={model} fingerprint={fingerprint}", flush=True)
    try:
        match model:
            case "P01" | "P02" | "P03" | "P04" | "P05" | "P06":
                pair = prepare_prediction_signals(bundle, features, model)
            case "P07" | "P08" | "P09" | "P10" | "P11" | "P13" | "P15" | "P16" | "P19" | "P20":
                positions = None
                if model == "P20":
                    dates = sorted(set(
                        decision_dates(bundle.native, Cadence.WEEKLY, "2000-01-01", "2025-12-01")
                        + decision_dates(bundle.native, Cadence.MONTHLY, "2000-01-01", "2025-12-01")
                    ))
                    positions = np.unique(bundle.native.closes.searchsorted(pd.DatetimeIndex(dates), side="left") - 1)
                pair = prepare_allocation_signals(bundle, features, model, positions=positions)
            case "P12":
                experts = tuple(load_signals(OUTPUT, name, fingerprint)[0] for name in ("P01", "P08", "P13", "P19"))
                pair = prepare_expert_signals(bundle, experts)
            case "P14":
                pair = prepare_quantile_feedback(bundle, features, load_signals(OUTPUT, "P02", fingerprint)[0])
            case _:
                raise ValueError(f"Unregistered model {model}")
        save_signals(OUTPUT, pair, fingerprint)
    except AdaptiveNumericalError as error:
        version.mkdir(parents=True, exist_ok=True)
        _ = (version / f"{model}.json").write_text(json.dumps({
            "status": "failed", "fingerprint": fingerprint,
            "operation": error.operation, "detail": error.detail,
        }, indent=2) + "\n")
        print(f"ADAPTIVE SIGNAL FAILED model={model} detail={error}", flush=True)
        return
    finally:
        version.mkdir(parents=True, exist_ok=True)
        _ = (version / f"{model}.solver_audit.json").write_text(json.dumps({
            "fingerprint": fingerprint, "certified_original_solutions": MVO_CERTIFICATES,
        }, indent=2) + "\n")
    print(
        f"ADAPTIVE SIGNAL COMPLETE model={model} ready={int(pair[0].ready.sum())} "
        + f"computed={int(pair[0].computed.sum())} elapsed_s={perf_counter() - start:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
