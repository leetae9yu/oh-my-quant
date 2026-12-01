"""Inspect a prediction failure without changing any solver setting or start."""

import argparse
import json
from pathlib import Path
from typing import cast

import numpy as np
from scipy.optimize import OptimizeResult

from omq.research.adaptive_features import feature_panel
from omq.research.adaptive_market import load_adaptive_market
from omq.research.adaptive_math import AdaptiveNumericalError
from omq.research.adaptive_prediction import PredictionModel, prepare_prediction_signals
from omq.research.adaptive_signal_io import preparation_fingerprint
from omq.research.adaptive_types import ASSETS, Array

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    _ = parser.add_argument("model", choices=("P01", "P02", "P03", "P04", "P05", "P06"))
    model = cast(PredictionModel, parser.parse_args().model)
    bundle = load_adaptive_market()
    fingerprint = preparation_fingerprint(ROOT)
    record: dict[str, object] = {"model": model, "fingerprint": fingerprint}
    frames: list[dict[str, object]] = []
    try:
        prepared = prepare_prediction_signals(bundle, feature_panel(bundle), model)
    except AdaptiveNumericalError as error:
        record["status"] = "failed"
        record["error"] = str(error)
        trace = error.__traceback__
        while trace is not None:
            local = trace.tb_frame.f_locals
            frame: dict[str, object] = {
                "file": trace.tb_frame.f_code.co_filename,
                "function": trace.tb_frame.f_code.co_name, "line": trace.tb_lineno,
            }
            origin = local.get("t")
            if isinstance(origin, int) and 0 <= origin < len(bundle.native.closes):
                frame["origin"] = origin
                frame["origin_kst"] = str(bundle.native.closes[origin])
            asset = local.get("j")
            if isinstance(asset, int) and 0 <= asset < len(ASSETS):
                frame["asset"] = ASSETS[asset]
            for label in ("fit_at", "fit_at_kst"):
                if label in local:
                    frame[label] = str(local[label])
            solution = local.get("solution", local.get("result"))
            if isinstance(solution, OptimizeResult):
                x = np.asarray(solution.x, dtype=np.float64)
                frame.update({
                    "message": str(solution.message), "weights": x.tolist(),
                    "iterations": int(solution.nit),
                    "objective": float(solution.fun),
                })
                if "expected" in local and "risk" in local:
                    expected = cast(Array, local["expected"])
                    risk = cast(Array, local["risk"])
                    gradient = -expected + 4 * risk @ x + 2e-8 * x
                    frame.update({
                        "mean": expected.tolist(), "covariance": risk.tolist(),
                        "gradient": gradient.tolist(), "sum_error": float(x.sum() - 1),
                        "minimum_weight": float(x.min()),
                        "simplex_first_order_gap": float(gradient @ x - gradient.min()),
                    })
                elif "sample_variance" in local:
                    frame["sample_variance"] = float(local["sample_variance"])
                    frame["symmetric"] = bool(local["symmetric"])
                    frame["gradient"] = np.asarray(solution.jac).tolist()
                    frame["observations"] = len(cast(Array, local["returns"]))
            frames.append(frame)
            trace = trace.tb_next
        record["frames"] = frames
    else:
        record["status"] = "prepared"
        record["signals"] = [
            {
                "name": output.name, "ready_days": int(output.ready.sum()),
                "failed_fit_days": int(np.count_nonzero(output.forecasts.get("fit_failure", np.zeros(0)))),
                "fit_audits": [
                    {"fit_at_kst": str(audit.fit_at_kst), "detail": audit.detail}
                    for audit in output.fit_audits
                ],
            } for output in prepared
        ]
    destination = ROOT / f"data/processed/adaptive_models/{model}_diagnostic_{fingerprint[:12]}.json"
    _ = destination.write_text(json.dumps(record, indent=2) + "\n")
    print(f"NUMERICAL DIAGNOSTIC COMPLETE status={record['status']} {destination}", flush=True)
    for frame in frames:
        print({key: value for key, value in frame.items() if key not in ("weights", "mean", "covariance", "gradient")}, flush=True)


if __name__ == "__main__":
    main()
