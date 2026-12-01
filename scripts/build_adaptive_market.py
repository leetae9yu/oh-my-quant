"""Build only market inputs, without fits or backtests.

Run: uv run python -m scripts.build_adaptive_market
CPU 0, single-threaded numerical libraries, Arrow system pool, AS <=3 GiB.
The adapter does not use DuckDB (no engine allocation against its 1 GiB cap).
"""

import os
import resource
from time import perf_counter


def main() -> None:
    os.sched_setaffinity(0, {0})
    for key in (
        "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
        "POLARS_MAX_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[key] = "1"
    os.environ["ARROW_DEFAULT_MEMORY_POOL"] = "system"
    limit = 3 * 1024**3
    _, hard = resource.getrlimit(resource.RLIMIT_AS)
    if hard != resource.RLIM_INFINITY:
        limit = min(limit, hard)
    resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
    import pyarrow as pa

    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)
    from omq.research.adaptive_market import build_adaptive_market, load_adaptive_market

    began = perf_counter()
    bundle = build_adaptive_market()
    loaded = load_adaptive_market()
    if not loaded.native.closes.equals(bundle.native.closes):
        raise RuntimeError("Persisted calendar failed round trip")
    usage = resource.getrusage(resource.RUSAGE_SELF)
    print(
        f"ADAPTIVE MARKET COMPLETE assets={len(bundle.native.tickers)} "
        f"sessions={len(bundle.native.closes)} cash_rows={len(bundle.payouts)} "
        f"blackouts={len(bundle.blackouts)} elapsed_s={perf_counter() - began:.3f} "
        f"max_rss_mib={usage.ru_maxrss / 1024:.2f} affinity={sorted(os.sched_getaffinity(0))} "
        f"as_limit_bytes={limit} arrow_pool={pa.default_memory_pool().backend_name}",
        flush=True,
    )


if __name__ == "__main__":
    main()
