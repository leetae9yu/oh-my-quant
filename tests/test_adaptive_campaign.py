from scripts.run_adaptive_campaign import next_signal, resource_action


def test_resource_pressure_pauses_before_user_cpu_limit() -> None:
    assert resource_action(85, 4096, 0) == "pause"
    assert resource_action(93, 4096, 0) == "pause"
    assert resource_action(20, 2047, 10) == "pause"


def test_resource_recovery_requires_both_memory_and_observed_headroom() -> None:
    assert resource_action(49, 2560, 5) == "resume"
    assert resource_action(49, 2560, 4) == "hold"
    assert resource_action(49, 2559, 5) == "hold"
    assert resource_action(50, 4096, 10) == "hold"


def test_signal_dependencies_never_run_by_timing_luck() -> None:
    pending = ["P12", "P14", "P01", "P02"]
    assert next_signal(pending, set()) == "P01"
    assert next_signal(["P12", "P14"], {"P01"}) is None
    assert next_signal(["P12", "P14"], {"P02"}) == "P14"
    assert next_signal(["P12"], {"P01", "P08", "P13", "P19"}) == "P12"
