from omq.strategies.nasdaq_breadth import severe_warning


def test_severe_warning_uses_complete_observed_shares() -> None:
    # Given: 120 severe losses among 475 observed of 500 selected shares.
    severe_count = 120
    complete_count = 475

    # When: compute the predeclared 25% breadth warning.
    warning = severe_warning(severe_count, complete_count)

    # Then: the observed denominator warns even though 120/500 would not.
    assert warning is True
