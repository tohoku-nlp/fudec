def check_positive(x: int) -> None:
    """Checks that an integer is positive.

    Args:
        x (int): Integer value.

    Raises:
        ValueError: If `x` is not positive.
    """
    if x < 1:
        raise ValueError(f"Expected a positive integer, got {x}.")
