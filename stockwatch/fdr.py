"""False-discovery correction for results across many words or people."""
import numpy as np


def benjamini_hochberg(p_values) -> np.ndarray:
    """Adjusted p-values, in the order given.

    Calling a result a discovery when its adjusted value is at most q keeps the expected share
    of false discoveries at or below q. The k-th smallest of n p-values becomes p * n / k,
    then each is lowered to the smallest adjusted value among the larger p-values.
    A missing value or one outside 0 to 1 raises: dropping it would change n and every other answer.
    """
    p = np.asarray(p_values, dtype=float)
    if p.ndim != 1:
        raise ValueError("p_values must be one list of numbers")
    if np.isnan(p).any() or ((p < 0) | (p > 1)).any():
        raise ValueError("every p-value must be a number from 0 to 1")
    order = np.argsort(p)
    scaled = p[order] * len(p) / np.arange(1, len(p) + 1)
    adjusted = np.empty(len(p))
    # never above 1: the largest p-value is scaled by n / n
    adjusted[order] = np.minimum.accumulate(scaled[::-1])[::-1]
    return adjusted
