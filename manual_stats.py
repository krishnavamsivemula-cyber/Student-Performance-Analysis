"""
Manual statistical helpers using lists, tuples, loops, and recursion.
These mirror what libraries do so you can see how the math works step by step.
"""

from __future__ import annotations

import math
from typing import Any, List, Optional, Sequence, Tuple, Union

import pandas as pd

Number = Union[int, float]


def is_missing(value: Any) -> bool:
    """Return True if a value should be treated as missing (None or NaN)."""
    if value is None:
        return True
    try:
        if pd.isna(value):
            return True
    except TypeError:
        pass
    if isinstance(value, float) and math.isnan(value):
        return True
    return False


def recursive_sum(numbers: Sequence[Number]) -> float:
    """
    Sum a sequence using recursion (empty list returns 0).
    Demonstrates recursion required by the project specification.
    """
    if len(numbers) == 0:
        return 0.0
    return float(numbers[0]) + recursive_sum(numbers[1:])


def recursive_length(items: Sequence[Any]) -> int:
    """Count items in a sequence using recursion."""
    if not items:
        return 0
    return 1 + recursive_length(items[1:])


def manual_mean(values: Sequence[Any]) -> float:
    """
    Arithmetic mean using a for-loop (not pandas).
    Skips missing values. Uses recursive_sum for the total to reuse recursion.
    """
    nums: List[float] = []
    for v in values:
        if not is_missing(v):
            try:
                nums.append(float(v))
            except (TypeError, ValueError):
                continue
    if len(nums) == 0:
        return 0.0
    total = recursive_sum(nums)
    return total / float(len(nums))


def manual_median(values: Sequence[Any]) -> float:
    """
    Median using sorted() and indexing (loops could also be used to sort).
    Missing values are ignored.
    """
    nums: List[float] = []
    for v in values:
        if not is_missing(v):
            try:
                nums.append(float(v))
            except (TypeError, ValueError):
                continue
    if len(nums) == 0:
        return 0.0
    nums.sort()
    n = len(nums)
    mid = n // 2
    if n % 2 == 1:
        return nums[mid]
    return (nums[mid - 1] + nums[mid]) / 2.0


def manual_mode(values: Sequence[Any]) -> Optional[float]:
    """
    Mode using a dictionary frequency count and loops.
    If there is a tie, the smallest value among tied modes is returned.
    """
    nums: List[float] = []
    for v in values:
        if not is_missing(v):
            try:
                nums.append(float(v))
            except (TypeError, ValueError):
                continue
    if len(nums) == 0:
        return None
    counts: dict = {}
    for x in nums:
        counts[x] = counts.get(x, 0) + 1
    best_val: Optional[float] = None
    best_count = -1
    for val, cnt in counts.items():
        if cnt > best_count:
            best_count = cnt
            best_val = val
        elif cnt == best_count:
            if best_val is None or val < best_val:
                best_val = val
    return best_val


def recursive_min(numbers: Sequence[Number]) -> Optional[float]:
    """Minimum of a non-empty numeric list using recursion."""
    if len(numbers) == 0:
        return None
    if len(numbers) == 1:
        return float(numbers[0])
    rest = recursive_min(numbers[1:])
    if rest is None:
        return float(numbers[0])
    return float(numbers[0]) if float(numbers[0]) < rest else rest


def recursive_max(numbers: Sequence[Number]) -> Optional[float]:
    """Maximum of a non-empty numeric list using recursion."""
    if len(numbers) == 0:
        return None
    if len(numbers) == 1:
        return float(numbers[0])
    rest = recursive_max(numbers[1:])
    if rest is None:
        return float(numbers[0])
    return float(numbers[0]) if float(numbers[0]) > rest else rest


def manual_min_max(values: Sequence[Any]) -> Tuple[Optional[float], Optional[float]]:
    """
    Return (min, max) as a tuple using manual filtering then recursive min/max.
    """
    nums: List[float] = []
    for v in values:
        if not is_missing(v):
            try:
                nums.append(float(v))
            except (TypeError, ValueError):
                continue
    if len(nums) == 0:
        return (None, None)
    return (recursive_min(nums), recursive_max(nums))


def pandas_stats_compare(series: "pd.Series") -> Tuple[float, float, Optional[float], float, float]:
    """Compute mean, median, mode, min, max using pandas for side-by-side comparison."""
    s = pd.to_numeric(series, errors="coerce").dropna()
    if len(s) == 0:
        return (0.0, 0.0, None, 0.0, 0.0)
    mode_series = s.mode()
    mode_val = float(mode_series.iloc[0]) if len(mode_series) > 0 else None
    return (float(s.mean()), float(s.median()), mode_val, float(s.min()), float(s.max()))
