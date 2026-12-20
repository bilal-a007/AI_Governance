"""Risk scoring, course method: score = likelihood x impact (each 1-5).
Bands (the instructor's solved-exam matrix; an ASSUMED teaching matrix, not a standard):
  1-4 Low | 5-9 Medium | 10-15 High | 16-25 Critical
# NIST MAP 5.1 (likelihood x magnitude), MANAGE 1.3 / 1.4 (treatment and residual risk)
"""


def score(likelihood, impact):
    """likelihood x impact, both must be whole numbers 1-5."""
    for name, v in (("likelihood", likelihood), ("impact", impact)):
        if not (isinstance(v, (int, float)) and 1 <= v <= 5 and int(v) == v):
            raise ValueError(f"{name} must be an integer 1-5, got {v!r}")
    return int(likelihood) * int(impact)


def band(s):
    """Band name for a score 1-25."""
    if s <= 4:
        return "Low"
    if s <= 9:
        return "Medium"
    if s <= 15:
        return "High"
    return "Critical"


def likelihood_from_rate(rate):
    """Map a measured rate (0-1) to the 1-5 likelihood scale:
    1 = under 1%, 2 = 1-5%, 3 = 5-15%, 4 = 15-30%, 5 = over 30%."""
    for lim, lik in ((0.01, 1), (0.05, 2), (0.15, 3), (0.30, 4)):
        if rate < lim:
            return lik
    return 5
