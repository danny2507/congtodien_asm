"""Consumption prior P(reading | history) over the integer kWh part.

Predictive model for the kWh used since the last recorded reading:
    mixture of  occupied: LogNormal(mu, sigma)   (robust estimate from past deltas)
                vacant:   Exponential(vacant_mean)
The vacancy weight comes from past vacant months (Beta-smoothed) and, when
available, the current water use (nước tụt về gần 0 -> nhiều khả năng phòng trống).
Months without a ledger entry scale the predictive by the number of elapsed months.

Robustness to wrong history (ghi sai, thay công tơ) is handled in fusion via an
outlier weight `eps`, not here.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from meterread.history.sim import SEASON, ObservedHistory


@dataclass
class PriorConfig:
    max_delta: int = 1500  # kWh window searched above the last reading
    vacant_threshold: float = 15.0  # kWh/month below which a month counts as vacant
    vacant_mean: float = 3.0
    sigma_floor: float = 0.2
    sigma_default: float = 0.6
    mu_default: float = float(np.log(120.0))
    beta_vacant: tuple[float, float] = (1.0, 9.0)
    use_season: bool = True
    use_water: bool = True
    water_vacant_threshold: float = 0.5  # m3


@dataclass
class DeltaPrior:
    base: int  # integer kWh of the last recorded reading
    pmf: np.ndarray  # P(current_int - base = d), d = 0..max_delta
    months: int
    p_vacant: float


def history_only_map(prior: DeltaPrior | None, n_digits: int) -> int | None:
    """Forecast the current reading from history alone, within the meter range.

    No image likelihood or ground truth enters this baseline. Missing history,
    or a prior entirely outside the meter's range, yields abstention (None).
    """
    if n_digits < 1:
        raise ValueError('n_digits must be positive')
    if prior is None:
        return None
    values = prior.base + np.arange(len(prior.pmf))
    keep = (values >= 0) & (values < 10 ** n_digits)
    if not keep.any():
        return None
    return int(values[keep][np.argmax(prior.pmf[keep])])


class ConsumptionPrior:
    def __init__(self, cfg: PriorConfig | None = None):
        self.cfg = cfg or PriorConfig()

    def _monthly_stats(self, hist: ObservedHistory):
        c = self.cfg
        r = hist.readings
        deltas = []
        for i in range(1, len(r)):  # only consecutive recorded months
            if r[i] is not None and r[i - 1] is not None:
                deltas.append(r[i] - r[i - 1])
        deltas = np.array([d for d in deltas if d >= 0], float)  # negatives = ledger errors
        occ = deltas[deltas >= c.vacant_threshold]
        n_vac = int((deltas < c.vacant_threshold).sum())
        a, b = c.beta_vacant
        p_vac = (n_vac + a) / (len(deltas) + a + b)
        if len(occ) >= 2:
            logs = np.log(occ)
            mu = float(np.median(logs))
            sigma = max(float(1.4826 * np.median(np.abs(logs - mu))), c.sigma_floor)
        elif len(occ) == 1:
            mu, sigma = float(np.log(occ[0])), c.sigma_default
        else:
            mu, sigma = c.mu_default, c.sigma_default * 1.5
        return mu, sigma, p_vac

    def __call__(self, hist: ObservedHistory | None) -> DeltaPrior | None:
        if hist is None or hist.last is None:
            return None
        c = self.cfg
        last, months = hist.last
        mu, sigma, p_vac = self._monthly_stats(hist)
        if c.use_season and hist.month_of_year is not None:
            mu += float(np.log(SEASON[hist.month_of_year]) - np.log(SEASON.mean()))
        if c.use_water and hist.current_water is not None:
            # likelihood ratio of observed water under vacant vs occupied (simple, to be fit on the ledger)
            lr = 6.0 if hist.current_water < c.water_vacant_threshold else 0.15
            odds = p_vac / (1 - p_vac) * lr
            p_vac = odds / (1 + odds)
        # k elapsed months: sum of k lognormals ~ lognormal with matched mean/var
        m1 = np.exp(mu + sigma ** 2 / 2)
        v1 = (np.exp(sigma ** 2) - 1) * np.exp(2 * mu + sigma ** 2)
        mk, vk = months * m1, months * v1
        sig_k = np.sqrt(np.log(1 + vk / mk ** 2))
        mu_k = np.log(mk) - sig_k ** 2 / 2
        base = int(np.floor(last))
        frac = last - base
        # integer part delta d covers continuous usage in [d - frac, d + 1 - frac)
        edges = np.arange(c.max_delta + 2, dtype=float) - frac
        edges[0] = 0.0
        e = np.clip(edges, 0, None)
        occ_cdf = stats.lognorm.cdf(e, s=sig_k, scale=np.exp(mu_k))
        vac_cdf = stats.gamma.cdf(e, a=months, scale=c.vacant_mean)
        pmf = (1 - p_vac) * np.diff(occ_cdf) + p_vac * np.diff(vac_cdf)
        pmf = np.clip(pmf, 1e-12, None)
        pmf /= pmf.sum()
        return DeltaPrior(base=base, pmf=pmf, months=months, p_vacant=float(p_vac))
