"""Synthetic monthly readings for rental rooms + controlled history errors.

This is the placeholder generator (má»¥c 4.3). Its parameters are hand-set until
the real ledger (sá»• Ä‘iá»‡n nÆ°á»›c) arrives; then `fit_from_ledger` should replace
ROOM_TYPES / transition probabilities with estimates.

Model per room:
  occupancy: 2-state Markov chain (occupied / vacant), tenant change on re-occupy
  occupied kWh/month ~ LogNormal(log(base * season[m] * u_t), sigma), u_t a
      tenant-level factor shared with water use (electricity-water correlation)
  vacant kWh/month ~ Exponential(vacant_mean)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

ROOM_TYPES = {  # base kWh/month, sigma, water m3/month
    "single": (70.0, 0.25, 3.0),
    "couple": (140.0, 0.25, 5.0),
    "heavy": (280.0, 0.30, 7.0),  # mÃ¡y láº¡nh, náº¥u Äƒn
}
TYPE_PROBS = (0.45, 0.4, 0.15)
# South Vietnam: hot season Mar-Jun, cooler Nov-Jan (index 0 = January)
SEASON = np.array([0.88, 0.95, 1.1, 1.25, 1.3, 1.2, 1.05, 1.0, 1.0, 0.98, 0.92, 0.88])


@dataclass
class RoomSeries:
    room_id: int
    start_month: int  # 0..11 month-of-year of index 0
    readings: np.ndarray  # true cumulative kWh at end of each month (float, 0.1 kWh)
    occupied: np.ndarray  # bool per month
    water: np.ndarray  # m3 used per month
    types: list[str] = field(default_factory=list)

    @property
    def deltas(self) -> np.ndarray:
        return np.diff(self.readings)


def simulate_room(room_id: int, n_months: int, rng: np.random.Generator,
                  p_leave: float = 0.06, p_fill: float = 0.45, vacant_mean: float = 2.5,
                  start_reading: float | None = None) -> RoomSeries:
    start_month = int(rng.integers(12))
    reading = float(start_reading if start_reading is not None else rng.uniform(0, 60000))
    occ = rng.random() > 0.1
    rtype = rng.choice(list(ROOM_TYPES), p=TYPE_PROBS)
    tenant = float(rng.lognormal(0, 0.3))
    readings, occs, water, types = [reading], [], [], []
    for t in range(n_months):
        if occ and rng.random() < p_leave:
            occ = False
        elif not occ and rng.random() < p_fill:
            occ = True
            rtype = rng.choice(list(ROOM_TYPES), p=TYPE_PROBS)
            tenant = float(rng.lognormal(0, 0.3))
        base, sig, wbase = ROOM_TYPES[rtype]
        m = (start_month + t) % 12
        if occ:
            shared = rng.normal(0, 0.15)  # common shock to electricity and water
            kwh = float(np.exp(np.log(base * SEASON[m] * tenant) + shared + rng.normal(0, sig)))
            w = float(np.exp(np.log(wbase * tenant) + shared + rng.normal(0, 0.25)))
        else:
            kwh = float(rng.exponential(vacant_mean))
            w = float(rng.exponential(0.1))
        reading += round(kwh, 1)
        readings.append(round(reading, 1))
        occs.append(occ)
        water.append(round(w, 1))
        types.append(str(rtype))
    return RoomSeries(room_id, start_month, np.array(readings), np.array(occs), np.array(water), types)


@dataclass
class ObservedHistory:
    """What the landlord's ledger shows: may be missing, mistyped or reset."""
    readings: list[float | None]  # one entry per past month, oldest first
    water: list[float | None] | None = None
    month_of_year: int | None = None  # month index (0..11) of the reading to predict
    current_water: float | None = None  # water used this month, if read at the same visit
    errors: list[str] = field(default_factory=list)  # injected error log

    @property
    def last(self) -> tuple[float, int] | None:
        """(last recorded reading, months elapsed since it)."""
        for k, r in enumerate(reversed(self.readings)):
            if r is not None:
                return r, k + 1
        return None


SCENARIOS = ("clean", "missing", "wrong_digit", "replaced", "none")


def inject_errors(true_past: np.ndarray, scenario: str, rng: np.random.Generator,
                  n_int: int = 5) -> tuple[list[float | None], list[str]]:
    """Corrupt the past readings according to an evaluation scenario (E3)."""
    if not isinstance(n_int,(int,np.integer)) or n_int<1:
        raise ValueError('n_int must be a positive integer')
    obs: list[float | None] = [float(r) for r in true_past]
    log: list[str] = []
    n = len(obs)
    if n == 0:
        if scenario not in SCENARIOS:
            raise ValueError(scenario)
        return [], ['no_history']
    if scenario == "clean":
        pass
    elif scenario == "missing":  # last 1-2 months not recorded + a random gap
        k = min(n, int(rng.integers(1, 3)))
        for i in range(n - k, n):
            obs[i] = None
        if n > 4:
            obs[int(rng.integers(0, n - k - 1))] = None
        log.append(f"missing_last_{k}")
    elif scenario == "wrong_digit":  # typo in hundreds/thousands of the last entry
        positions = [max(0, n_int - 3), max(0, n_int - 4)]
        pos = int(rng.choice(positions))  # hundreds/thousands when present
        r = int(obs[-1])
        digits = list(str(r).zfill(n_int))
        old = digits[pos]
        digits[pos] = str((int(old) + int(rng.integers(1, 10))) % 10)
        obs[-1] = float(int("".join(digits))) + (obs[-1] - r)
        log.append(f"wrong_digit_pos{pos}:{old}->{digits[pos]}")
    elif scenario == "replaced":  # meter swapped after the last ledger entry
        log.append("meter_replaced")
    elif scenario == "none":
        obs = []
        log.append("no_history")
    else:
        raise ValueError(scenario)
    return obs, log


def make_case(rng: np.random.Generator, n_hist: int = 12, scenario: str = "clean", n_int: int = 5):
    """One evaluation case: observed history + true current reading (0.1 kWh units)."""
    if not isinstance(n_hist,(int,np.integer)) or n_hist<0:
        raise ValueError('n_hist must be a nonnegative integer')
    if not isinstance(n_int,(int,np.integer)) or n_int<1:
        raise ValueError('n_int must be a positive integer')
    room = simulate_room(0, n_hist + 1, rng)
    true_current = room.readings[-1]
    past = room.readings[1:-1] if n_hist else room.readings[:0]
    obs, log = inject_errors(past, scenario, rng, n_int)
    if scenario == "replaced":  # new meter starts near zero
        true_current = round(float(rng.uniform(0, 300)), 1)
    hist = ObservedHistory(readings=obs, water=list(room.water[:-1]) if scenario != "none" else None,
                           month_of_year=(room.start_month + n_hist) % 12, errors=log,
                           current_water=float(room.water[-1]) if scenario != "none" else None)
    return hist, true_current, room

