"""Compose degradations into a reproducible plan, with correlated bursts.

Order follows the imaging chain:
    camera warp -> scene (glare, dirt) -> optics (defocus, motion)
    -> sensor (low light) -> ISP (cheap phone) -> imperfect rectification

A plan is a list of steps (op, level, seed, static). Static steps (warp, glare,
dirt) reuse the same seed for every burst frame, like a glare spot that stays
put on the meter glass; dynamic steps (blur, noise, ISP) are re-drawn per frame
with a jittered level.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from meterread.degrade import ops

ORDER = ["perspective", "glare", "dirt", "defocus", "motion_blur", "low_light", "cheap_phone"]
STATIC = {"perspective", "glare", "dirt"}
DEFAULT_PROBS = {
    "perspective": 0.6, "glare": 0.4, "dirt": 0.3, "defocus": 0.4,
    "motion_blur": 0.5, "low_light": 0.4, "cheap_phone": 0.8,
}


@dataclass
class Step:
    op: str
    level: int
    seed: int
    static: bool

    def to_dict(self):
        return asdict(self)


@dataclass
class Plan:
    level: int  # nominal severity 0..5 (0 = clean)
    steps: list[Step]

    def to_dict(self):
        return {"level": self.level, "steps": [s.to_dict() for s in self.steps]}

    @property
    def ops(self) -> list[str]:
        return [s.op for s in self.steps]


def sample_plan(level: int, rng: np.random.Generator, probs: dict | None = None,
                only: list[str] | None = None) -> Plan:
    """Sample which ops are active and their levels.

    One active op is pinned to `level`, the others get level-1..level, so the
    nominal level is the worst degradation present. `only` forces a fixed op
    set (used for per-type evaluation, e.g. only=["glare"]).
    """
    if level not in range(6):
        raise ValueError("level must be in 0..5")
    if only is not None and any(op not in ORDER for op in only):
        raise ValueError("Unknown degradation operation in only")
    if level == 0:
        return Plan(0, [])
    probs = {**DEFAULT_PROBS, **(probs or {})}
    if only is not None:
        active = [o for o in ORDER if o in only]
    else:
        active = [o for o in ORDER if rng.random() < probs[o]]
        if not active:
            active = [ORDER[int(rng.integers(len(ORDER)))]]
    if not active:
        return Plan(level, [])
    pinned = active[int(rng.integers(len(active)))]
    steps = []
    for o in active:
        lv = level if o == pinned else int(rng.integers(max(1, level - 1), level + 1))
        steps.append(Step(o, lv, int(rng.integers(2**31 - 1)), o in STATIC))
    return Plan(level, steps)


def apply_plan(img_u8: np.ndarray, plan: Plan, frame: int = 0) -> np.ndarray:
    """Apply a plan to a clean uint8 RGB strip; returns uint8 RGB."""
    x = img_u8.astype(np.float32) / 255.0
    if not plan.steps:
        return img_u8.copy()
    H = None
    persp_step = None
    for st in plan.steps:
        seed = st.seed if st.static else st.seed + 7919 * frame
        rng = np.random.default_rng(seed)
        lv = st.level
        if not st.static and frame > 0:
            lv = int(np.clip(lv + rng.integers(-1, 2), 1, 5))
        if st.op == "perspective":
            H = ops.perspective_homography(x.shape[0], x.shape[1], lv, rng)
            if frame > 0:  # hand shake between burst frames: small extra shift
                jitter = np.eye(3, dtype=np.float64)
                jr = np.random.default_rng(st.seed + 104729 * frame)
                jitter[:2, 2] = jr.normal(0, 0.02 * x.shape[0], 2)
                H = jitter @ H
            persp_step = st
            x = ops.warp(x, H)
        else:
            x = ops.OPS[st.op](x, lv, rng)
    if H is not None:
        rng = np.random.default_rng(persp_step.seed + 31 * frame + 1)
        x = ops.imperfect_rectify(x, H, persp_step.level, rng)
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


def degrade(img_u8: np.ndarray, level: int, rng: np.random.Generator, n_frames: int = 1,
            probs: dict | None = None, only: list[str] | None = None):
    """Convenience: sample a plan and render `n_frames` burst frames."""
    plan = sample_plan(level, rng, probs, only)
    frames = [apply_plan(img_u8, plan, f) for f in range(n_frames)]
    return frames, plan


def roll_for_level(level: int, rng: np.random.Generator) -> float:
    """Rolling-wheel offset (bánh số đang chuyển) for a severity level 1..5."""
    if level <= 0:
        return 0.0
    return float(rng.uniform(0.1 * (level - 1), 0.1 * level))
