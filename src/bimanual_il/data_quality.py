"""Task 1: data quality check on human teleoperation demos.

YOU implement every function marked `TODO (you)`. Everything else is plumbing.
Done when: `pytest tests/test_task1.py` passes.

Why this matters: a policy trained on 50 demos copies whatever is in them.
One demo with a frozen camera or a sensor glitch is 2% of the training data.
In NEURA Gym, this check runs right after a teleoperation session, while the
operator is still on site and can re-record the bad demo.

All images are uint8 (T, H, W, 3). All thresholds live in QualityConfig.
"""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from bimanual_il.episode import JOINT_NAMES, Episode

# Issue codes. Use exactly these strings.
LENGTH = "LENGTH"                # too short / too long / state, action, images lengths differ
NON_FINITE = "NON_FINITE"        # NaN or inf in state or action
ACTION_RANGE = "ACTION_RANGE"    # action outside the range seen in the rest of the dataset
DARK_FRAMES = "DARK_FRAMES"      # camera covered, lights off, exposure broken
FROZEN_CAMERA = "FROZEN_CAMERA"  # image stops changing while the robot moves
IDLE = "IDLE"                    # operator paused: actions do not change for too long


@dataclass
class QualityConfig:
    """Thresholds. Defaults were chosen from statistics of the real dataset (50 episodes)."""

    # Length (frames). Real episodes are 400 frames (8 s at 50 Hz).
    min_length: int = 300
    max_length: int = 500
    # Action range: bounds = dataset quantiles, widened by margin * (high - low) on each side.
    range_quantiles: tuple[float, float] = (0.005, 0.995)
    range_margin: float = 0.25
    # Dark frames: frame mean (0-255) below dark_threshold counts as dark.
    dark_threshold: float = 15.0
    max_dark_fraction: float = 0.02
    # Frozen camera: mean |image_t - image_{t-1}| (0-255) below frozen_pixel_eps
    # while max |state_t - state_{t-1}| (rad) above motion_eps.
    frozen_pixel_eps: float = 0.05
    motion_eps: float = 2e-3
    max_frozen_frames: int = 10  # 0.2 s at 50 Hz
    # Idle: max |action_t - action_{t-1}| (rad) below idle_eps.
    idle_eps: float = 1e-3
    max_idle_seconds: float = 2.0


@dataclass
class Issue:
    code: str      # one of the codes above
    message: str   # human-readable, include the numbers (e.g. "longest idle 3.1 s > 2.0 s")


@dataclass
class EpisodeReport:
    index: int
    length: int
    issues: list[Issue] = field(default_factory=list)
    action_min: list[float] = field(default_factory=list)  # per joint, 14 values
    action_max: list[float] = field(default_factory=list)  # per joint, 14 values

    @property
    def ok(self) -> bool:
        return not self.issues


# --------------------------------------------------------------------------- #
# TODO (you): helpers
# --------------------------------------------------------------------------- #


def longest_true_run(mask: np.ndarray) -> int:
    """Length of the longest run of consecutive True values in a 1-D bool array.

    longest_true_run(np.array([0, 1, 1, 0, 1, 1, 1, 0], bool)) == 3
    longest_true_run(np.array([], bool)) == 0

    Hint: a Python loop over the array is fine (400 elements). A vectorised version
    pads the mask with False on both ends and uses np.diff to find run starts and ends.
    """
    best = 0          # longest run seen so far
    current = 0       # length of the run you're in right now
    for x in mask:
        if x:
            current += 1      # True: the run gets one longer
        else:
            current = 0       # False: the run is broken, start over
        best = max(best, current)   # keep whichever is bigger
    return best


# --------------------------------------------------------------------------- #
# TODO (you): per-episode checks. Each returns an Issue, or None if the check passes.
# --------------------------------------------------------------------------- #


def check_length(ep: Episode, cfg: QualityConfig) -> Issue | None:
    
    n_state, n_action, n_images = len(ep.state), len(ep.action), len(ep.images)
    if not (n_state == n_action == n_images):
        return Issue(LENGTH, f"stream lengths differ: state={n_state}, "
                             f"action={n_action}, images={n_images}")
    n = len(ep)
    if not (cfg.min_length <= n <= cfg.max_length):
        return Issue(LENGTH, f"{n} frames, outside [{cfg.min_length}, {cfg.max_length}]")
    return None


def check_finite(ep: Episode) -> Issue | None:
    
    bad = int((~np.isfinite(ep.state)).sum() + (~np.isfinite(ep.action)).sum())
    if bad:
        return Issue(NON_FINITE, f"{bad} non-finite values in state/action")
    return None



def compute_action_bounds(
    episodes: list[Episode], cfg: QualityConfig
) -> tuple[np.ndarray, np.ndarray]:
    """Per-joint (low, high) bounds, each shape (14,), from ALL episodes together.

    low, high = quantiles cfg.range_quantiles over all frames (finite values only),
    then widen each side by cfg.range_margin * (high - low).

    Hints:
    - Concatenate all actions to (N, 14). NaN/inf would poison the quantiles:
      replace non-finite values with NaN and use np.nanquantile(..., axis=0).
    - Why quantiles and not min/max: one glitching episode must not widen the bounds
      enough to hide itself.
    - Why data-driven and not hardware limits: the robot can reach poses the task never
      needs. A demo far outside the task's normal range is suspicious even if it is
      physically possible.
    """

    a = np.concatenate([ep.action for ep in episodes], axis=0)  # (N, 14), a new array
    a[~np.isfinite(a)] = np.nan                                  # inf/-inf/nan all become nan
    low, high = np.nanquantile(a, cfg.range_quantiles, axis=0)   # each (14,)
    margin = cfg.range_margin * (high - low)                     # (14,), one per joint
    return low - margin, high + margin



def check_action_range(ep: Episode, low: np.ndarray, high: np.ndarray) -> Issue | None:
    """ACTION_RANGE if any finite action value is below low or above high (per joint).
    Name the joints (JOINT_NAMES) in the message.

    Hint: ignore non-finite values here (check_finite reports them). Comparisons with
    NaN are False, so `a < low` already ignores NaN, but `inf > high` is True: mask it.
    """

    a = ep.action                                       # (T, 14)
    outside = ((a < low) | (a > high)) & np.isfinite(a) # (T, 14) True = bad value
    bad = np.flatnonzero(outside.any(axis=0))           # indices of joints with any bad frame
    if len(bad) == 0:
        return None
    names = ", ".join(JOINT_NAMES[j] for j in bad)
    return Issue(ACTION_RANGE, f"actions outside bounds on: {names}")



def check_dark_frames(ep: Episode, cfg: QualityConfig) -> Issue | None:
    """DARK_FRAMES if the fraction of frames with mean pixel value < cfg.dark_threshold
    is above cfg.max_dark_fraction.

    Hint: mean over axes (1, 2, 3) gives one brightness value per frame.
    """
    brightness = ep.images.mean(axis=(1, 2, 3))
    dark = brightness < cfg.dark_threshold
    fraction = float(dark.mean()) if len(dark) else 0.0
    if fraction > cfg.max_dark_fraction:
        return Issue(DARK_FRAMES, f"{int(dark.sum())} of {len(dark)} frames dark ({fraction:.0%})")
    return None



def check_frozen_camera(ep: Episode, cfg: QualityConfig) -> Issue | None:
    """FROZEN_CAMERA if, for more than cfg.max_frozen_frames consecutive frame pairs,
    the image does not change (mean abs diff < frozen_pixel_eps) while the robot moves
    (max abs state diff > motion_eps).

    Hints:
    - Convert images to float (or int16) BEFORE subtracting: uint8 wraps around (3 - 5 = 254).
    - Both diffs have length T - 1. Combine the two bool arrays with &, then longest_true_run.
    - Why require motion: if the robot stands still, an unchanged image is correct.
      A real USB camera that stalls repeats its last frame while the arm keeps moving.
    """
    img = ep.images.astype(np.float32)
    img_change = np.abs(np.diff(img, axis=0)).mean(axis=(1, 2, 3))
    moved = np.abs(np.diff(ep.state, axis=0)).max(axis=1)
    frozen = (img_change < cfg.frozen_pixel_eps) & (moved > cfg.motion_eps)
    run = longest_true_run(frozen)
    if run > cfg.max_frozen_frames:
        return Issue(FROZEN_CAMERA, f"image unchanged for {run} frame pairs while the robot moved")
    return None


def check_idle(ep: Episode, cfg: QualityConfig) -> Issue | None:
    """IDLE if the longest stretch where max abs action diff < cfg.idle_eps is longer than
    cfg.max_idle_seconds. Convert frames to seconds with ep.fps.

    Hint: idle stretches teach the policy to stand still. At inference the robot then
    freezes in that pose, because "doing nothing" was a valid demonstrated action.
    """
    change = np.abs(np.diff(ep.action, axis=0)).max(axis=1)
    idle = change < cfg.idle_eps
    seconds = longest_true_run(idle) / ep.fps
    if seconds > cfg.max_idle_seconds:
        return Issue(IDLE, f"idle for {seconds:.1f} s (limit {cfg.max_idle_seconds} s)")
    return None


# --------------------------------------------------------------------------- #
# TODO (you): run everything
# --------------------------------------------------------------------------- #


def check_dataset(episodes: list[Episode], cfg: QualityConfig | None = None) -> list[EpisodeReport]:
    """Run all checks on all episodes. Returns one EpisodeReport per episode, same order.

    Steps:
    1. cfg defaults to QualityConfig().
    2. Bounds from compute_action_bounds over all episodes (computed once).
    3. Per episode: run every check, keep the non-None issues.
    4. Fill action_min / action_max per joint (np.nanmin / np.nanmax, as Python floats).

    Hint: if check_length finds mismatched stream lengths, the other checks may index
    out of range. Decide: skip them, or truncate to the shortest stream. Say which in a comment.
    """
    cfg = cfg or QualityConfig()
    low, high = compute_action_bounds(episodes, cfg)  # once, from all episodes

    reports = []
    for ep in episodes:
        issues = []
        length_issue = check_length(ep, cfg)
        if length_issue is not None:
            issues.append(length_issue)

        # Decision: if state, action and images have different lengths, SKIP the other
        # checks (do not truncate). A dropped frame can be anywhere in the episode, so
        # cutting to the shortest stream still leaves every frame after the drop paired
        # with the wrong image. The checks would then judge misaligned data. The LENGTH
        # issue already rejects the episode, and the operator re-records it.
        mismatched = not (len(ep.state) == len(ep.action) == len(ep.images))
        if not mismatched:
            for issue in (
                check_finite(ep),
                check_action_range(ep, low, high),
                check_dark_frames(ep, cfg),
                check_frozen_camera(ep, cfg),
                check_idle(ep, cfg),
            ):
                if issue is not None:
                    issues.append(issue)

        reports.append(EpisodeReport(
            index=ep.index,
            length=len(ep),
            issues=issues,
            action_min=[float(v) for v in np.nanmin(ep.action, axis=0)],
            action_max=[float(v) for v in np.nanmax(ep.action, axis=0)],
        ))
    return reports


# --------------------------------------------------------------------------- #
# Plumbing: report writing
# --------------------------------------------------------------------------- #


def write_report(reports: list[EpisodeReport], out_dir: str | Path) -> Path:
    """Write report.json and report.md into out_dir. Returns the path of report.md."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps([asdict(r) for r in reports], indent=2))

    bad = [r for r in reports if not r.ok]
    counts: dict[str, int] = {}
    for r in reports:
        for i in r.issues:
            counts[i.code] = counts.get(i.code, 0) + 1

    lines = [
        "# Data quality report",
        "",
        f"Episodes: {len(reports)}, passed: {len(reports) - len(bad)}, flagged: {len(bad)}",
        "",
        "| Issue | Episodes |",
        "| --- | --- |",
        *[f"| {c} | {n} |" for c, n in sorted(counts.items())],
        "",
        "## Flagged episodes",
        "",
        "| Episode | Length | Issues |",
        "| --- | --- | --- |",
        *[
            f"| {r.index} | {r.length} | " + "<br>".join(f"{i.code}: {i.message}" for i in r.issues) + " |"
            for r in bad
        ],
        "",
        "## Action range per episode (min..max per joint)",
        "",
        "| Episode | " + " | ".join(JOINT_NAMES) + " |",
        "| --- | " + " | ".join("---" for _ in JOINT_NAMES) + " |",
        *[
            f"| {r.index} | "
            + " | ".join(f"{lo:.2f}..{hi:.2f}" for lo, hi in zip(r.action_min, r.action_max))
            + " |"
            for r in reports
        ],
        "",
    ]
    md = out_dir / "report.md"
    md.write_text("\n".join(lines))
    return md
