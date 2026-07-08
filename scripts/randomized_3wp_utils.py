"""Path and artifact helpers for randomized 3WP campaign scripts."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "outputs"


def stage_slug(stage: str) -> str:
    return stage.replace("demo_3wp_randomized_", "").replace("demo_3wp_randomized", "full")


def strategy_config_path(stage: str) -> Path:
    return OUTPUT_DIR / "logs" / f"randomized_3wp_{stage_slug(stage)}_strategy_config.json"


def teacher_summary_path(stage: str) -> Path:
    return OUTPUT_DIR / "logs" / f"randomized_3wp_{stage_slug(stage)}_teacher_search_summary.json"


def model_path(stage: str) -> Path:
    return OUTPUT_DIR / "models" / f"randomized_3wp_{stage_slug(stage)}_agent.zip"


def model_dir(stage: str) -> Path:
    return OUTPUT_DIR / "models" / f"randomized_3wp_{stage_slug(stage)}_agent"


def train_log_path(stage: str) -> Path:
    return OUTPUT_DIR / "logs" / f"randomized_3wp_{stage_slug(stage)}_training_log.csv"


def eval_log_path(stage: str) -> Path:
    return OUTPUT_DIR / "logs" / f"randomized_3wp_{stage_slug(stage)}_eval_log.csv"


def training_summary_path(stage: str) -> Path:
    return OUTPUT_DIR / "logs" / f"randomized_3wp_{stage_slug(stage)}_training_summary.json"


def _suffix_tag(suffix: str | None) -> str:
    return f"_{suffix}" if suffix else ""


def eval_summary_path(stage: str, suffix: str | None = None) -> Path:
    slug = stage_slug(stage)
    tag = _suffix_tag(suffix)
    if suffix:
        return OUTPUT_DIR / "logs" / f"randomized_3wp_{slug}_{suffix}_eval_summary.json"
    return OUTPUT_DIR / "logs" / f"randomized_3wp_{slug}_eval_summary.json"


def eval_csv_path(stage: str, policy: str, suffix: str | None = None) -> Path:
    slug = stage_slug(stage)
    if suffix:
        return OUTPUT_DIR / "logs" / f"randomized_3wp_{slug}_{suffix}_eval_{policy}.csv"
    return OUTPUT_DIR / "logs" / f"randomized_3wp_{slug}_eval_{policy}.csv"


def comparison_plot_path(stage: str, suffix: str | None = None) -> Path:
    slug = stage_slug(stage)
    if suffix:
        return OUTPUT_DIR / "plots" / f"randomized_3wp_{slug}_{suffix}_ppo_vs_random_vs_teacher.png"
    return OUTPUT_DIR / "plots" / f"randomized_3wp_{slug}_ppo_vs_random_vs_teacher.png"


def full_replay_audit_csv_path() -> Path:
    return OUTPUT_DIR / "logs" / "randomized_3wp_full_replay_audit.csv"


def full_replay_audit_summary_path() -> Path:
    return OUTPUT_DIR / "logs" / "randomized_3wp_full_replay_audit_summary.json"


def full_capture_events_table_path() -> Path:
    return OUTPUT_DIR / "logs" / "randomized_3wp_full_capture_events_table.md"


def demo_package_dir() -> Path:
    return OUTPUT_DIR / "demo_package_randomized_3wp_full"


def training_curve_path(stage: str) -> Path:
    return OUTPUT_DIR / "plots" / f"randomized_3wp_{stage_slug(stage)}_training_curve.png"


def replay_manifest_path(stage: str) -> Path:
    return OUTPUT_DIR / "logs" / f"randomized_3wp_{stage_slug(stage)}_replay_manifest.json"


def replay_paths(stage: str, slot: int, *, policy: str = "ppo") -> dict[str, Path]:
    tag = f"{slot:02d}"
    slug = stage_slug(stage)
    if policy == "teacher":
        base = f"randomized_3wp_{slug}_teacher_replay_{tag}"
    else:
        base = f"randomized_3wp_{slug}_replay_{tag}"
    return {
        "trace": OUTPUT_DIR / "logs" / f"{base}_trace.csv",
        "capture_events": OUTPUT_DIR / "logs" / f"{base}_capture_events.csv",
        "gif": OUTPUT_DIR / "plots" / f"{base}.gif",
        "trajectory": OUTPUT_DIR / "plots" / f"{base}_trajectory.png",
        "distance": OUTPUT_DIR / "plots" / f"{base}_distance.png",
    }


def teacher_replay_manifest_path(stage: str) -> Path:
    return OUTPUT_DIR / "logs" / f"randomized_3wp_{stage_slug(stage)}_teacher_replay_manifest.json"


WARM_START_FIXED = OUTPUT_DIR / "models" / "demo_3wp_agent.zip"
