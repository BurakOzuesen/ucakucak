"""Create remote-to-office handoff zip for C172 randomized 3WP demo."""

from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ZIP = ROOT / "outputs" / "remote_handoff_c172_randomized_3wp.zip"

INCLUDE_PATHS: list[Path] = [
    ROOT / "outputs" / "demo_package_randomized_3wp_full",
    ROOT / "outputs" / "models" / "randomized_3wp_full_agent.zip",
    ROOT / "outputs" / "logs" / "leader_randomized_3wp_summary.md",
    ROOT / "outputs" / "logs" / "randomized_3wp_full_replay_audit_summary.json",
    ROOT / "outputs" / "logs" / "randomized_3wp_full_final_100ep_eval_summary.json",
    ROOT / "outputs" / "logs" / "next_task_f16_feasibility_spike.md",
    ROOT / "outputs" / "logs" / "remote_to_office_handoff_manifest.md",
    ROOT / "outputs" / "logs" / "environment_snapshot.md",
    ROOT / "README.md",
    ROOT / "OFFICE_SETUP_CHECKLIST.md",
    ROOT / "REPO_UPLOAD_GUIDANCE.md",
    ROOT / "requirements.txt",
    ROOT / "requirements_frozen_remote.txt",
    ROOT / "notes" / "setup_log.md",
]


def add_path(zf: zipfile.ZipFile, path: Path) -> int:
    added = 0
    if not path.exists():
        print(f"SKIP (missing): {path}")
        return 0
    if path.is_dir():
        for file in sorted(path.rglob("*")):
            if file.is_file():
                arcname = file.relative_to(ROOT).as_posix()
                zf.write(file, arcname)
                added += 1
    else:
        arcname = path.relative_to(ROOT).as_posix()
        zf.write(path, arcname)
        added += 1
    return added


def main() -> int:
    OUTPUT_ZIP.parent.mkdir(parents=True, exist_ok=True)
    if OUTPUT_ZIP.exists():
        OUTPUT_ZIP.unlink()

    total = 0
    with zipfile.ZipFile(OUTPUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in INCLUDE_PATHS:
            n = add_path(zf, path)
            total += n
            if n:
                print(f"Added {n} file(s) from {path.relative_to(ROOT)}")

    size_mb = OUTPUT_ZIP.stat().st_size / (1024 * 1024)
    print(f"\n=== Handoff Zip ===")
    print(f"Path: {OUTPUT_ZIP}")
    print(f"Files: {total}")
    print(f"Size: {size_mb:.2f} MB")
    return 0 if total > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
