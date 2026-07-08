# Repo Upload Guidance

Remote → office transfer notes. **No commit required tonight**; use this when pushing to company repo.

## Recommended to commit / push

- `src/`
- `scripts/`
- `configs/` (if present and relevant)
- `README.md`
- `notes/`
- `report/`
- `requirements.txt`
- `requirements_frozen_remote.txt`
- `OFFICE_SETUP_CHECKLIST.md`
- `REPO_UPLOAD_GUIDANCE.md`
- `outputs/logs/remote_to_office_handoff_manifest.md`
- `outputs/logs/environment_snapshot.md`
- `outputs/logs/leader_randomized_3wp_summary.md`
- `outputs/logs/next_task_f16_feasibility_spike.md`
- Small JSON summaries (audit, eval) if team wants logs in git

## Usually do not commit large artifacts

- `outputs/models/*.zip`
- `outputs/plots/*.gif`
- `outputs/demo_package_randomized_3wp_full/*.gif`
- Huge CSV training logs
- Checkpoint directories under `outputs/models/*/`

## But preserve separately

- `outputs/remote_handoff_c172_randomized_3wp.zip`
- Company shared drive / artifact storage / USB
- Or attach zip to internal ticket

## Critical warning

If `outputs/` is gitignored, the **demo package** and **model** will **not** transfer via git alone.

**Always use handoff zip** (`outputs/remote_handoff_c172_randomized_3wp.zip`) or copy `outputs/demo_package_randomized_3wp_full/` + `outputs/models/randomized_3wp_full_agent.zip` manually.

## Suggested push workflow (office morning)

```powershell
git add src/ scripts/ README.md notes/ report/ requirements*.txt OFFICE_SETUP_CHECKLIST.md REPO_UPLOAD_GUIDANCE.md
git add outputs/logs/*.md outputs/logs/*_summary.json
git commit -m "C172 randomized 3WP demonstrator close-out and office handoff docs"
git push
```

Transfer zip outside git:

```powershell
# Copy to shared location
Copy-Item outputs\remote_handoff_c172_randomized_3wp.zip \\shared\path\
```
