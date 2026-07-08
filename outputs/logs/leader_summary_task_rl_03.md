# JSBSim RL Random 3WP — 3/3 Attempt Leader Summary (AUDITED)

## One-line Answer

**Hayır** — önceki 3/3 iddiası geçersiz (inflated capture radius).

## Audit Result

| Alan | Değer |
|---|---|
| Önceki 3/3 geçerli mi | **no** |
| Orijinal capture_radius_m | 472.5 |
| Path length | 102.7 m |
| Max WP dist from start | 574.3 m |

### Capture event distances

- WP1 @ step 1: **327.6 m** (ratio 0.693) — strict 150 m: FAIL
- WP2 @ step 2: **431.9 m** (ratio 0.914) — strict 150 m: FAIL
- WP3 @ step 69: **471.9 m** (ratio 0.999) — strict 150 m: FAIL

## Strict Eval (capture_radius_m=150, 20 ep)

| Metrik | Değer |
|---|---|
| mean_captured | 0.0 / 3 |
| max_captured | 0 / 3 |
| success_rate_all | 0% |
| crash_rate | 100% |

## Evidence Paths

- Audited plot: `outputs/plots/random_3wp_3of3_success_trajectory_audited.png`
- Capture events CSV: `outputs/logs/random_3wp_capture_events_audit.csv`
- Strict eval summary: `outputs/logs/ppo_random_3wp_strict_eval_summary.json`

## What This Means

JSBSim + Gymnasium + SB3 pipeline çalışıyor; ancak 3/3 başarı iddiası **aşırı geniş capture radius** nedeniyle fiziksel waypoint ziyaretini yansıtmıyor. Lider demosu olarak kullanılamaz.

## Caveat

Assisted guidance + residual RL demonstrator; production autopilot değil.

## Next Step

1. `capture_radius_m=150` strict curriculum
2. Teacher ≥2/3 strict altında
3. PPO strict env'de yeniden eğitim
4. Capture event log + audited plot her başarı iddiasında zorunlu
