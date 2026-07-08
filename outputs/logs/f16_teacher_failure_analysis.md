# F-16 Teacher Failure Analysis

Generated: 2026-07-08T10:35:36.834955+00:00

## Summary

| Scene | Captured | Failure Category | Min Dist (m) | Final Dist (m) | Max Roll (deg) |
|---|---:|---|---:|---:|---:|
| long_wp_east | 1/1 | PASS | 999 | nan | 0.0 |
| long_wp_north | 0/1 | BANK_LIMIT_TOO_LOW | 4800 | nan | 27.7 |
| three_wp_east | 2/3 | UNKNOWN | 2053 | nan | 0.0 |
| three_wp_north | 0/3 | BANK_LIMIT_TOO_LOW | 3000 | nan | 27.7 |

## East vs North Asymmetry

Initial heading is fixed at **90° (east)**. East-aligned waypoints require little or no turn;
north waypoints require a ~90° left turn that is limited by `max_bank_deg` and heading gain.

- East scenes: **3/4** waypoints captured
- North scenes: **0/4** waypoints captured

## long_wp_east vs three_wp_east

`three_wp_east` captures early waypoints at 3k/6k because heading aligns with the east track.
`long_wp_east` has a single waypoint at 8k; minimum distance likely falls just outside `capture_radius_m=1000` (~1053 m observed), indicating **CAPTURE_RADIUS_TOO_SMALL**.

## Prior Logs

- Prior teacher verdict: `F16_WAYPOINT_TEACHER_PARTIAL`
