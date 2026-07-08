# F-16 Heading Alignment Matrix

Generated: 2026-07-08T11:35:12.527949+00:00

## Decision

- **Coordinate/bearing:** coordinate_bearing_ok_turn_intercept_problem
  - North captures at heading=0 (3/4) -> coordinate/bearing OK; failure at 90 is turn/intercept.
- **East alignment:** east_turn_intercept

## Matrix

| Scenario | Init Hdg | Captured | Final Dist (m) | Max Roll | Category |
|---|---:|---:|---:|---:|---|
| long_wp_east | 0 | 0/1 | nan | 32.6 | UNKNOWN |
| long_wp_east | 45 | 0/1 | nan | 32.6 | UNKNOWN |
| long_wp_east | 90 | 1/1 | nan | 0.0 | PASS |
| long_wp_east | 180 | 0/1 | nan | 33.2 | UNKNOWN |
| long_wp_north | 0 | 1/1 | nan | 0.0 | PASS |
| long_wp_north | 45 | 0/1 | nan | 33.2 | BANK_LIMIT_TOO_LOW |
| long_wp_north | 90 | 0/1 | nan | 33.2 | BANK_LIMIT_TOO_LOW |
| long_wp_north | 180 | 0/1 | nan | 33.2 | BANK_LIMIT_TOO_LOW |
| three_wp_east | 0 | 0/3 | nan | 32.6 | UNKNOWN |
| three_wp_east | 45 | 0/3 | nan | 32.6 | UNKNOWN |
| three_wp_east | 90 | 2/3 | nan | 0.0 | UNKNOWN |
| three_wp_east | 180 | 0/3 | nan | 33.2 | UNKNOWN |
| three_wp_north | 0 | 2/3 | nan | 0.0 | UNKNOWN |
| three_wp_north | 45 | 0/3 | nan | 33.2 | BANK_LIMIT_TOO_LOW |
| three_wp_north | 90 | 0/3 | nan | 33.2 | BANK_LIMIT_TOO_LOW |
| three_wp_north | 180 | 0/3 | nan | 33.2 | BANK_LIMIT_TOO_LOW |
