# Mismatch audit

## Sources

| Source | Used | Note |
|---|---|---|
| results_and_odds | Football-Data.co.uk | refreshed |
| xg | fpl_core_rescaled | multiplied by 1.135 |
| elo | archived Club Elo snapshots | Coventry's last Club Elo rating before promotion (Jan 2026) was shrunk halfway towards the average promoted club. Hull's last Club Elo rating before promotion (Jan 2026) was shrunk halfway towards the average promoted club. Ipswich's last Club Elo rating before promotion (Jan 2026) was shrunk halfway towards the average promoted club. |

## Coverage by season

| Season | Results | xG rows | Joined | Pinnacle | Bet365 | Elo | Oldest Elo (d) |
|---|---|---|---|---|---|---|---|
| 2026-27 | 160 | 160 | 160 | 0 | 160 | 160 | 347 |

## Checks

| Severity | Check | Count | Detail |
|---|---|---:|---|
| INFO | Incomplete seasons | 1 | {2026: 160} |
| OK | Unmapped xG team names | 0 |  |
| OK | Duplicate fixtures (results) | 0 |  |
| OK | Duplicate fixtures (xG) | 0 |  |
| OK | Results without xG | 0 |  |
| OK | xG rows without a result | 0 |  |
| OK | Rows gained or lost in join | 0 |  |
| OK | Result code contradicts score | 0 |  |
| OK | Scores differ between sources | 0 |  |
| OK | Dates differ by > 1 day | 0 |  |
| WARNING | No Pinnacle close, Bet365 used | 160 | 21 Aug 2026 to 21 Dec 2026 |
| OK | No closing odds at all | 0 |  |
| OK | Missing Club Elo | 0 |  |
| WARNING | Elo snapshot older than 16d | 159 | 21 Aug 2026 to 21 Dec 2026 |
| WARNING | xG from a different provider | 160 | 21 Aug 2026 to 21 Dec 2026 |
| OK | Suspected postponed/rescheduled | 0 |  |
