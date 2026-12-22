# Mismatch audit

## Sources

| Source | Used | Note |
|---|---|---|
| results_and_odds | Football-Data.co.uk | primary source |
| xg | fpl_core_rescaled; understat_shots_archive | understat.com failed: understat.com returned a non-JSON page |
| elo | clubelo_daily_mirror; clubelo_semimonthly_archive | API failed: http://api.clubelo.com/Arsenal: ConnectTimeout |

## Coverage by season

| Season | Results | xG rows | Joined | Pinnacle | Bet365 | Elo | Oldest Elo (d) |
|---|---|---|---|---|---|---|---|
| 2019-20 | 380 | 380 | 380 | 380 | 380 | 380 | 17 |
| 2020-21 | 380 | 380 | 380 | 380 | 380 | 380 | 17 |
| 2021-22 | 380 | 380 | 380 | 380 | 380 | 380 | 17 |
| 2022-23 | 380 | 380 | 380 | 380 | 380 | 380 | 17 |
| 2023-24 | 380 | 380 | 380 | 380 | 380 | 380 | 17 |
| 2024-25 | 380 | 380 | 380 | 380 | 380 | 380 | 16 |
| 2025-26 | 380 | 380 | 380 | 210 | 380 | 380 | 137 |

## Checks

| Severity | Check | Count | Detail |
|---|---|---:|---|
| OK | Incomplete seasons | 0 |  |
| OK | Unmapped xG team names | 0 |  |
| OK | Duplicate fixtures (results) | 0 |  |
| OK | Duplicate fixtures (xG) | 0 |  |
| OK | Results without xG | 0 |  |
| OK | xG rows without a result | 0 |  |
| OK | Rows gained or lost in join | 0 |  |
| OK | Result code contradicts score | 0 |  |
| WARNING | Scores differ between sources | 1 | 2025-26 Liverpool v Man United |
| OK | Dates differ by > 1 day | 0 |  |
| WARNING | No Pinnacle close, Bet365 used | 170 | 17 Jan 2026 to 24 May 2026 |
| OK | No closing odds at all | 0 |  |
| OK | Missing Club Elo | 0 |  |
| WARNING | Elo snapshot older than 16d | 198 | 01 Sep 2019 to 24 May 2026 |
| WARNING | xG from a different provider | 380 | 15 Aug 2025 to 24 May 2026 |
| INFO | Suspected postponed/rescheduled | 96 | 2020-21 Wolves v Aston Villa; 2020-21 West Brom v Aston Villa; 2020-21 Aston Villa v Crystal Palace; 2020-21 Chelsea v Aston Villa; +92 more |
