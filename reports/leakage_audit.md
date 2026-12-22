# Leakage and 2025-26 drift audit

Run on 22 December 2026 on the real data, 2019-20 to 2025-26.

## Result

No forecast uses information from its own match or a later one. The audit found two other
faults, both fixed: Elo ratings that ran one match behind, and a live stack trained on fewer
rows than the evaluated one.

## What was checked

| Part | Check | Outcome |
|---|---|---|
| Whole model | Replaced every result, xG value and rating from 20 Dec 2023 with random numbers and reran the walk-forward | All 929 earlier forecasts identical |
| Form, rest, Elo features | Rewrote the future at 12 random dates | No feature at or before the date moved |
| Walk-forward splits | Inspected all 303 folds | Training ends at least 19 hours before the first test kickoff; no match tested twice |
| xG factor 1.135 | Traced its inputs | Uses 380 matches of 2024-25 only, finished 82 days before 2025-26 began; first and second half of that season give 1.131 and 1.140 |
| Elo | Correlated each rating's unexplained movement with the result of its own match | r = 0.00 (daily source) and 0.01 (semi-monthly source), both within noise |
| Stacker and temperature | Traced training rows | Only out-of-fold forecasts for earlier matches |
| Closing odds | Checked the feature list | Benchmark only, never an input |

## Faults found and fixed

**Elo one match behind.** On the morning after a match the daily source lists the old rating
under the new date, and corrects it one or two days later. The first value was kept, and the
catch-up step skipped that match because the date said it was included. In 510 of 2,130
team-matches (24%) a corrected value was already public; the mean error was 7 points, the
largest 32. The semi-monthly source agrees with the corrected value in 99% of the overlapping
cases and with the first value in none. The same fix leaves out 836 rows that were fetched
after the date they describe. Effect on stack log-loss: 0.9786 to 0.9785.

**Live stack trained on fewer rows.** `predictions.parquet` held scored matches only, so the
live stack never saw the 2020-21 forecasts that the evaluated one trains on. Leaving them out
changed the 2024-25 log-loss from 0.9866 to 0.9933. All out-of-fold rows are now saved.

## Why 2025-26 scored worse

| Season | Model | Closing odds | Gap | Favourite won | Draws |
|---|---:|---:|---:|---:|---:|
| 2021-22 | 0.964 | 0.936 | 0.028 | 58% | 23% |
| 2022-23 | 0.987 | 0.962 | 0.025 | 55% | 23% |
| 2023-24 | 0.926 | 0.898 | 0.028 | 60% | 22% |
| 2024-25 | 0.987 | 0.967 | 0.020 | 55% | 24% |
| 2025-26 | 1.028 | 1.016 | 0.012 | 49% | 27% |

- **The season was harder for everyone.** The closing odds had their worst year and the model's
  gap to them was the smallest of the five. The odds' excess log-loss is 1.3 standard errors
  above what their own probabilities imply, which chance can produce.
- **The data changes are not to blame.** Imposed on 2024-25, the second xG provider changed
  log-loss by -0.002 (SE 0.001), Elo snapshots ending in January by -0.002 (SE 0.001), and
  both together by -0.003 (SE 0.001). Lower is better, so neither made forecasts worse.
- **No break in January.** The gap was 0.011 before the Elo snapshots ended and 0.013 after.
- The earlier figures (1.045, against 0.988 overall) came from the first version, without
  Dixon-Coles and refitted once a season. The current version scores 1.028 against 0.979, so
  the season still stands out by about 0.05.

## Limits

- The league-average goal total used for over/under figures (2.85) is a constant close to the
  whole-period mean. It does not affect any scored forecast.
- If api.clubelo.com comes back, `--refresh` will use its history, which may have been
  recomputed since. Repeat the Elo check before relying on it.
