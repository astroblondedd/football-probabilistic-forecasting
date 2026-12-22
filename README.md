# EPL probabilistic forecasting

Calibrated home/draw/away probabilities for the English Premier League, 2019-20 to
2025-26, scored strictly out-of-sample against de-vigged bookmaker closing odds.

## Results

1,900 matches from August 2021 to May 2026, all forecast out-of-sample. Lower is better.

| Forecaster | Log-loss | RPS | Brier |
|---|---:|---:|---:|
| Naive baseline | 1.0691 | 0.2324 | 0.6469 |
| Dixon-Coles | 0.9774 | 0.2005 | 0.5812 |
| Stacked meta-model | 0.9785 | 0.2006 | 0.5824 |
| De-vigged closing odds | 0.9558 | 0.1937 | 0.5673 |

The model clearly beats the baseline and does not beat the closing odds. Stacking has not
improved on Dixon-Coles alone: the log-loss difference is 0.0011, with a standard error of 0.0021.

## Quick start

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m src.cli
```

The command downloads and caches the data, prints the mismatch audit, runs the
walk-forward evaluation, prints the comparison table and writes the figures. Add
`--refresh` to download everything again and retry sources that were down.

Update the running 2026-27 season, its audit and its ratings at any time:

```powershell
.venv\Scripts\python -m src.cli --current-season
```

| Output | Location |
|---|---|
| Canonical match table, predictions | `data/processed/*.parquet` |
| Mismatch audit | `reports/mismatch_audit.md`, `reports/mismatch_audit_2026-27.md` |
| Comparison table | `reports/comparison.csv` |
| Leakage audit | `reports/leakage_audit.md` |
| Reliability curves, season-by-season chart | `reports/figures/` |

## Live dashboard

Three tabs: **Match Centre** (live and replayed matches, what-if, PNG export), **Track
Record** (forecasts locked before kickoff, graded afterwards) and **Methodology**.

Install once, then start backend and frontend with a single command. It opens in Replay
Mode and needs no API keys and no separate Node.js install.

```powershell
.venv\Scripts\python -m pip install -e ".[dev,app]"
```

```powershell
.venv\Scripts\python -m app.dev
```

Open <http://localhost:5173>. The first start also installs the frontend packages.
Ctrl+C stops both servers.

**In-play figures** start from the pre-match goal rates and adjust them for time left, score, red
cards and chances created. The clock runs over the expected 97 minutes, so all outcomes stay
open until the final whistle. Without xG, 0.115 per shot is assumed.

**Replay Mode** streams three real matches minute by minute. Goals, shots, xG, red cards
and pre-match forecasts are real, and each forecast was out-of-sample. Two things are not:

- Yellow-card *minutes* are estimated, because the sources publish only match totals. They
  are marked `~` in the event list.
- In-play prices are simulated from the real closing odds, because no free source has
  historical in-play odds. The simulated market uses the same in-play engine as the model,
  so its edge mostly reflects the pre-match disagreement.

**Live mode** needs keys, set in the same terminal before starting:

```powershell
$env:API_FOOTBALL_KEY = "..."
```

```powershell
$env:ODDS_API_KEY = "..."
```

- A background poller is the only code that calls a provider. Page loads read the SQLite
  cache in `data/live/`. Fixtures are kept for 6 hours and live matches for at least 60 seconds.
- Daily budgets default to 95 requests (API-Football) and 16 (The Odds API). They survive
  restarts and can be changed with `API_FOOTBALL_DAILY_LIMIT` and `ODDS_API_DAILY_LIMIT`.
  When little budget is left, live updates slow down rather than stop.
- The provider code is tested against mocked responses, **not yet against the real
  services**. API-Football's free plan may also exclude the current season; if so, the
  dashboard shows the provider's message.
- Over/under figures come from goal rates inferred from the 1X2 forecast and pulled towards
  the league average. They are rougher than the 1X2 figures and were not back-tested in play.

```
app/api        FastAPI routes, poller, cache, rate limiter, replay, what-if
app/api/providers   API-Football and The Odds API clients
app/web        React, Vite, Tailwind and Recharts dashboard
app/dev.py     starts both servers
app/jobs.py    scheduled refresh, lock and grade jobs
```

After `python -m src.cli`, `python -m app.api.build_replays` rebuilds the replay files and
`python -m app.api.build_preview` the Track Record preview.

## Track record

`predictions_ledger` stores one row per match. The first forecast stands: it cannot be
overwritten, and the database rejects a lock time at or after kickoff. Grading adds the
score and closing odds once. Each row carries a `model_version`; change `MODEL_VERSION` in
`src/config.py` whenever the stack's forecasts change. A ledger created before that column
existed is upgraded on the next start. Until a locked match has been graded, the page shows the
2025-26 back-test, labelled as a preview.

| Job | When (UTC) | What it does |
|---|---|---|
| `python -m app.jobs refresh` | Tuesday 06:00 | new results, refit, forecasts for the next ten days |
| `python -m app.jobs lock` | every 15 min, 10:07-20:52 | locks matches starting within 45 minutes |
| `python -m app.jobs grade` | daily 07:30 | grades matches once Football-Data has published them |

The 45-minute window gives each match three attempts, because GitHub often starts scheduled
runs late. If none has run by 15 minutes before kickoff, start *Matchday jobs* by hand with
`lock`. A match missed entirely stays out of the ledger; it is never added later.

## Deploy for $0

Neon holds the database, Vercel serves the site and the API from one project, and GitHub
Actions does the scheduled work. `.env.example` lists every setting.

1. **GitHub.** Push this folder to a new repository. The compact model inputs in
   `data/processed/` are included on purpose: the scheduled jobs need them.
2. **Neon.** Create a free project and copy its pooled connection string. In GitHub, open
   Settings > Secrets and variables > Actions and save it as `DATABASE_URL`. Then run the
   *Matchday jobs* workflow once with `refresh`.
3. **Vercel.** Build the package, which leaves out the training libraries, and drop the
   `build/vercel` folder on vercel.com/new:

   ```powershell
   .venv\Scripts\python -m deploy.build_vercel
   ```

4. **Connect them.** In the Vercel project, open Settings > Environment Variables, add
   `DATABASE_URL`, and redeploy. `/health` should then answer `"database": "postgresql"`.

To publish a new version, build again and drop the folder on the project in the Vercel
dashboard. Pushing to GitHub updates the scheduled jobs but not the site.

Good to know:

- After a quiet period the first visit takes a few seconds longer. Locking and grading do
  not depend on the site.
- On Vercel, live scores are fetched only while someone has the site open. For constant
  polling, run the API as a server instead: `Dockerfile` and `render.yaml` are ready for
  Render, which asks for a payment card even on its free plan.
- The lock schedule uses 44 short runs a day. That is free for public repositories;
  on a private one it can exhaust the monthly Actions minutes.
- GitHub pauses schedules in public repositories after 60 days without activity.
- Live scores and prices need the two API keys. Everything else works without them.

## Tests

```powershell
.venv\Scripts\python -m pytest
```

The ledger tests also run on Postgres when `TEST_DATABASE_URL` points to an **empty**
database. Its tables are dropped.

## How it works

```
src/data      download, cache, name mapping, join, audit
src/features  causal EWMA form (last 5 and 15), rest days, 14-day congestion
src/models    frequency baseline, Dixon-Coles, LightGBM, stacker, temperature scaling
src/eval      splits, walk-forward engine, metrics, market odds, figures
```

**Causality.** Form and fatigue use only a team's earlier kickoffs. Elo uses a snapshot
dated strictly before match day. The stacker trains only on base forecasts that were
already out-of-fold, and the temperature only on earlier out-of-fold stack forecasts.
Tests rewrite every result from match *t* onwards and assert that no feature or forecast up to
and including *t* moves; `reports/leakage_audit.md` repeats this on the real data. Bookmaker odds are a benchmark and never a feature.

**Evaluation window.** 2019-20 and 2020-21 are burn-in. Scores cover 2021-22 to 2025-26,
on the same 1,900 matches for every row.

**Hyperparameters** are fixed in `src/config.py` and were not tuned on the scored seasons.

## Data sources and caveats

| Data | Intended source | Used on 22 Dec 2026 |
|---|---|---|
| Results, closing odds | Football-Data.co.uk | Football-Data.co.uk |
| xG, 2019-20 to 2024-25 | Understat | Understat shots archived in `worldfootballR_data`, summed per match |
| xG, 2025-26 | Understat | FPL-Core-Insights, a **different xG provider**, multiplied by 1.135 |
| Club Elo | api.clubelo.com | archived semi-monthly and daily snapshots |

- Understat was serving a maintenance page and the Club Elo API was not accepting
  connections. `--refresh` tries both again.
- Summed shot xG ran slightly above Understat's own match totals in spot checks
  (correlation above 0.99), because Understat discounts multi-shot sequences.
- The 1.135 factor aligns mean xG over 2024-25, a season both providers cover that ended
  before 2025-26 began.
- Genuine Club Elo snapshots end in mid-January 2026. After that, ratings advance on
  league results only (K = 20), without cup or European matches.
- Two Club Elo pages were rejected on purpose: old dated pages show *today's* ratings,
  and club-page histories have been recomputed retroactively.
- The daily Elo mirror lists a club's old rating under the new date on the morning after a
  match and corrects it later. Only the corrected value is used, and only if it was public
  before the next kickoff.
- Pinnacle closing odds stop on 17 January 2026. The last 170 matches use Bet365, whose
  margin is typically wider. `close_source` records the bookmaker for each match.
- 2026-27 results come from Football-Data and xG from FPL-Core-Insights. This season is used
  for live forecasts only and never enters the scored back-test. Football-Data no longer
  publishes Pinnacle odds for it, so matches are graded against Bet365's closing prices.
- Coventry, Hull and Ipswich came up with Club Elo ratings from January 2026. Each starts
  the season halfway between that rating and the average earlier promoted club (1638). A
  club with no rating starts at the average.
- Rest and congestion count league matches only.
- "Matchweek" is a Friday-Monday or Tuesday-Thursday block based on the date played, so
  postponed matches sit where they were actually played.
