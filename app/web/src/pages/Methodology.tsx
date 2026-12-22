import type { ReactNode } from "react";
import { useJson } from "../api";
import type { MethodologyData } from "../types";

const STEPS = [
  {
    name: "Features",
    text: "Form over the last 5 and 15 matches, expected goals, Club Elo, rest days and fixture congestion. Each number uses only matches played before kickoff.",
  },
  {
    name: "Base models",
    text: "LightGBM learns from the features. Dixon-Coles models goals from each club's attack and defence, corrects low scores and gives recent matches more weight.",
  },
  {
    name: "Stack",
    text: "A regularised multinomial regression combines the base forecasts with the Elo gap. It trains only on forecasts the base models made for matches they had not seen.",
  },
  {
    name: "Calibration",
    text: "One temperature, fitted on earlier out-of-sample forecasts, softens or sharpens the result so that 60% means about six times in ten.",
  },
];

const CATCHES = [
  {
    title: "Ratings from the future",
    text: "Club Elo's old dated pages load normally but show today's ratings. Using them would have leaked future results into every past match, so ratings come from snapshots archived at the time.",
  },
  {
    title: "Two histories for one club",
    text: "From mid-June 2025 the Elo archive held two conflicting Nottingham Forest series and drifted from the daily ratings by up to 74 points. It is cut off on 1 June 2025.",
  },
  {
    title: "A bookmaker went quiet",
    text: "Pinnacle closing odds stop on 17 January 2026. The last 170 matches of 2025-26 use Bet365 instead. Prices from two bookmakers are never mixed within one match.",
  },
  {
    title: "Ratings that ran one match behind",
    text: "The morning after a match, the daily Elo source lists the old rating under the new date and corrects it a day or two later. We had kept the first value, which left a quarter of the ratings from that source about 7 points off. Now the corrected value is used, and only if it was public before kickoff.",
  },
  {
    title: "Expected goals changed scale",
    text: "The 2025-26 season needed a second xG provider, which runs lower than the first. A factor of 1.135, learned on a season both cover, puts them on one scale.",
  },
  {
    title: "Matches played out of order",
    text: "The audit flagged 96 rescheduled fixtures. Matchweeks follow the date played, so a postponed match never informs an earlier forecast.",
  },
  {
    title: "Promoted clubs arrive with stale ratings",
    text: "Coventry, Hull and Ipswich were last rated in January 2026. Their ratings start halfway between that number and the average promoted club, the weight that worked best on earlier promotions.",
  },
];

export default function Methodology() {
  const { data } = useJson<MethodologyData>("/api/methodology");
  return (
    <article className="max-w-4xl space-y-12 py-4">
      <Section title="How a forecast is made">
        <ol className="divide-y divide-line border-y border-line">
          {STEPS.map((step, index) => (
            <li key={step.name} className="grid gap-x-6 gap-y-1 py-4 sm:grid-cols-[11rem_1fr]">
              <h3 className="font-score text-xl font-semibold">
                <span className="mr-2.5 text-soft">{index + 1}</span>
                {step.name}
              </h3>
              <p className="leading-relaxed text-soft">{step.text}</p>
            </li>
          ))}
        </ol>
        {data && <ModelStatus components={data.components} />}
      </Section>

      <Section title="Why calibration matters">
        <P>
          A forecast can pick the right favourite and still be wrong about how likely it was. Log-loss punishes
          confident mistakes. The Ranked Probability Score also respects order: if the home side wins, a forecast that
          leaned towards a draw was closer than one that leaned towards an away win.
        </P>
        <P>
          Everything is scored walk-forward. The model trains on the past, forecasts the next block of matches and moves
          on. There are no random train and test splits, because they would let the model learn from the future.
        </P>
      </Section>

      <Section title="Why the benchmark is the closing odds">
        <P>
          Closing odds contain team news, injuries and a great deal of money, which makes them about the hardest public
          forecast to beat. Matching them would be a strong result. Beating a naive baseline alone would prove little.
        </P>
        <P>
          Odds include the bookmaker's margin, so raw prices add up to more than 100%. A fair comparison removes that
          margin first.
        </P>
        {data && data.backtest.length > 0 && <Backtest rows={data.backtest} />}
      </Section>

      <Section title="Why 2025-26 scored worse">
        <P>
          The model's log-loss rose to 1.028 in 2025-26, from 0.966 on average over the four seasons before. The season
          itself was harder to predict. The closing odds had their worst season too, and the model finished closer to
          them than in any other year.
        </P>
        <SeasonGap />
        <P>
          Two data sources also changed that season, so each change was imposed on 2024-25, where the original data
          still exists for comparison. Neither the second expected-goals provider nor Elo ratings that stop in January
          made that season's forecasts worse. Upsets are the likelier cause: the bookmakers' favourite won 49% of
          matches, against 55% to 60% in earlier seasons, and 27% ended level. Over 380 matches, a swing of that size is
          within what chance alone can produce.
        </P>
      </Section>

      <Section title="How leakage is ruled out">
        <P>
          Every result, rating and expected-goals figure from 20 December 2023 onwards was replaced with random numbers,
          and the whole evaluation was run again. All 929 forecasts for earlier matches came out identical. A smaller
          version of this check is part of the test suite.
        </P>
      </Section>

      <Section title="What the data audit caught">
        <P>No row is dropped silently. Every mismatch between sources is reported before any model is trained.</P>
        <dl className="mt-6 grid gap-x-10 gap-y-7 sm:grid-cols-2">
          {CATCHES.map((item) => (
            <div key={item.title}>
              <dt className="font-semibold">{item.title}</dt>
              <dd className="mt-1.5 text-sm leading-relaxed text-soft">{item.text}</dd>
            </div>
          ))}
        </dl>
      </Section>

      <Section title="Limits">
        <P>
          Lineups and injuries are not modelled. Over and under figures are inferred from the match forecast and are
          rougher than it. Between the last archived Club Elo ratings and today, ratings move on league results only.
          Nothing here is betting advice.
        </P>
      </Section>
    </article>
  );
}

function ModelStatus({ components }: { components: MethodologyData["components"] }) {
  const pending = [
    !components.dixon_coles && "Dixon-Coles, so the stack currently runs on LightGBM and Elo",
    !components.in_play && "the in-play goal model, so live figures use a labelled placeholder",
    !components.walk_forward_splits && "weekly refits in the back-test, which currently refits once a season",
  ].filter(Boolean);
  if (!pending.length) return null;
  return (
    <div className="mt-5 rounded-xl border border-yellow-card/50 bg-card px-5 py-4 text-sm leading-relaxed">
      <p className="font-semibold">Still being built</p>
      <ul className="mt-1 list-disc pl-5 text-soft">
        {pending.map((item) => (
          <li key={String(item)}>{item}</li>
        ))}
      </ul>
    </div>
  );
}

function Backtest({ rows }: { rows: MethodologyData["backtest"] }) {
  const format = (value: number | null) => value?.toFixed(4) ?? "pending";
  return (
    <div className="mt-6 overflow-x-auto">
      <table className="w-full min-w-96 text-sm tabular-nums">
        <caption className="mb-3 text-left text-soft">
          Out-of-sample scores, 1,900 matches from 2021-22 to 2025-26. Lower is better.
        </caption>
        <thead className="text-xs text-soft">
          <tr>
            <th className="pb-2 text-left font-normal">Forecaster</th>
            <th className="pb-2 text-right font-normal">Log-loss</th>
            <th className="pb-2 text-right font-normal">RPS</th>
            <th className="pb-2 text-right font-normal">Brier</th>
          </tr>
        </thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row.model} className="border-t border-line">
              <td className="py-2.5">{row.model}</td>
              {[row.log_loss, row.rps, row.brier].map((value, index) => (
                <td key={index} className={`text-right ${value === null ? "text-xs text-soft" : ""}`}>
                  {format(value)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

/** Log-loss per season, from the back-test behind the table above. */
const SEASONS = [
  { season: "2021-22", model: 0.9644, market: 0.936 },
  { season: "2022-23", model: 0.9872, market: 0.962 },
  { season: "2023-24", model: 0.9263, market: 0.8979 },
  { season: "2024-25", model: 0.9866, market: 0.9667 },
  { season: "2025-26", model: 1.028, market: 1.0163 },
];

function SeasonGap() {
  return (
    <div className="my-6 overflow-x-auto">
      <table className="w-full min-w-96 text-sm tabular-nums">
        <caption className="mb-3 text-left text-soft">Log-loss by season. Lower is better.</caption>
        <thead className="text-xs text-soft">
          <tr>
            <th className="pb-2 text-left font-normal">Season</th>
            <th className="pb-2 text-right font-normal">Model</th>
            <th className="pb-2 text-right font-normal">Closing odds</th>
            <th className="pb-2 text-right font-normal">Gap</th>
          </tr>
        </thead>
        <tbody>
          {SEASONS.map(({ season, model, market }, index) => (
            <tr key={season} className={`border-t border-line ${index === SEASONS.length - 1 ? "font-semibold" : ""}`}>
              <td className="py-2.5">{season}</td>
              <td className="text-right">{model.toFixed(3)}</td>
              <td className="text-right">{market.toFixed(3)}</td>
              <td className="text-right">{(model - market).toFixed(3)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Section({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section>
      <h2 className="mb-4 font-score text-3xl font-semibold">{title}</h2>
      {children}
    </section>
  );
}

function P({ children }: { children: ReactNode }) {
  return <p className="mb-3 max-w-[68ch] leading-relaxed text-soft">{children}</p>;
}
