import { useState } from "react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
  ZAxis,
} from "recharts";
import { useJson } from "../api";
import { Notice } from "../components/Notice";
import { Panel } from "../components/Panel";
import { percent } from "../format";
import type { CalibrationBin, CumulativePoint, GradedMatch, LockedMatch, ScoreSummary, TrackRecordData } from "../types";

type Metric = "log_loss" | "rps";
const METRIC_NAMES: Record<Metric, string> = { log_loss: "Log-loss", rps: "RPS" };
const COMPONENT_NAMES: Record<string, string> = {
  ranked_probability_score: "RPS",
  devig_closing_odds: "Closing-odds scores",
};
const AXIS = { tick: { fill: "var(--color-soft)", fontSize: 12 }, stroke: "var(--color-line)", tickLine: false };
const PAGE_SIZE = 15;

export default function TrackRecord() {
  const { data, failed } = useJson<TrackRecordData>("/api/track-record");
  if (failed) return <Notice>The track record could not be loaded. Reload the page to try again.</Notice>;
  if (!data) return <Notice>Loading the track record.</Notice>;
  return (
    <div className="space-y-4">
      <Status data={data} />
      <Summary data={data} />
      <div className="grid gap-4 lg:grid-cols-[3fr_2fr]">
        <CumulativePanel data={data} />
        <CalibrationPanel bins={data.calibration} />
      </div>
      {data.locked.length > 0 && <LockedPanel matches={data.locked} />}
      <HistoryPanel matches={data.history} preview={data.mode === "preview"} />
    </div>
  );
}

function Status({ data }: { data: TrackRecordData }) {
  if (data.mode === "live") {
    return (
      <p className="max-w-3xl text-sm leading-relaxed text-soft">
        Every forecast below was stored before kickoff and cannot be changed. It is graded once against the result
        and the closing odds.
      </p>
    );
  }
  return (
    <div className="rounded-xl border border-yellow-card/50 bg-card px-5 py-4 text-sm">
      <p className="font-semibold">{data.label}: these forecasts were not locked live</p>
      <p className="mt-1 max-w-3xl leading-relaxed text-soft">
        No locked match has been graded yet. Until then this page shows out-of-sample forecasts the model made for an
        earlier season afterwards, using only data from before each match. The live record replaces them after the
        first graded match.
      </p>
    </div>
  );
}

function Summary({ data }: { data: TrackRecordData }) {
  const metrics: [keyof Omit<ScoreSummary, "name">, string][] = [
    ["log_loss", "Log-loss"],
    ["rps", "RPS"],
    ["brier", "Brier"],
  ];
  return (
    <Panel title={`Average score over ${data.matches} ${data.matches === 1 ? "match" : "matches"}`} aside="Lower is better">
      <div className="overflow-x-auto">
        <table className="w-full min-w-80 text-sm tabular-nums">
          <thead className="text-xs text-soft">
            <tr>
              <th className="pb-2 text-left font-normal">Forecaster</th>
              {metrics.map(([key, name]) => (
                <th key={key} className="pb-2 text-right font-normal">
                  {name}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {data.summary.map((row, index) => (
              <tr key={row.name} className="border-t border-line">
                <td className={`py-2.5 ${index === 0 ? "font-semibold" : ""}`}>{row.name}</td>
                {metrics.map(([key]) => (
                  <td
                    key={key}
                    className={`text-right font-score text-2xl ${index === 0 ? "font-semibold" : "font-medium text-soft"}`}
                  >
                    {row[key]?.toFixed(3) ?? <span className="font-sans text-xs">pending</span>}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {data.pending.length > 0 && (
        <p className="mt-4 text-xs leading-relaxed text-yellow-card">
          Pending:{" "}
          {data.pending.map((name) => `${COMPONENT_NAMES[name] ?? name} (waiting for ${name})`).join("; ")}.
        </p>
      )}
      <p className="mt-2 text-xs text-soft">Even thirds gives every outcome a one-in-three chance.</p>
    </Panel>
  );
}

function CumulativePanel({ data }: { data: TrackRecordData }) {
  const [metric, setMetric] = useState<Metric>("log_loss");
  const keys = [`model_${metric}`, `market_${metric}`] as const;
  // The first few averages swing wildly and would flatten the rest of the chart.
  const points = data.cumulative.length > 40 ? data.cumulative.slice(9) : data.cumulative;
  const has = (key: keyof CumulativePoint) => points.some((point) => point[key] != null);
  const even = metric === "log_loss" ? Math.log(3) : data.summary.at(-1)?.rps;
  const switcher = (
    <div role="group" aria-label="Metric" className="flex rounded-lg bg-raised p-0.5">
      {(["log_loss", "rps"] as const).map((value) => (
        <button
          key={value}
          type="button"
          aria-pressed={metric === value}
          onClick={() => setMetric(value)}
          className={`rounded-md px-3 py-1 ${metric === value ? "bg-line font-semibold text-ink" : "hover:text-ink"}`}
        >
          {METRIC_NAMES[value]}
        </button>
      ))}
    </div>
  );
  return (
    <Panel title={`Running average ${METRIC_NAMES[metric]}`} aside={switcher}>
      {has(keys[0]) ? (
        <>
          <ul className="mb-3 flex flex-wrap gap-x-4 gap-y-1 text-xs text-soft">
            <Legend colour="var(--color-home)" name="Model" />
            {has(keys[1]) && <Legend colour="var(--color-away)" name="Closing odds" />}
            <Legend colour="var(--color-soft)" name="Even thirds" dashed />
          </ul>
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={points} margin={{ top: 8, right: 12, bottom: 0, left: 0 }}>
                <CartesianGrid stroke="var(--color-line)" vertical={false} />
                <XAxis
                  dataKey="match"
                  type="number"
                  domain={[points[0].match, "dataMax"]}
                  ticks={roundTicks(points[0].match, points[points.length - 1].match)}
                  {...AXIS}
                />
                <YAxis
                  domain={["auto", "auto"]}
                  width={44}
                  {...AXIS}
                  axisLine={false}
                  tickFormatter={(value: number) => value.toFixed(2)}
                />
                {even != null && (
                  <ReferenceLine
                    y={even}
                    stroke="var(--color-soft)"
                    strokeDasharray="4 4"
                    ifOverflow="extendDomain"
                  />
                )}
                <Line
                  dataKey={keys[0]}
                  stroke="var(--color-home)"
                  strokeWidth={2}
                  dot={points.length === 1}
                  isAnimationActive={false}
                />
                <Line dataKey={keys[1]} stroke="var(--color-away)" strokeWidth={2} dot={false} isAnimationActive={false} />
                <Tooltip
                  isAnimationActive={false}
                  cursor={{ stroke: "var(--color-soft)" }}
                  content={({ active, payload }) =>
                    active && payload?.length ? (
                      <Hint title={`After ${payload[0].payload.match} matches`}>
                        {payload.map((item) => (
                          <p key={String(item.dataKey)}>
                            {String(item.dataKey).startsWith("model") ? "Model" : "Closing odds"}:{" "}
                            {Number(item.value).toFixed(3)}
                          </p>
                        ))}
                      </Hint>
                    ) : null
                  }
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
          <p className="mt-2 text-center text-xs text-soft">Matches graded</p>
        </>
      ) : (
        <p className="text-sm text-soft">Appears once ranked_probability_score is implemented.</p>
      )}
    </Panel>
  );
}

function CalibrationPanel({ bins }: { bins: CalibrationBin[] }) {
  return (
    <Panel title="Calibration" aside="Home, draw and away pooled">
      <div className="mx-auto aspect-square w-full max-w-80">
        <ResponsiveContainer width="100%" height="100%">
          <ScatterChart margin={{ top: 8, right: 12, bottom: 4, left: 0 }}>
            <CartesianGrid stroke="var(--color-line)" />
            {(["forecast", "observed"] as const).map((key) => {
              const shared = { dataKey: key, type: "number" as const, domain: [0, 1], ticks: [0, 0.25, 0.5, 0.75, 1] };
              const format = (value: number) => `${value * 100}%`;
              return key === "forecast" ? (
                <XAxis key={key} {...shared} {...AXIS} tickFormatter={format} />
              ) : (
                <YAxis key={key} {...shared} {...AXIS} tickFormatter={format} width={44} />
              );
            })}
            <ZAxis dataKey="count" range={[50, 420]} />
            <ReferenceLine
              segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]}
              stroke="var(--color-soft)"
              strokeDasharray="4 4"
            />
            <Scatter data={bins} fill="var(--color-home)" stroke="var(--color-card)" strokeWidth={2} isAnimationActive={false} />
            <Tooltip
              isAnimationActive={false}
              cursor={false}
              content={({ active, payload }) => {
                if (!active || !payload?.length) return null;
                const bin = payload[0].payload as CalibrationBin;
                return (
                  <Hint title={`Forecast ${percent(bin.forecast)}`}>
                    <p>Happened {percent(bin.observed)}</p>
                    <p className="text-soft">{bin.count} forecasts</p>
                  </Hint>
                );
              }}
            />
          </ScatterChart>
        </ResponsiveContainer>
      </div>
      <p className="mt-2 text-xs leading-relaxed text-soft">
        Forecast probability across, observed frequency up. Dots on the dashed line are perfectly calibrated; larger
        dots hold more forecasts.
      </p>
    </Panel>
  );
}

function LockedPanel({ matches }: { matches: LockedMatch[] }) {
  return (
    <Panel title="Locked, waiting for a result">
      <ul className="divide-y divide-line">
        {matches.map((match) => (
          <li key={match.key} className="flex flex-wrap items-center gap-x-4 gap-y-2 py-2.5 text-sm">
            <span className="w-24 text-soft">{shortDate(match.kickoff)}</span>
            <span className="min-w-48 flex-1">
              {match.home_team} v {match.away_team}
            </span>
            <Forecast values={match.probabilities} />
            <span className="text-xs text-soft">{match.model_version}</span>
          </li>
        ))}
      </ul>
    </Panel>
  );
}

function HistoryPanel({ matches, preview }: { matches: GradedMatch[]; preview: boolean }) {
  const [shown, setShown] = useState(PAGE_SIZE);
  return (
    <Panel title="Match by match" aside={preview ? "Back-test preview" : "Newest first"}>
      <div className="overflow-x-auto">
        <table className="w-full min-w-[54rem] text-sm tabular-nums">
          <thead className="text-xs text-soft">
            <tr>
              <th className="pb-2 text-left font-normal">Date</th>
              <th className="pb-2 text-left font-normal">Match</th>
              <th className="pb-2 text-left font-normal">Forecast: home, draw, away</th>
              <th className="pb-2 text-left font-normal">Model version</th>
              <th className="pb-2 text-right font-normal">Closing odds</th>
              <th className="pb-2 text-right font-normal">Log-loss</th>
              <th className="pb-2 text-right font-normal">RPS</th>
            </tr>
          </thead>
          <tbody>
            {matches.slice(0, shown).map((match) => (
              <tr key={match.key} className="border-t border-line">
                <td className="whitespace-nowrap py-2.5 pr-4 text-soft">{shortDate(match.kickoff)}</td>
                <td className="pr-4">
                  {match.home_team} <span className="font-semibold">{match.score.join("–")}</span> {match.away_team}
                </td>
                <td className="pr-4">
                  <Forecast values={match.probabilities} happened={["home", "draw", "away"].indexOf(match.outcome)} />
                </td>
                <td className="whitespace-nowrap pr-4 text-xs text-soft">{match.model_version}</td>
                <td className="whitespace-nowrap text-soft">
                  <span className="flex justify-end">
                    {match.closing_odds.map((price, index) => (
                      <span key={index} className="w-13 text-right">
                        {price?.toFixed(2) ?? "–"}
                      </span>
                    ))}
                  </span>
                </td>
                <td className="text-right">{match.log_loss.toFixed(2)}</td>
                <td className="text-right text-soft">{match.rps?.toFixed(3) ?? "–"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {shown < matches.length && (
        <button
          type="button"
          onClick={() => setShown(shown + PAGE_SIZE * 2)}
          className="mt-4 self-center rounded-lg border border-line px-4 py-2 text-sm hover:bg-raised"
        >
          Show more ({matches.length - shown} left)
        </button>
      )}
    </Panel>
  );
}

/** Three-part probability bar; the outcome that happened is written in bold. */
function Forecast({ values, happened }: { values: [number, number, number]; happened?: number }) {
  return (
    <span className="flex items-center gap-3">
      <span className="flex h-2 w-28 gap-0.5 overflow-hidden rounded-full" aria-hidden>
        {(["home", "draw", "away"] as const).map((outcome, index) => (
          <span key={outcome} style={{ flex: `${values[index]} 0 0px`, background: `var(--color-${outcome})` }} />
        ))}
      </span>
      <span className="flex gap-2 text-xs">
        {values.map((value, index) => (
          <span key={index} className={`w-8 ${index === happened ? "font-semibold text-ink" : "text-soft"}`}>
            {percent(value)}
          </span>
        ))}
      </span>
    </span>
  );
}

function Legend({ colour, name, dashed }: { colour: string; name: string; dashed?: boolean }) {
  return (
    <li className="flex items-center gap-1.5">
      <span className={`w-4 border-t-2 ${dashed ? "border-dashed" : ""}`} style={{ borderColor: colour }} />
      {name}
    </li>
  );
}

function Hint({ title, children }: { title: string; children: React.ReactNode }) {
  return (
    <div className="rounded-lg border border-line bg-raised px-3 py-2 text-xs leading-5 shadow-xl">
      <p className="font-semibold">{title}</p>
      {children}
    </div>
  );
}

/** Four to eight round tick values between two match numbers. */
function roundTicks(first: number, last: number): number[] {
  const step = [1, 2, 5, 10, 25, 50, 100, 250].find((size) => (last - first) / size <= 8) ?? 500;
  const start = Math.ceil(first / step) * step;
  return Array.from({ length: Math.floor((last - start) / step) + 1 }, (_, index) => start + index * step);
}

function shortDate(seconds: number): string {
  return new Date(seconds * 1000).toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "2-digit" });
}
