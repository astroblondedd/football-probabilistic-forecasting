import { outcomeName, percent, points } from "../format";
import type { Match, Outcome, PreMatch, Probabilities } from "../types";
import { Panel } from "./Panel";

const OUTCOMES: Outcome[] = ["home", "draw", "away"];
const FILL: Record<Outcome, string> = { home: "bg-home", draw: "bg-draw", away: "bg-away" };

interface Props {
  match: Match;
  probabilities: Probabilities;
  preMatch: PreMatch;
}

export function ProbabilityPanel({ match, probabilities, preMatch }: Props) {
  const settled = match.score_home + match.score_away >= 3;
  return (
    <Panel title="Full-time result" aside={match.clock > 0 && "Change since kick-off"}>
      <ul className="space-y-4">
        {OUTCOMES.map((outcome) => (
          <li key={outcome}>
            <div className="flex items-baseline gap-3">
              <span className="flex-1 text-sm">{outcomeName(outcome, match)}</span>
              <span className="font-score text-3xl font-semibold leading-none tabular-nums">
                {percent(probabilities[outcome])}
              </span>
              {match.clock > 0 && (
                <span className="w-9 text-right text-xs tabular-nums text-soft">
                  {points(probabilities[outcome] - preMatch[outcome])}
                </span>
              )}
            </div>
            <Bar value={probabilities[outcome]} className={FILL[outcome]} />
          </li>
        ))}
      </ul>
      <h3 className="mb-3 mt-6 text-sm font-semibold">Total goals</h3>
      <div className="flex h-9 gap-0.5 text-sm font-semibold tabular-nums" aria-hidden>
        <Segment value={probabilities.over_2_5} className="rounded-l-md bg-over text-ink" />
        <Segment value={probabilities.under_2_5} className="rounded-r-md bg-under text-soft" />
      </div>
      <div className="mt-1.5 flex justify-between text-xs text-soft">
        <span>Over 2.5{settled ? " (already reached)" : `: ${percent(probabilities.over_2_5)}`}</span>
        <span>Under 2.5: {percent(probabilities.under_2_5)}</span>
      </div>
      <p className="mt-auto pt-5 text-xs leading-relaxed text-soft">
        {match.clock > 0
          ? "Pre-match forecast updated for time left, score, red cards and chances created."
          : "Pre-match forecast"}
      </p>
    </Panel>
  );
}

export function Bar({ value, className }: { value: number; className: string }) {
  return (
    <div className="mt-2 h-2 rounded-full bg-line" aria-hidden>
      <div
        className={`h-full rounded-full transition-[width] duration-500 ${className}`}
        style={{ width: `${value * 100}%` }}
      />
    </div>
  );
}

function Segment({ value, className }: { value: number; className: string }) {
  if (value < 0.002) return null;
  return (
    <div
      className={`flex items-center justify-center overflow-hidden transition-[flex-grow] duration-500 ${className}`}
      style={{ flexGrow: value, flexBasis: 0 }}
    >
      {value > 0.12 && percent(value)}
    </div>
  );
}
