import { Minus } from "lucide-react";
import { useState } from "react";
import { useWhatIf } from "../api";
import { outcomeName, percent, points } from "../format";
import type { Match, Mode, Outcome, Scenario, Side } from "../types";
import { EventIcon } from "./EventIcon";
import { Panel } from "./Panel";

const NOTHING: Scenario = { home_goals: 0, away_goals: 0, home_reds: 0, away_reds: 0 };
const LIMIT = { goals: 5, reds: 4 };
const OUTCOMES: Outcome[] = ["home", "draw", "away"];

export function WhatIfPanel({ mode, match }: { mode: Mode; match: Match }) {
  const [scenario, setScenario] = useState(NOTHING);
  const open = match.status !== "finished" && match.status !== "postponed";
  const changed = Object.values(scenario).some(Boolean);
  const result = useWhatIf(mode, match.match_id, match.clock, scenario, open);

  if (!open) {
    return (
      <Panel title="What if…">
        <p className="text-sm text-soft">The match is over. Move the clock back into play to try a scenario.</p>
      </Panel>
    );
  }
  const reset = (
    <button type="button" onClick={() => setScenario(NOTHING)} className="underline hover:text-ink">
      Reset
    </button>
  );
  return (
    <Panel title={`What if, at ${match.clock_label.toLowerCase()}…`} aside={changed && reset}>
      <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
        {(["goals", "reds"] as const).flatMap((kind) =>
          (["home", "away"] as const).map((side) => {
            const key = `${side}_${kind}` as const;
            return (
              <Trigger
                key={key}
                kind={kind}
                side={side}
                team={side === "home" ? match.home_team : match.away_team}
                count={scenario[key]}
                onChange={(value) => setScenario({ ...scenario, [key]: value })}
              />
            );
          }),
        )}
      </div>
      <div className="mt-5" aria-live="polite">
        <p className="mb-3 text-sm text-soft">
          {changed && result
            ? `At ${result.score.join("–")}, compared with now:`
            : "Tap an event to see how the forecast would move."}
        </p>
        {result && (
          <ul className="space-y-3">
            {OUTCOMES.map((outcome) => (
              <Shift
                key={outcome}
                name={outcomeName(outcome, match)}
                outcome={outcome}
                before={result.before[outcome]}
                after={result.after[outcome]}
              />
            ))}
          </ul>
        )}
      </div>
    </Panel>
  );
}

interface TriggerProps {
  kind: "goals" | "reds";
  side: Side;
  team: string;
  count: number;
  onChange: (count: number) => void;
}

function Trigger({ kind, side, team, count, onChange }: TriggerProps) {
  const name = kind === "goals" ? "Goal" : "Red card";
  return (
    <div className={`relative rounded-lg border ${count ? "border-soft bg-line" : "border-line bg-raised"}`}>
      <button
        type="button"
        disabled={count >= LIMIT[kind]}
        onClick={() => onChange(count + 1)}
        aria-label={`Add ${name.toLowerCase()} for ${team}`}
        className="w-full rounded-lg px-3 py-2.5 text-left transition-colors hover:bg-line disabled:opacity-60"
      >
        <span className="flex items-center gap-1.5 text-sm font-semibold">
          <EventIcon kind={kind === "goals" ? "goal" : "red"} side={side} />
          {name}
          {count > 1 && <span className="tabular-nums text-soft">×{count}</span>}
        </span>
        <span className="mt-0.5 block truncate text-xs text-soft">{team}</span>
      </button>
      {count > 0 && (
        <button
          type="button"
          onClick={() => onChange(count - 1)}
          aria-label={`Remove ${name.toLowerCase()} for ${team}`}
          className="absolute right-1.5 top-1.5 grid size-7 place-items-center rounded-md text-soft hover:bg-raised hover:text-ink"
        >
          <Minus size={14} />
        </button>
      )}
    </div>
  );
}

interface ShiftProps {
  name: string;
  outcome: Outcome;
  before: number;
  after: number;
}

/** The new probability as a bar, with a tick where it stands now. */
function Shift({ name, outcome, before, after }: ShiftProps) {
  const moved = Math.round((after - before) * 100) !== 0;
  return (
    <li>
      <div className="flex items-baseline gap-3 text-sm">
        <span className="flex-1">{name}</span>
        {moved && <span className="text-xs tabular-nums text-soft">{percent(before)} →</span>}
        <span className="font-score text-xl font-semibold leading-none tabular-nums">{percent(after)}</span>
        <span className={`w-10 text-right text-sm tabular-nums ${moved ? "font-semibold" : "text-soft"}`}>
          {points(after - before)}
        </span>
      </div>
      <div className="relative mt-1.5 h-2 rounded-full bg-line" aria-hidden>
        <div
          className="h-full rounded-full transition-[width] duration-300"
          style={{ width: `${after * 100}%`, background: `var(--color-${outcome})` }}
        />
        {moved && <div className="absolute -inset-y-1 w-0.5 bg-ink" style={{ left: `${before * 100}%` }} />}
      </div>
    </li>
  );
}
