import type { Insight, Match } from "../types";
import { EVENT_NAMES, EventIcon } from "./EventIcon";
import { Panel } from "./Panel";

export function AnalysisPanel({ insights }: { insights: Insight[] }) {
  return (
    <Panel title="Match analysis">
      <ul className="space-y-4">
        {insights.map((insight) => (
          <li key={insight.kind}>
            <p className="text-sm font-semibold">{insight.title}</p>
            <p className="mt-0.5 text-sm leading-relaxed text-soft">{insight.body}</p>
          </li>
        ))}
      </ul>
    </Panel>
  );
}

export function EventsPanel({ match }: { match: Match }) {
  const events = [...match.events].reverse();
  const estimated = events.some((event) => event.time_estimated);
  return (
    <Panel title="Events">
      {events.length === 0 && <p className="text-sm text-soft">No goals or cards yet.</p>}
      <ol className="space-y-2.5">
        {events.map((event) => (
          <li key={`${event.clock}-${event.kind}-${event.side}-${event.player}`} className="flex items-center gap-3 text-sm">
            <span className="w-12 text-right tabular-nums text-soft">
              {event.time_estimated && "~"}
              {event.label}
            </span>
            <EventIcon kind={event.kind} side={event.side} />
            <span className="min-w-0 flex-1 truncate">{event.player ?? EVENT_NAMES[event.kind]}</span>
            <span className="text-xs text-soft">{event.side === "home" ? match.home_team : match.away_team}</span>
          </li>
        ))}
      </ol>
      {estimated && (
        <p className="mt-auto pt-4 text-xs leading-relaxed text-soft">
          ~ Yellow-card minutes are estimated; only match totals are published. Goals, shots and red cards are real.
        </p>
      )}
    </Panel>
  );
}
