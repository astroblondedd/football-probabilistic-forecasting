import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { outcomeName, percent } from "../format";
import type { Match, MatchEvent, Outcome, TimelinePoint } from "../types";
import { EVENT_NAMES, EventGlyph } from "./EventIcon";
import { Panel } from "./Panel";

const OUTCOMES: Outcome[] = ["home", "draw", "away"];
const TICKS = [0, 15, 30, 45, 60, 75, 90];
const TRACK_HEIGHT = 20;
const TRACKS = 3;

interface PlacedMarker {
  event: MatchEvent;
  track: number;
}

/** Stack markers that are too close together to sit side by side. */
function placeMarkers(timeline: TimelinePoint[]): PlacedMarker[] {
  const lastClock = Array<number>(TRACKS).fill(-Infinity);
  return timeline
    .flatMap((point) => point.markers)
    .filter((event) => event.kind !== "yellow")
    .map((event) => {
      const free = lastClock.findIndex((clock) => event.clock - clock > 3);
      const track = Math.max(0, free);
      lastClock[track] = event.clock;
      return { event, track };
    });
}

interface Props {
  match: Match;
  timeline: TimelinePoint[];
  finalClock: number;
}

export function TimelineChart({ match, timeline, finalClock }: Props) {
  const legend = (
    <ul className="flex flex-wrap gap-x-4 gap-y-1">
      {OUTCOMES.map((outcome) => (
        <li key={outcome} className="flex items-center gap-1.5">
          <span className="h-0.5 w-4 rounded-full" style={{ background: `var(--color-${outcome})` }} />
          {outcomeName(outcome, match)}
        </li>
      ))}
    </ul>
  );
  return (
    <Panel title="Win probability" aside={legend}>
      <div className="h-80 min-h-64 flex-1" role="img" aria-label={describe(match, timeline)}>
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={timeline} margin={{ top: TRACKS * TRACK_HEIGHT + 4, right: 12, bottom: 0, left: -14 }}>
            <CartesianGrid stroke="var(--color-line)" vertical={false} />
            <XAxis
              dataKey="clock"
              type="number"
              domain={[0, finalClock]}
              ticks={TICKS}
              tickFormatter={(clock: number) => (clock === 0 ? "KO" : `${clock}'`)}
              tick={{ fill: "var(--color-soft)", fontSize: 12 }}
              stroke="var(--color-line)"
              tickLine={false}
            />
            <YAxis
              domain={[0, 1]}
              ticks={[0, 0.25, 0.5, 0.75, 1]}
              tickFormatter={(value: number) => `${value * 100}%`}
              tick={{ fill: "var(--color-soft)", fontSize: 12 }}
              axisLine={false}
              tickLine={false}
            />
            {placeMarkers(timeline).map(({ event, track }, index) => (
              <ReferenceLine
                key={index}
                x={event.clock}
                stroke="var(--color-soft)"
                strokeOpacity={0.35}
                strokeDasharray="2 4"
                label={(props: { viewBox?: { x?: number; y?: number } }) => (
                  <g
                    transform={`translate(${props.viewBox?.x ?? 0} ${(props.viewBox?.y ?? 0) - 12 - track * TRACK_HEIGHT})`}
                  >
                    <EventGlyph kind={event.kind} side={event.side} />
                  </g>
                )}
              />
            ))}
            {OUTCOMES.map((outcome) => (
              <Line
                key={outcome}
                dataKey={outcome}
                stroke={`var(--color-${outcome})`}
                strokeWidth={2}
                dot={false}
                activeDot={{ r: 4, stroke: "var(--color-card)", strokeWidth: 2 }}
                isAnimationActive={false}
              />
            ))}
            <Tooltip
              cursor={{ stroke: "var(--color-soft)", strokeWidth: 1 }}
              isAnimationActive={false}
              content={({ active, payload }) =>
                active && payload?.length ? <PointCard point={payload[0].payload} match={match} /> : null
              }
            />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </Panel>
  );
}

function PointCard({ point, match }: { point: TimelinePoint; match: Match }) {
  return (
    <div className="min-w-44 rounded-lg border border-line bg-raised px-3 py-2 text-xs shadow-xl">
      <p className="mb-1.5 flex justify-between font-semibold tabular-nums">
        <span>{point.label}</span>
        <span>{point.score.join("–")}</span>
      </p>
      {OUTCOMES.map((outcome) => (
        <p key={outcome} className="flex items-center gap-2 leading-5">
          <span className="size-2 rounded-full" style={{ background: `var(--color-${outcome})` }} />
          <span className="flex-1 text-soft">{outcomeName(outcome, match)}</span>
          <span className="tabular-nums">{percent(point[outcome])}</span>
        </p>
      ))}
      {point.markers.map((event, index) => (
        <p key={index} className="mt-1 border-t border-line pt-1 text-soft">
          {EVENT_NAMES[event.kind]}
          {event.player ? `: ${event.player}` : ""}
        </p>
      ))}
    </div>
  );
}

function describe(match: Match, timeline: TimelinePoint[]): string {
  const last = timeline.at(-1);
  if (!last) return "Win probability chart, no data yet";
  const values = OUTCOMES.map((outcome) => `${outcomeName(outcome, match)} ${percent(last[outcome])}`);
  return `Win probability over time. At ${last.label}: ${values.join(", ")}`;
}
