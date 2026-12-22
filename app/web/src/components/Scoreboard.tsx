import { matchTime } from "../format";
import type { Match, Side } from "../types";
import { EventIcon } from "./EventIcon";

export function Scoreboard({ match }: { match: Match }) {
  const upcoming = match.status === "scheduled" && new Date(match.kickoff).getTime() > Date.now();
  return (
    <section aria-label="Score" className="rounded-xl bg-card px-5 pb-5 pt-6">
      <div className="grid grid-cols-[1fr_auto_1fr] items-start gap-4 sm:gap-8">
        <Team match={match} side="home" />
        <div className="text-center">
          <p className="font-score text-6xl font-semibold leading-none tabular-nums sm:text-7xl">
            {upcoming ? (
              <span className="text-soft">v</span>
            ) : (
              <>
                {match.score_home}
                <span className="mx-2 text-soft">–</span>
                {match.score_away}
              </>
            )}
          </p>
          <p className="mt-2 text-sm tabular-nums text-soft">{upcoming ? matchTime(match.kickoff) : match.clock_label}</p>
        </div>
        <Team match={match} side="away" />
      </div>
      <Stats match={match} />
    </section>
  );
}

function Team({ match, side }: { match: Match; side: Side }) {
  const home = side === "home";
  const events = match.events.filter((event) => event.side === side && event.kind !== "yellow");
  return (
    <div className={home ? "text-right" : "text-left"}>
      <h1 className="font-score text-2xl font-semibold leading-tight sm:text-4xl">
        {home ? match.home_team : match.away_team}
      </h1>
      <div className={`mt-2 h-1 w-10 rounded-full ${home ? "ml-auto bg-home" : "bg-away"}`} />
      <ul className="mt-3 space-y-1 text-sm text-soft">
        {events.map((event, index) => (
          <li key={index} className={`flex items-center gap-1.5 ${home ? "flex-row-reverse" : ""}`}>
            <EventIcon kind={event.kind} side={event.side} />
            <span>
              {event.player} {event.kind === "own_goal" && "(og) "}
              <span className="tabular-nums">{event.label}</span>
            </span>
          </li>
        ))}
      </ul>
    </div>
  );
}

function Stats({ match }: { match: Match }) {
  const { home_stats: home, away_stats: away } = match;
  const rows: [string, number | null, number | null, number][] = [
    ["Expected goals", home.xg, away.xg, 1],
    ["Shots", home.shots, away.shots, 0],
    ["On target", home.shots_on_target, away.shots_on_target, 0],
    ["Possession %", home.possession, away.possession, 0],
    ["Corners", home.corners, away.corners, 0],
  ];
  const known = rows.filter(([, a, b]) => a !== null && b !== null) as [string, number, number, number][];
  if (!known.length) return null;
  return (
    <dl className="mx-auto mt-6 grid max-w-3xl gap-x-10 gap-y-3 border-t border-line pt-5 sm:grid-cols-3">
      {known.map(([name, a, b, digits]) => (
        <div key={name}>
          <div className="flex items-baseline justify-between text-sm">
            <dd className="font-semibold tabular-nums">{a.toFixed(digits)}</dd>
            <dt className="text-soft">{name}</dt>
            <dd className="font-semibold tabular-nums">{b.toFixed(digits)}</dd>
          </div>
          <ShareBar home={a} away={b} />
        </div>
      ))}
    </dl>
  );
}

function ShareBar({ home, away }: { home: number; away: number }) {
  const share = home + away > 0 ? home / (home + away) : 0.5;
  const empty = home + away === 0;
  return (
    <div className="mt-1.5 flex h-1.5 gap-0.5 overflow-hidden rounded-full" aria-hidden>
      <div
        className={`transition-[width] duration-500 ${empty ? "bg-line" : "bg-home"}`}
        style={{ width: `${share * 100}%` }}
      />
      <div className={`flex-1 ${empty ? "bg-line" : "bg-away"}`} />
    </div>
  );
}
