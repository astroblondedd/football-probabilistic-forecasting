import { matchDate, matchTime } from "../format";
import type { MatchList, Mode, Status } from "../types";

interface Props {
  mode: Mode;
  matches: MatchList;
  status: Status;
  selected: string | null;
  onSelect: (id: string) => void;
}

export function MatchPicker({ mode, matches, status, selected, onSelect }: Props) {
  if (mode === "live" && !matches.live.length) return <LiveUnavailable status={status} />;
  return (
    <nav aria-label="Matches" className="-mx-1 flex snap-x gap-3 overflow-x-auto px-1 pb-2 pt-1">
      {mode === "replay"
        ? matches.replay.map((match) => (
            <Card
              key={match.id}
              active={match.id === selected}
              onClick={() => onSelect(match.id)}
              title={`${match.home_team} v ${match.away_team}`}
              meta={matchDate(match.kickoff)}
              detail={match.headline}
            />
          ))
        : matches.live.map((match) => (
            <Card
              key={match.id}
              active={match.id === selected}
              onClick={() => onSelect(match.id)}
              title={`${match.home_team} v ${match.away_team}`}
              meta={match.status === "scheduled" ? matchTime(match.kickoff) : match.clock_label}
              detail={match.status === "scheduled" ? "Upcoming" : `${match.score[0]}–${match.score[1]}`}
              live={match.status === "live" || match.status === "halftime"}
            />
          ))}
    </nav>
  );
}

interface CardProps {
  active: boolean;
  title: string;
  meta: string;
  detail: string;
  live?: boolean;
  onClick: () => void;
}

function Card({ active, title, meta, detail, live, onClick }: CardProps) {
  return (
    <button
      type="button"
      onClick={onClick}
      aria-pressed={active}
      className={`min-w-64 flex-1 snap-start rounded-xl border px-4 py-3 text-left transition-colors ${
        active ? "border-soft bg-raised" : "border-line bg-card hover:border-soft/50"
      }`}
    >
      <span className="block font-semibold">{title}</span>
      <span className="mt-1 flex items-baseline justify-between gap-3 text-sm text-soft">
        <span>{detail}</span>
        <span className="flex items-center gap-1.5 whitespace-nowrap text-xs text-soft">
          {live && <span className="size-2 rounded-full bg-red-card" aria-label="Live" />}
          {meta}
        </span>
      </span>
    </button>
  );
}

function LiveUnavailable({ status }: { status: Status }) {
  const problems = Object.values(status.errors);
  return (
    <div className="rounded-xl border border-line bg-card px-5 py-4 text-sm">
      <p className="font-semibold">
        {status.live_enabled ? "No live or upcoming matches yet" : "Live mode needs an API key"}
      </p>
      <p className="mt-1 max-w-prose text-soft">
        {status.live_enabled
          ? "Fixtures appear here after the first successful update."
          : "Set API_FOOTBALL_KEY before starting the server, and ODDS_API_KEY for live prices. Replay mode works without either."}
      </p>
      {problems.map((problem) => (
        <p key={problem} className="mt-2 text-yellow-card">
          {problem}
        </p>
      ))}
    </div>
  );
}
