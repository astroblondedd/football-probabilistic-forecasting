import { useCallback, useEffect, useState } from "react";
import { useMatchList, useMatchStream } from "../api";
import { AnalysisPanel, EventsPanel } from "../components/AnalysisPanel";
import { DriversPanel } from "../components/DriversPanel";
import { ExportButton } from "../components/ExportButton";
import { MarketPanel } from "../components/MarketPanel";
import { MatchPicker } from "../components/MatchPicker";
import { Notice } from "../components/Notice";
import { PlaybackBar } from "../components/PlaybackBar";
import { ProbabilityPanel } from "../components/ProbabilityPanel";
import { Scoreboard } from "../components/Scoreboard";
import { TimelineChart } from "../components/TimelineChart";
import { WhatIfPanel } from "../components/WhatIfPanel";
import type { Mode, Snapshot, TimelinePoint } from "../types";

const LIVE_FINAL_CLOCK = 97;
const SERVER_DOWN = import.meta.env.DEV
  ? "Cannot reach the server. Start it with python -m app.dev; retrying."
  : "Waking the server. The first visit after a quiet spell can take a minute.";

export function MatchCentre() {
  const { data, failed } = useMatchList();
  const [mode, setMode] = useState<Mode>("replay");
  const [selected, setSelected] = useState<Record<Mode, string | null>>({ replay: null, live: null });
  const [start, setStart] = useState(0);
  const [speed, setSpeed] = useState(3);
  const [playing, setPlaying] = useState(true);

  const available = data?.matches[mode] ?? [];
  const matchId = available.find((match) => match.id === selected[mode])?.id ?? available[0]?.id ?? null;
  const stopAt = useCallback((finalClock: number) => {
    setStart(finalClock);
    setPlaying(false);
  }, []);
  const { snapshot, timeline, connected } = useMatchStream(
    matchId ? { mode, matchId, start, speed, playing } : null,
    stopAt,
  );
  const clock = snapshot?.match.clock ?? 0;
  const replay = data?.matches.replay.find((match) => match.id === matchId);

  useEffect(() => {
    if (snapshot) {
      const { home_team, away_team, score_home, score_away, clock: minute } = snapshot.match;
      const score = minute > 0 ? `${score_home}–${score_away}` : "v";
      document.title = `${home_team} ${score} ${away_team} · Match Centre`;
    }
  }, [snapshot]);

  const restart = () => {
    setStart(0);
    setPlaying(true);
  };
  const selectMatch = (id: string) => {
    setSelected({ ...selected, [mode]: id });
    restart();
  };
  const togglePlay = () => {
    if (replay && clock >= replay.final_clock) return restart();
    setStart(clock);
    setPlaying(!playing);
  };

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <ModeSwitch mode={mode} onChange={(next) => (setMode(next), restart())} />
        {snapshot && <ExportButton snapshot={snapshot} mode={mode} />}
      </div>

      {failed && <Notice>{SERVER_DOWN}</Notice>}
      {!connected && !failed && <Notice>Connection lost. Reconnecting.</Notice>}
      {data && (
        <MatchPicker
          mode={mode}
          matches={data.matches}
          status={data.status}
          selected={matchId}
          onSelect={selectMatch}
        />
      )}

      {snapshot && matchId && (
        <>
          <Scoreboard match={snapshot.match} />
          {mode === "replay" && replay && (
            <PlaybackBar
              clock={clock}
              label={snapshot.match.clock_label}
              finalClock={replay.final_clock}
              playing={playing}
              speed={speed}
              onToggle={togglePlay}
              onSeek={(value) => (setStart(value), setPlaying(false))}
              onSpeed={(value) => (setStart(clock), setSpeed(value))}
            />
          )}
          <Dashboard
            key={matchId}
            mode={mode}
            snapshot={snapshot}
            timeline={timeline}
            finalClock={replay?.final_clock ?? Math.max(LIVE_FINAL_CLOCK, clock)}
          />
        </>
      )}
    </div>
  );
}

interface DashboardProps {
  mode: Mode;
  snapshot: Snapshot;
  timeline: TimelinePoint[];
  finalClock: number;
}

function Dashboard({ mode, snapshot, timeline, finalClock }: DashboardProps) {
  const { match, probabilities, pre_match: preMatch, market, analysis, notes } = snapshot;
  const started = timeline.length > 0;
  return (
    <>
      {notes.map((note) => (
        <Notice key={note}>{note}</Notice>
      ))}
      {probabilities && preMatch && (
        <>
          <div className="grid gap-4 lg:grid-cols-[2fr_1fr]">
            {started ? (
              <TimelineChart match={match} timeline={timeline} finalClock={finalClock} />
            ) : (
              <DriversPanel match={match} preMatch={preMatch} />
            )}
            <ProbabilityPanel match={match} probabilities={probabilities} preMatch={preMatch} />
          </div>
          <div className="grid gap-4 lg:grid-cols-2">
            <WhatIfPanel mode={mode} match={match} />
            <MarketPanel match={match} market={market} />
          </div>
          <div className="grid gap-4 md:grid-cols-2 lg:grid-cols-3">
            <AnalysisPanel insights={analysis} />
            {started && <DriversPanel match={match} preMatch={preMatch} />}
            <EventsPanel match={match} />
          </div>
        </>
      )}
      {!probabilities && <EventsPanel match={match} />}
    </>
  );
}

function ModeSwitch({ mode, onChange }: { mode: Mode; onChange: (mode: Mode) => void }) {
  return (
    <div role="group" aria-label="Data source" className="flex rounded-lg bg-card p-1 text-sm">
      {(["replay", "live"] as const).map((value) => (
        <button
          key={value}
          type="button"
          aria-pressed={mode === value}
          onClick={() => mode !== value && onChange(value)}
          className={`rounded-md px-4 py-1.5 ${
            mode === value ? "bg-line font-semibold text-ink" : "text-soft hover:text-ink"
          }`}
        >
          {value === "replay" ? "Replay" : "Live"}
        </button>
      ))}
    </div>
  );
}
