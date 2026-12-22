import { Pause, Play, RotateCcw } from "lucide-react";

export const SPEEDS = [1, 3, 8];

interface Props {
  clock: number;
  label: string;
  finalClock: number;
  playing: boolean;
  speed: number;
  onToggle: () => void;
  onSeek: (clock: number) => void;
  onSpeed: (speed: number) => void;
}

export function PlaybackBar({ clock, label, finalClock, playing, speed, onToggle, onSeek, onSpeed }: Props) {
  const finished = clock >= finalClock;
  const action = finished ? "Replay from kick-off" : playing ? "Pause" : "Play";
  const Icon = finished ? RotateCcw : playing ? Pause : Play;
  return (
    <div className="flex flex-wrap items-center gap-x-5 gap-y-3 rounded-xl bg-card px-5 py-3">
      <button
        type="button"
        onClick={onToggle}
        aria-label={action}
        title={action}
        className="grid size-10 place-items-center rounded-full bg-ink text-pitch hover:bg-white"
      >
        <Icon size={18} fill={finished ? "none" : "currentColor"} />
      </button>
      <input
        type="range"
        min={0}
        max={finalClock}
        value={clock}
        onChange={(event) => onSeek(Number(event.target.value))}
        aria-label="Match minute"
        aria-valuetext={label}
        className="h-6 min-w-40 flex-1"
      />
      <span className="w-14 text-right text-sm tabular-nums text-soft">{label}</span>
      <div role="group" aria-label="Playback speed in match minutes per second" className="flex rounded-lg bg-raised p-0.5">
        {SPEEDS.map((value) => (
          <button
            key={value}
            type="button"
            aria-pressed={value === speed}
            onClick={() => onSpeed(value)}
            className={`rounded-md px-2.5 py-1 text-xs tabular-nums ${
              value === speed ? "bg-line font-semibold text-ink" : "text-soft hover:text-ink"
            }`}
          >
            {value} min/s
          </button>
        ))}
      </div>
    </div>
  );
}
