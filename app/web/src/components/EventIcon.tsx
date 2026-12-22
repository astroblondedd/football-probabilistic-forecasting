import type { EventKind, Side } from "../types";

const CARD_COLOUR = { red: "var(--color-red-card)", yellow: "var(--color-yellow-card)" };

/** A 16-unit glyph centred on (0, 0): a ball in the scoring side's colour, or a card. */
export function EventGlyph({ kind, side }: { kind: EventKind; side: Side }) {
  if (kind === "red" || kind === "yellow") {
    return (
      <g>
        <rect x={-4.5} y={-6.5} width={9} height={13} rx={1.5} fill={CARD_COLOUR[kind]} />
        <rect x={-4.5} y={8} width={9} height={2} rx={1} fill={`var(--color-${side})`} />
      </g>
    );
  }
  return (
    <g>
      <circle r={7} fill={`var(--color-${side})`} />
      <path d="M0 -3.4 L3.2 -1 L2 2.8 L-2 2.8 L-3.2 -1 Z" fill="var(--color-card)" />
    </g>
  );
}

export function EventIcon({ kind, side }: { kind: EventKind; side: Side }) {
  return (
    <svg width={18} height={20} viewBox="-9 -9 18 20" aria-hidden className="shrink-0">
      <EventGlyph kind={kind} side={side} />
    </svg>
  );
}

export const EVENT_NAMES: Record<EventKind, string> = {
  goal: "Goal",
  own_goal: "Own goal",
  red: "Red card",
  yellow: "Yellow card",
};
