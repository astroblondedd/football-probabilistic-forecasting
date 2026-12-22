import type { Match, Outcome } from "./types";

/** Whole percentages, without rounding an open outcome to 0% or 100%. */
export function percent(value: number): string {
  if (value > 0 && value < 0.01) return "<1%";
  if (value < 1 && value > 0.99) return ">99%";
  return `${Math.round(value * 100)}%`;
}

export function points(value: number): string {
  const rounded = Math.round(value * 100);
  return rounded === 0 ? "0" : `${rounded > 0 ? "+" : "−"}${Math.abs(rounded)}`;
}

export function outcomeName(outcome: Outcome, match: Pick<Match, "home_team" | "away_team">): string {
  return { home: match.home_team, draw: "Draw", away: match.away_team }[outcome];
}

export function matchDate(iso: string): string {
  return new Date(iso).toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric" });
}

export function matchTime(iso: string): string {
  return new Date(iso).toLocaleString("en-GB", {
    weekday: "short",
    day: "numeric",
    month: "short",
    hour: "2-digit",
    minute: "2-digit",
  });
}
