export type Mode = "replay" | "live";
export type Outcome = "home" | "draw" | "away";
export type Side = "home" | "away";
export type EventKind = "goal" | "own_goal" | "red" | "yellow";

export interface Probabilities {
  home: number;
  draw: number;
  away: number;
  over_2_5: number;
  under_2_5: number;
}

export interface MatchEvent {
  clock: number;
  label: string;
  kind: EventKind;
  side: Side;
  player: string | null;
  xg: number | null;
  time_estimated: boolean;
}

export interface TeamStats {
  shots: number | null;
  shots_on_target: number | null;
  xg: number | null;
  yellow_cards: number;
  red_cards: number;
  possession: number | null;
  corners: number | null;
}

export interface Match {
  match_id: string;
  home_team: string;
  away_team: string;
  kickoff: string;
  status: "scheduled" | "live" | "halftime" | "finished" | "postponed";
  clock: number;
  clock_label: string;
  score_home: number;
  score_away: number;
  home_stats: TeamStats;
  away_stats: TeamStats;
  events: MatchEvent[];
}

export interface MarketRow {
  outcome: Outcome;
  odds: number;
  market: number;
  model: number;
  edge: number;
}

export interface Market {
  source: string;
  margin: number;
  margin_removed: boolean;
  rows: MarketRow[];
}

export interface PreMatch {
  home: number;
  draw: number;
  away: number;
  home_rate: number;
  away_rate: number;
  drivers: { name: string; value: number }[];
  source: string;
}

export interface Insight {
  kind: string;
  title: string;
  body: string;
}

export interface Snapshot {
  match: Match;
  probabilities: Probabilities | null;
  market: Market | null;
  pre_match: PreMatch | null;
  analysis: Insight[];
  notes: string[];
}

export interface TimelinePoint extends Probabilities {
  clock: number;
  label: string;
  score: [number, number];
  markers: MatchEvent[];
}

export interface ReplaySummary {
  id: string;
  headline: string;
  season: number;
  kickoff: string;
  home_team: string;
  away_team: string;
  final_clock: number;
}

export interface LiveSummary {
  id: string;
  kickoff: string;
  home_team: string;
  away_team: string;
  status: Match["status"];
  clock_label: string;
  score: [number, number];
}

export interface MatchList {
  replay: ReplaySummary[];
  live: LiveSummary[];
}

export interface Status {
  live_enabled: boolean;
  odds_enabled: boolean;
  errors: Record<string, string>;
  cache_age_seconds: Record<string, number>;
  requests_left: Record<string, number>;
  odds_teams_not_in_fixtures: string[];
}

export interface Scenario {
  home_goals: number;
  away_goals: number;
  home_reds: number;
  away_reds: number;
}

export interface WhatIfResult {
  clock_label: string;
  score: [number, number];
  before: Probabilities;
  after: Probabilities;
}

export interface ScoreSummary {
  name: string;
  log_loss: number | null;
  brier: number | null;
  rps: number | null;
}

export interface LockedMatch {
  key: string;
  kickoff: number;
  home_team: string;
  away_team: string;
  locked_at: number | null;
  model_version: string;
  probabilities: [number, number, number];
  closing_odds: [number | null, number | null, number | null];
}

export interface GradedMatch extends LockedMatch {
  score: [number, number];
  outcome: Outcome;
  log_loss: number;
  rps: number | null;
}

export interface CumulativePoint {
  match: number;
  kickoff: number;
  model_log_loss?: number | null;
  market_log_loss?: number | null;
  model_rps?: number | null;
  market_rps?: number | null;
}

export interface CalibrationBin {
  forecast: number;
  observed: number;
  count: number;
}

export interface TrackRecordData {
  mode: "live" | "preview";
  label: string;
  matches: number;
  market_matches: number | null;
  summary: ScoreSummary[];
  pending: string[];
  cumulative: CumulativePoint[];
  calibration: CalibrationBin[];
  history: GradedMatch[];
  locked: LockedMatch[];
}

export interface MethodologyData {
  components: Record<"dixon_coles" | "walk_forward_splits" | "rps" | "devig" | "in_play", boolean>;
  backtest: { model: string; log_loss: number | null; rps: number | null; brier: number | null }[];
}
