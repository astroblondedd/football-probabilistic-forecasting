import { matchDate, outcomeName, percent, points } from "./format";
import type { Match, Mode, Outcome, Snapshot } from "./types";

const WIDTH = 1200;
const HEIGHT = 675;
const SCALE = 2;
const MARGIN = 64;
const OUTCOMES: Outcome[] = ["home", "draw", "away"];
const SCORE_FONT = '"Barlow Condensed"';
const TEXT_FONT = '"Inter Variable", sans-serif';

type Align = "left" | "center" | "right";
type Colours = Record<"pitch" | "card" | "raised" | "line" | "ink" | "soft" | Outcome, string>;

interface Pen {
  context: CanvasRenderingContext2D;
  colours: Colours;
}

/** Draw the shareable summary. Everything on it comes from the current snapshot. */
export async function renderMatchCard(snapshot: Snapshot, mode: Mode): Promise<Blob> {
  await Promise.all([
    document.fonts.load(`600 100px ${SCORE_FONT}`),
    document.fonts.load(`400 20px ${TEXT_FONT}`),
    document.fonts.load(`600 20px ${TEXT_FONT}`),
  ]);
  const canvas = Object.assign(document.createElement("canvas"), { width: WIDTH * SCALE, height: HEIGHT * SCALE });
  const context = canvas.getContext("2d");
  if (!context) throw new Error("Canvas is not available");
  context.scale(SCALE, SCALE);
  const pen = { context, colours: readColours() };
  context.fillStyle = pen.colours.pitch;
  context.fillRect(0, 0, WIDTH, HEIGHT);
  drawHeader(pen, snapshot, mode);
  drawProbabilities(pen, snapshot);
  drawExpectedGoals(pen, snapshot);
  drawMarket(pen, snapshot);
  drawFooter(pen, snapshot);
  return new Promise((resolve, reject) =>
    canvas.toBlob((blob) => (blob ? resolve(blob) : reject(new Error("Export failed"))), "image/png"),
  );
}

export function cardFilename(match: Match): string {
  const moment = match.clock > 0 ? match.clock_label : "pre-match";
  const slug = `${match.home_team}-${match.away_team}-${moment}`.toLowerCase();
  return `${slug.replace(/[^a-z0-9]+/g, "-").replace(/-$/, "")}.png`;
}

function readColours(): Colours {
  const style = getComputedStyle(document.documentElement);
  const names = ["pitch", "card", "raised", "line", "ink", "soft", "home", "draw", "away"] as const;
  return Object.fromEntries(names.map((name) => [name, style.getPropertyValue(`--color-${name}`).trim()])) as Colours;
}

interface TextOptions {
  size: number;
  colour?: string;
  align?: Align;
  bold?: boolean;
  score?: boolean;
  maxWidth?: number;
}

function text({ context, colours }: Pen, value: string, x: number, y: number, options: TextOptions) {
  const { size, colour = colours.ink, align = "left", bold = false, score = false, maxWidth } = options;
  context.fillStyle = colour;
  context.textAlign = align;
  const setFont = (pixels: number) => {
    context.font = `${bold || score ? 600 : 400} ${pixels}px ${score ? SCORE_FONT : TEXT_FONT}`;
  };
  setFont(size);
  const width = context.measureText(value).width;
  if (maxWidth && width > maxWidth) setFont((size * maxWidth) / width);
  context.fillText(value, x, y);
}

function box({ context }: Pen, x: number, y: number, width: number, height: number, radius: number, colour: string) {
  context.fillStyle = colour;
  context.beginPath();
  context.roundRect(x, y, Math.max(width, 0), height, radius);
  context.fill();
}

function drawHeader(pen: Pen, { match }: Snapshot, mode: Mode) {
  const { colours } = pen;
  const scheduled = match.status === "scheduled" || match.clock === 0;
  const state = scheduled ? "Pre-match" : match.status === "finished" ? "Full time" : match.clock_label;
  text(pen, `Premier League, ${matchDate(match.kickoff)}`, MARGIN, 66, { size: 20, colour: colours.soft });
  text(pen, mode === "replay" ? `${state} (replay)` : state, WIDTH - MARGIN, 66, {
    size: 20, colour: colours.soft, align: "right",
  });
  const centre = scheduled ? "v" : `${match.score_home}–${match.score_away}`;
  text(pen, centre, WIDTH / 2, 172, { size: scheduled ? 72 : 112, score: true, align: "center" });
  text(pen, match.home_team, WIDTH / 2 - 130, 160, { size: 68, score: true, align: "right", maxWidth: 400 });
  text(pen, match.away_team, WIDTH / 2 + 130, 160, { size: 68, score: true, maxWidth: 400 });
  box(pen, WIDTH / 2 - 190, 180, 60, 6, 3, colours.home);
  box(pen, WIDTH / 2 + 130, 180, 60, 6, 3, colours.away);
}

function drawProbabilities(pen: Pen, { match, probabilities }: Snapshot) {
  if (!probabilities) return;
  const width = WIDTH - 2 * MARGIN;
  const gap = 4;
  const usable = width - 2 * gap;
  let x = MARGIN;
  pen.context.save();
  pen.context.beginPath();
  pen.context.roundRect(MARGIN, 304, width, 28, 14);
  pen.context.clip();
  for (const outcome of OUTCOMES) {
    box(pen, x, 304, usable * probabilities[outcome], 28, 0, pen.colours[outcome]);
    x += usable * probabilities[outcome] + gap;
  }
  pen.context.restore();
  const columns: [Outcome, number, Align][] = [
    ["home", MARGIN, "left"],
    ["draw", WIDTH / 2, "center"],
    ["away", WIDTH - MARGIN, "right"],
  ];
  for (const [outcome, position, align] of columns) {
    text(pen, percent(probabilities[outcome]), position, 288, { size: 60, score: true, align });
    const name = outcome === "draw" ? "Draw" : `${outcomeName(outcome, match)} win`;
    text(pen, name, position, 360, { size: 18, colour: pen.colours.soft, align });
  }
}

const PANEL_TOP = 396;
const PANEL_HEIGHT = 200;

function drawExpectedGoals(pen: Pen, { match, pre_match: preMatch }: Snapshot) {
  const { colours } = pen;
  const started = match.home_stats.xg !== null && match.away_stats.xg !== null && match.clock > 0;
  const home = started ? match.home_stats.xg! : (preMatch?.home_rate ?? 0);
  const away = started ? match.away_stats.xg! : (preMatch?.away_rate ?? 0);
  const width = 500;
  const inner = width - 56;
  box(pen, MARGIN, PANEL_TOP, width, PANEL_HEIGHT, 16, colours.card);
  text(pen, started ? "Expected goals (xG)" : "Forecast goals", MARGIN + 28, PANEL_TOP + 42, { size: 18, bold: true });
  const largest = Math.max(home, away, 0.1);
  const rows = [
    [match.home_team, home, colours.home],
    [match.away_team, away, colours.away],
  ] as const;
  rows.forEach(([name, value, colour], index) => {
    const y = PANEL_TOP + 82 + index * 58;
    text(pen, name, MARGIN + 28, y, { size: 18, colour: colours.soft });
    text(pen, value.toFixed(1), MARGIN + width - 28, y + 2, { size: 28, score: true, align: "right" });
    box(pen, MARGIN + 28, y + 12, inner, 10, 5, colours.line);
    box(pen, MARGIN + 28, y + 12, (inner * value) / largest, 10, 5, colour);
  });
}

function drawMarket(pen: Pen, { match, market }: Snapshot) {
  const { colours } = pen;
  const left = MARGIN + 524;
  const right = WIDTH - MARGIN;
  box(pen, left, PANEL_TOP, right - left, PANEL_HEIGHT, 16, colours.card);
  text(pen, "Model against market", left + 28, PANEL_TOP + 42, { size: 18, bold: true });
  if (!market) {
    const reason = match.status === "finished" ? "The market closed at full time." : "No prices for this match.";
    text(pen, reason, left + 28, PANEL_TOP + 84, { size: 18, colour: colours.soft });
    return;
  }
  const columns = [right - 250, right - 170, right - 95, right - 28];
  ["Price", "Market", "Model", "Edge"].forEach((name, index) =>
    text(pen, name, columns[index], PANEL_TOP + 74, { size: 14, colour: colours.soft, align: "right" }),
  );
  market.rows.forEach((row, index) => {
    const y = PANEL_TOP + 106 + index * 34;
    box(pen, left + 28, y - 11, 10, 10, 5, colours[row.outcome]);
    text(pen, outcomeName(row.outcome, match), left + 48, y, { size: 18, maxWidth: 170 });
    const values = [row.odds.toFixed(2), percent(row.market), percent(row.model), points(row.edge)];
    values.forEach((value, column) =>
      text(pen, value, columns[column], y, { size: 18, align: "right", bold: column === 3 }),
    );
  });
}

/** Caveats travel with the image, because it will be seen without the site around it. */
function drawFooter(pen: Pen, { market }: Snapshot) {
  const notes = [
    market && `${market.source}${market.margin_removed ? "" : ", bookmaker margin included"}.`,
    "Not betting advice.",
  ].filter(Boolean);
  text(pen, notes.join("  "), MARGIN, 638, { size: 15, colour: pen.colours.soft, maxWidth: WIDTH - 2 * MARGIN });
}
