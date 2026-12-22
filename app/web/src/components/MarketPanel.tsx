import { outcomeName, percent, points } from "../format";
import type { Market, Match } from "../types";
import { Panel } from "./Panel";

export function MarketPanel({ match, market }: { match: Match; market: Market | null }) {
  return (
    <Panel title="Model against market" aside={market?.source}>
      {market ? <Table match={match} market={market} /> : <p className="text-sm text-soft">{reason(match)}</p>}
    </Panel>
  );
}

function reason(match: Match): string {
  return match.status === "finished" ? "The market closed at full time." : "No prices are available for this match.";
}

function Table({ match, market }: { match: Match; market: Market }) {
  return (
    <>
      <table className="w-full text-sm tabular-nums">
        <thead className="text-xs text-soft">
          <tr>
            <th className="pb-2 text-left font-normal">Outcome</th>
            <th className="pb-2 text-right font-normal">Price</th>
            <th className="pb-2 text-right font-normal">Market</th>
            <th className="pb-2 text-right font-normal">Model</th>
            <th className="pb-2 text-right font-normal">Edge</th>
          </tr>
        </thead>
        <tbody>
          {market.rows.map((row) => (
            <tr key={row.outcome} className="border-t border-line">
              <td className="py-2.5">
                <span className="flex items-center gap-2">
                  <span className="size-2 rounded-full" style={{ background: `var(--color-${row.outcome})` }} />
                  {outcomeName(row.outcome, match)}
                </span>
              </td>
              <td className="text-right">{row.odds.toFixed(2)}</td>
              <td className="text-right">{percent(row.market)}</td>
              <td className="text-right">{percent(row.model)}</td>
              <td className={`text-right font-semibold ${row.edge > 0.005 ? "text-ink" : "text-soft"}`}>
                {points(row.edge)}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="mt-auto pt-4 text-xs leading-relaxed text-soft">
        Edge is model minus market, in percentage points.{" "}
        {market.margin_removed
          ? "The bookmaker margin has been removed."
          : `Market figures still include the bookmaker's ${(market.margin * 100).toFixed(1)}% margin.`}{" "}
        In back-tests the market beat this model, so treat a gap as a question, not a tip.
      </p>
    </>
  );
}
