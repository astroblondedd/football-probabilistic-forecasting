import type { Match, PreMatch } from "../types";
import { Panel } from "./Panel";

export function DriversPanel({ match, preMatch }: { match: Match; preMatch: PreMatch }) {
  const largest = Math.max(...preMatch.drivers.map((driver) => Math.abs(driver.value)), 0.01);
  return (
    <Panel title="What shaped the pre-match forecast">
      <div className="mb-3 flex justify-between text-xs text-soft">
        <span>← favours {match.away_team}</span>
        <span>favours {match.home_team} →</span>
      </div>
      <ul className="space-y-3">
        {preMatch.drivers.map(({ name, value }) => {
          const home = value >= 0;
          const width = `${(Math.abs(value) / largest) * 50}%`;
          return (
            <li key={name}>
              <div className="mb-1 flex justify-between text-sm">
                <span>{name}</span>
                <span className="tabular-nums text-soft">
                  {home ? "+" : "−"}
                  {Math.abs(value).toFixed(2)}
                </span>
              </div>
              <div className="relative h-2 rounded-full bg-raised">
                <div
                  className={`absolute h-full ${home ? "left-1/2 rounded-r-full bg-home" : "right-1/2 rounded-l-full bg-away"}`}
                  style={{ width }}
                />
                <div className="absolute left-1/2 h-full w-px bg-soft" />
              </div>
            </li>
          );
        })}
      </ul>
      <p className="mt-auto pt-4 text-xs leading-relaxed text-soft">
        Contribution to home-versus-away log-odds in the LightGBM part of the stack.
      </p>
    </Panel>
  );
}
