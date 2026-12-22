import { lazy, Suspense, useEffect, useState } from "react";
import { MatchCentre } from "./pages/MatchCentre";

const TrackRecord = lazy(() => import("./pages/TrackRecord"));
const Methodology = lazy(() => import("./pages/Methodology"));

const PAGES = [
  { hash: "", name: "Match Centre", Page: MatchCentre },
  { hash: "#track-record", name: "Track Record", Page: TrackRecord },
  { hash: "#methodology", name: "Methodology", Page: Methodology },
];

export function App() {
  const hash = useHash();
  const current = PAGES.find((page) => page.hash === hash) ?? PAGES[0];

  useEffect(() => {
    document.title = current.name;
    window.scrollTo(0, 0);
  }, [current]);

  return (
    <div className="mx-auto max-w-7xl px-4 pb-10 sm:px-6">
      <header className="mb-5 border-b border-line">
        <nav aria-label="Pages" className="-mb-px flex gap-6 overflow-x-auto sm:gap-8">
          {PAGES.map((page) => (
            <a
              key={page.name}
              href={page.hash || "#"}
              aria-current={page === current ? "page" : undefined}
              className={`whitespace-nowrap border-b-2 pb-3 pt-4 font-score text-xl font-semibold transition-colors sm:text-2xl ${
                page === current ? "border-ink text-ink" : "border-transparent text-soft hover:text-ink"
              }`}
            >
              {page.name}
            </a>
          ))}
        </nav>
      </header>
      <main>
        <Suspense fallback={null}>
          <current.Page />
        </Suspense>
      </main>
    </div>
  );
}

function useHash(): string {
  const [hash, setHash] = useState(window.location.hash);
  useEffect(() => {
    const update = () => setHash(window.location.hash);
    window.addEventListener("hashchange", update);
    return () => window.removeEventListener("hashchange", update);
  }, []);
  return hash;
}
