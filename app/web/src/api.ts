import { useEffect, useState } from "react";
import type { MatchList, Mode, Scenario, Snapshot, Status, TimelinePoint, WhatIfResult } from "./types";

/** Empty in development (Vite proxies /api); the backend's address in production. */
const API = (import.meta.env.VITE_API_URL ?? "").replace(/\/$/, "");

async function getJson<T>(url: string): Promise<T> {
  const response = await fetch(API + url);
  if (!response.ok) throw new Error(`${url}: ${response.status}`);
  return response.json();
}

/** Match list and server status, re-read from the local cache every 30 seconds. */
export function useMatchList() {
  const [data, setData] = useState<{ matches: MatchList; status: Status } | null>(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    let active = true;
    const load = async () => {
      try {
        const [matches, status] = await Promise.all([
          getJson<MatchList>("/api/matches"),
          getJson<Status>("/api/status"),
        ]);
        if (active) {
          setData({ matches, status });
          setFailed(false);
        }
      } catch {
        if (active) setFailed(true);
      }
    };
    load();
    const timer = setInterval(load, failed ? 3_000 : 30_000);
    return () => {
      active = false;
      clearInterval(timer);
    };
  }, [failed]);

  return { data, failed };
}

export interface StreamRequest {
  mode: Mode;
  matchId: string;
  start: number;
  speed: number;
  playing: boolean;
}

interface StreamState {
  matchId: string | null;
  snapshot: Snapshot | null;
  timeline: TimelinePoint[];
}

const EMPTY: StreamState = { matchId: null, snapshot: null, timeline: [] };

/** Follow one match over Server-Sent Events. A paused replay loads one frame and disconnects. */
export function useMatchStream(request: StreamRequest | null, onEnd: (clock: number) => void) {
  const [state, setState] = useState<StreamState>(EMPTY);
  const [connected, setConnected] = useState(true);
  const { mode, matchId, start, speed, playing } = request ?? {};

  useEffect(() => {
    if (!mode || !matchId) {
      setState(EMPTY);
      return;
    }
    const query = mode === "replay" ? `?start=${start}&speed=${speed}` : "";
    let clock = start ?? 0;
    const source = new EventSource(`${API}/api/${mode}/${encodeURIComponent(matchId)}/stream${query}`);

    source.addEventListener("init", (event) => {
      const { snapshot, timeline } = JSON.parse((event as MessageEvent).data);
      clock = snapshot.match.clock;
      setState({ matchId, snapshot, timeline });
      setConnected(true);
      if (mode === "replay" && !playing) source.close();
    });
    source.addEventListener("tick", (event) => {
      const { snapshot, point } = JSON.parse((event as MessageEvent).data);
      clock = snapshot.match.clock;
      setState((previous) => ({
        matchId,
        snapshot,
        timeline: point ? [...previous.timeline.filter((p) => p.clock < point.clock), point] : previous.timeline,
      }));
    });
    source.addEventListener("end", () => {
      source.close();
      if (mode === "replay") onEnd(clock);
    });
    source.onerror = () => setConnected(false);
    return () => source.close();
  }, [mode, matchId, start, speed, playing, onEnd]);

  const current = state.matchId === matchId ? state : EMPTY;
  return { snapshot: current.snapshot, timeline: current.timeline, connected };
}

/** Recompute the scenario whenever it, or the match clock, changes. */
export function useWhatIf(mode: Mode, matchId: string, clock: number, scenario: Scenario, enabled: boolean) {
  const [result, setResult] = useState<WhatIfResult | null>(null);

  useEffect(() => {
    if (!enabled) {
      setResult(null);
      return;
    }
    const controller = new AbortController();
    fetch(`${API}/api/what-if`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ mode, match_id: matchId, clock, scenario }),
      signal: controller.signal,
    })
      .then((response) => (response.ok ? response.json() : null))
      .then(setResult)
      .catch(() => undefined); // aborted by a newer request
    return () => controller.abort();
  }, [mode, matchId, clock, scenario, enabled]);

  return result;
}

/** Load a page's data once. */
export function useJson<T>(url: string) {
  const [data, setData] = useState<T | null>(null);
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    let active = true;
    getJson<T>(url).then(
      (body) => active && setData(body),
      () => active && setFailed(true),
    );
    return () => {
      active = false;
    };
  }, [url]);

  return { data, failed };
}
