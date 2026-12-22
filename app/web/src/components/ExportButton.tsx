import { Download } from "lucide-react";
import { useState } from "react";
import { cardFilename, renderMatchCard } from "../matchCard";
import type { Mode, Snapshot } from "../types";

export function ExportButton({ snapshot, mode }: { snapshot: Snapshot; mode: Mode }) {
  const [failed, setFailed] = useState(false);

  const save = async () => {
    try {
      const url = URL.createObjectURL(await renderMatchCard(snapshot, mode));
      const link = Object.assign(document.createElement("a"), { href: url, download: cardFilename(snapshot.match) });
      link.click();
      setTimeout(() => URL.revokeObjectURL(url), 10_000);
      setFailed(false);
    } catch {
      setFailed(true);
    }
  };

  return (
    <button
      type="button"
      onClick={save}
      disabled={!snapshot.probabilities}
      className="flex items-center gap-2 rounded-lg border border-line bg-card px-4 py-2 text-sm font-semibold hover:border-soft/50 hover:bg-raised disabled:opacity-50"
    >
      <Download size={16} aria-hidden />
      {failed ? "Export failed, try again" : "Export Match Card (PNG)"}
    </button>
  );
}
