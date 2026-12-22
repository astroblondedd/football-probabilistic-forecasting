import type { ReactNode } from "react";

export function Notice({ children }: { children: ReactNode }) {
  return (
    <p role="status" className="rounded-lg border border-line bg-raised px-4 py-2.5 text-sm text-soft">
      {children}
    </p>
  );
}
