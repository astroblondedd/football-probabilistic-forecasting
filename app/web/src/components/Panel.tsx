import type { ReactNode } from "react";

interface Props {
  title: string;
  aside?: ReactNode;
  className?: string;
  children: ReactNode;
}

export function Panel({ title, aside, className = "", children }: Props) {
  return (
    <section className={`flex flex-col rounded-xl bg-card p-5 ${className}`}>
      <header className="mb-4 flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
        <h2 className="text-[15px] font-semibold">{title}</h2>
        {aside && <div className="text-xs text-soft">{aside}</div>}
      </header>
      {children}
    </section>
  );
}
