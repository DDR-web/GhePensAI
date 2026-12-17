import type { ComponentProps } from 'react';
import { Info } from './Info';

type Step = [string, string, ComponentProps<typeof Info>['topic']];

export function WorkspaceIntro({
  title,
  instruction,
  steps,
}: {
  title: string;
  instruction: string;
  steps: Step[];
}) {
  return (
    <div className="@container flex min-h-full flex-col px-5 py-8 text-center">
      <div className="my-auto flex flex-col items-center">
        <div
          aria-hidden
          className="mb-4 flex h-16 w-16 items-center justify-center rounded-2xl bg-[#FFD300] text-3xl font-black text-black shadow-xl"
        >
          G
        </div>
        <h1 className="text-3xl font-black tracking-tight text-white">{title}</h1>
        <p className="mt-2 max-w-xl text-sm leading-relaxed text-zinc-300" aria-live="polite">
          {instruction}
        </p>
        <ol className="mt-6 grid w-full max-w-sm gap-3 text-left @min-[38rem]:max-w-3xl @min-[38rem]:grid-cols-3">
          {steps.map(([name, text, topic], i) => (
            <li key={topic} className="rounded-xl border border-zinc-800 bg-[#181818] p-4">
              <h2 className="text-sm font-bold text-[#FFD300]">
                {i + 1}. {name} <Info topic={topic} />
              </h2>
              <p className="mt-1.5 text-xs leading-relaxed text-zinc-300">{text}</p>
            </li>
          ))}
        </ol>
      </div>
    </div>
  );
}
