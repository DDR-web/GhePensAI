import { ShieldCheck } from 'lucide-react';
import type { StudioTab } from '../types';
import { Info } from './Info';
import { modules } from './Studio';

export function Heading({ id }: { id: StudioTab }) {
  const m = modules.find((m) => m.id === id)!;
  return (
    <div className="page-title">
      <div>
        <h1>
          {m.label} <Info topic={id} />
        </h1>
        <p>{m.description}</p>
      </div>
      <span>
        <ShieldCheck size={16} /> Audio in locale
      </span>
    </div>
  );
}
