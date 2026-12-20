import { useEffect, useState } from 'react';
import { api } from '../lib/api';
import type { ModelItem } from '../types';

export function ModelNotice({
  operation,
  tier,
  dereverb = false,
  asr = 'whisper',
  neural = true,
}: {
  operation: 'mixer' | 'songbook' | 'mix' | 'dereverb' | 'rhythm';
  tier: string;
  dereverb?: boolean;
  asr?: string;
  neural?: boolean;
}) {
  const [models, setModels] = useState<ModelItem[] | null>(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    let live = true;
    const refresh = () =>
      api
        .modelPlan(operation, tier, dereverb, asr, neural)
        .then((data) => {
          if (live) {
            setModels(data.models);
            setFailed(false);
          }
        })
        .catch(() => {
          if (live) setFailed(true);
        });
    setModels(null);
    refresh();
    window.addEventListener('models-changed', refresh);
    return () => {
      live = false;
      window.removeEventListener('models-changed', refresh);
    };
  }, [operation, tier, dereverb, asr, neural]);

  const missing = models?.filter((m) => !m.downloaded) ?? [];
  return (
    <div className="mt-2 text-xs leading-relaxed text-zinc-400" role="status">
      {failed ? (
        'Cache non verificata. Potrebbe servire un download.'
      ) : !models ? (
        'Verifica modelli locali…'
      ) : missing.length ? (
        <span className="text-amber-300">
          Download al primo utilizzo · circa {missing.reduce((n, m) => n + m.size_mb_approx, 0)} MB
          <br />
          {missing.map((m) => m.display_name).join(' · ')}
        </span>
      ) : (
        <span className="text-emerald-400">Modelli disponibili in locale</span>
      )}
    </div>
  );
}
