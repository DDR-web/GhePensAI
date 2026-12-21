import { useEffect, useState } from 'react';
import { AlertTriangle, Trash2, RefreshCw } from 'lucide-react';
import { apiJson } from '../lib/api';
import './storage.css';

const warnings = {
  Temporanei:
    'Studio ricreerà le conversioni audio quando serviranno. La prossima apertura potrebbe richiedere più tempo.',
  Tracce:
    'Le tracce eliminate non saranno più disponibili nei progetti indicati. Per riavere il basso o un altro strumento dovrai separare di nuovo il brano originale nel Mixer. Per voce e accompagnamento dovrai ripetere l’analisi nel Canzoniere.',
  Montaggi: 'Perderai tagli, modifiche e copie audio locali del montaggio.',
  Mixer:
    'Perderai la sessione, le regolazioni, gli effetti e le copie audio private. Le tracce separate restano in Tracce finché non le selezioni.',
  Canzoniere:
    'Perderai testo, accordi, correzioni e copie audio private. Per ricrearli dovrai analizzare di nuovo il brano.',
  Spartiti:
    'Perderai spartito, TAB, modifiche e copie audio del progetto. Per recuperarli dovrai ripetere la trascrizione o l’importazione.',
};
type Kind = keyof typeof warnings;
type Item = { id: string; kind: Kind; title: string; size: number; modified: number; used_by: string[] };
type Inventory = { items: Item[]; incomplete: boolean };

function size(n: number) {
  const unit = n >= 1e9 ? 1e9 : n >= 1e6 ? 1e6 : n >= 1e3 ? 1e3 : 1;
  return (
    (n / unit).toLocaleString('it-IT', { maximumFractionDigits: 1 }) +
    ' ' +
    (unit === 1e9 ? 'GB' : unit === 1e6 ? 'MB' : unit === 1e3 ? 'KB' : 'B')
  );
}
const total = (rows: Item[]) => size(rows.reduce((sum, row) => sum + row.size, 0));

export function Storage() {
  const [data, setData] = useState<Inventory>({ items: [], incomplete: false });
  const [selected, setSelected] = useState<string[]>([]);
  const [review, setReview] = useState(false);
  const [confirmed, setConfirmed] = useState(false);
  const [busy, setBusy] = useState(true);
  const [error, setError] = useState('');
  const [message, setMessage] = useState('');
  const [query, setQuery] = useState('');
  const [filter, setFilter] = useState('Tutti');
  async function load() {
    setBusy(true);
    setError('');
    setSelected([]);
    setReview(false);
    try {
      setData(await apiJson<Inventory>('/api/storage', { cache: 'no-store' }));
    } catch {
      setError('Impossibile leggere la cache. Riprova.');
    } finally {
      setBusy(false);
    }
  }
  useEffect(() => {
    void load();
  }, []);
  const chosen = data.items.filter((i) => selected.includes(i.id));
  const refresh = chosen.some((i) => i.kind !== 'Temporanei');
  const visible = review
    ? chosen
    : data.items.filter(
        (i) =>
          (filter === 'Tutti' || filter === i.kind) &&
          [i.title, ...i.used_by].join(' ').toLowerCase().includes(query.trim().toLowerCase()),
      );
  const groups = (Object.keys(warnings) as Kind[])
    .map((kind) => ({
      kind,
      rows: visible.filter((i) => i.kind === kind).sort((a, b) => a.modified - b.modified),
    }))
    .filter((g) => g.rows.length);
  async function remove() {
    if (!review || !confirmed || busy || !chosen.length) return;
    setBusy(true);
    setError('');
    try {
      await apiJson('/api/storage/delete', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ ids: selected, confirm: true }),
      });
      if (refresh) {
        window.location.reload();
        return;
      }
      setMessage('Temporanei eliminati · ' + total(chosen));
      await load();
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Eliminazione non riuscita');
      setBusy(false);
      setReview(false);
    }
  }
  return (
    <section className="storage">
      {review ? (
        <div className="storage-alert">
          <strong>
            <AlertTriangle size={18} /> Eliminare definitivamente?
          </strong>
          <p>
            Non potrai annullare questa operazione. I file originali esterni, le esportazioni e i modelli AI
            restano sul disco.
          </p>
          {refresh && <p>Studio ricaricherà la pagina. Salva prima le modifiche aperte.</p>}
        </div>
      ) : (
        <>
          <div className="storage-total">
            <div>
              <strong>{total(data.items)}</strong> gestibili in cache e progetti
            </div>
            <button
              disabled={busy}
              onClick={() => {
                setMessage('');
                void load();
              }}
              aria-label="Aggiorna elenco"
            >
              <RefreshCw size={17} />
            </button>
          </div>
          <p>Dal meno recente per ultima modifica. Modelli AI ed esportazioni sono esclusi.</p>
          <div className="storage-search">
            <input
              type="search"
              aria-label="Cerca brano o progetto"
              placeholder="Cerca brano o progetto"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
            <select aria-label="Categoria" value={filter} onChange={(e) => setFilter(e.target.value)}>
              {['Tutti', ...Object.keys(warnings)].map((k) => (
                <option key={k}>{k}</option>
              ))}
            </select>
          </div>
          {data.incomplete && (
            <p>Alcuni progetti non sono leggibili. Per sicurezza temporanei e tracce sono nascosti.</p>
          )}
        </>
      )}
      {error && <p role="alert">{error}</p>}
      {message && !review && <p role="status">{message}</p>}
      <div key={String(review)} className="storage-list">
        {!groups.length && <p>{busy ? 'Lettura in corso…' : 'Nessun elemento trovato.'}</p>}
        {groups.map(({ kind, rows }) => (
          <div key={kind}>
            <h3>
              {kind} · {rows.length} · {total(rows)}
              {!review && kind === 'Temporanei' && (
                <button onClick={() => setSelected([...new Set([...selected, ...rows.map((i) => i.id)])])}>
                  Seleziona visibili
                </button>
              )}
            </h3>
            {review && <p>{warnings[kind]}</p>}
            {rows.map((i) => (
              <label key={i.id}>
                {!review && (
                  <input
                    type="checkbox"
                    checked={selected.includes(i.id)}
                    onChange={(e) =>
                      setSelected(
                        e.target.checked ? [...selected, i.id] : selected.filter((id) => id !== i.id),
                      )
                    }
                  />
                )}
                <span>
                  {i.title}
                  <small>
                    {new Date(i.modified * 1000).toLocaleDateString('it-IT')}{' '}
                    {i.used_by.length
                      ? ' · In uso in ' + i.used_by.join(', ')
                      : i.kind === 'Tracce'
                        ? ' · Nessun progetto collegato'
                        : ''}
                  </small>
                </span>
                <b>{size(i.size)}</b>
              </label>
            ))}
          </div>
        ))}
      </div>
      {review && (
        <label className="storage-confirm">
          <input type="checkbox" checked={confirmed} onChange={(e) => setConfirmed(e.target.checked)} />
          Ho verificato la selezione e voglio eliminare questi elementi.
        </label>
      )}
      <footer>
        <span>
          {chosen.length} selezionati · {total(chosen)}
        </span>
        {chosen.length > 0 && (
          <button disabled={busy} onClick={() => (review ? setReview(false) : setSelected([]))}>
            {review ? 'Annulla' : 'Deseleziona'}
          </button>
        )}
        <button
          className="storage-action"
          disabled={!chosen.length || busy || (review && !confirmed)}
          onClick={() => {
            if (review) void remove();
            else {
              setConfirmed(false);
              setReview(true);
              setMessage('');
            }
          }}
        >
          <Trash2 size={16} />
          {review ? 'Elimina definitivamente' : 'Rivedi selezione'}
        </button>
      </footer>
    </section>
  );
}
