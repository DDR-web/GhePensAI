import { useEffect, useId, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { Info as Icon } from 'lucide-react';

export const tips = {
  studio: [
    'GhePensAI Studio',
    'Una prova registrata con la band può diventare una base per esercitarti, un canzoniere sincronizzato o uno spartito per basso. Puoi usare i quattro moduli anche separatamente.',
    'L’audio resta sul tuo computer. La connessione serve per scaricare modelli, cercare aggiornamenti o recuperare testi online su richiesta.',
  ],
  montage: [
    'Taglia & Monta',
    'Trascina sulla forma d’onda per selezionare. Con Dividi crei brani da riordinare o esportare in uno ZIP. I silenzi vanno confermati manualmente.',
    'La tonalità in semitoni modifica l’audio anche per Mixer e Spartiti. Velocità e loop valgono solo per l’ascolto. Le modifiche si salvano in locale, gli originali restano intatti.',
  ],
  songbook: [
    'Canzoniere AI',
    'La voce isolata serve a trascrivere le parole e a stimare quando vengono cantate. Il programma analizza ritmo e accordi della base e li allinea al testo.',
    'Correggi strofe e ritornelli, scegli i diagrammi per chitarra o piano ed esporta in PDF, Markdown o ChordPro. Con Scaletta PDF puoi riunire più brani.',
  ],
  scores: [
    'Spartiti & Tab · Basso',
    'Parti dal brano intero, da un basso isolato senza effetti o dal Mixer. Il programma riconosce le note e le allinea al ritmo.',
    'Leggi pentagramma e tablatura in Standard, Drop D o Mi♭. Esporta in testo, MIDI, MusicXML o Guitar Pro 5.1.',
  ],
  separation: [
    'Separazione in sei tracce',
    'BS-RoFormer SW è il modello ad alta precisione del profilo STUDIO. Separa le sei tracce del Mixer e isola il basso per lo spartito.',
    'HTDemucs 6s è l’alternativa più leggera del profilo PORTABLE, utile anche senza una scheda video potente.',
  ],
  staff: [
    'Pentagramma e MusicXML',
    'Il pentagramma indica quale nota suonare e la TAB suggerisce dove prenderla. Clicca la nota per ascoltarla. Per stamparla, apri il file MusicXML in MuseScore.',
    'Il basso suona un’ottava sotto la parte scritta. MusicXML indica questa trasposizione e usa un unico tempo, la mediana dei BPM rilevati.',
  ],
  handoff: [
    'Continua in un’altra fase',
    'Invia il mix al Canzoniere per ottenere testo e accordi. Trascrivi basso apre lo Step 3 con la sessione selezionata.',
    'Il Canzoniere riceve il mix elaborato. Lo Step 3 usa lo stem di basso senza effetti, anche se il canale è silenziato.',
  ],
  listen: [
    'Confronto A/B',
    'Alterna registrazione originale e mix per valutare le modifiche allo stesso punto del brano.',
    'Il confronto cambia la sorgente di ascolto. Le regolazioni dei canali restano memorizzate nella sessione.',
  ],
  stems: [
    'Voce e accompagnamento',
    'Mel-Band RoFormer separa la voce dagli strumenti per creare il Canzoniere nel profilo STUDIO.',
    'Kim_Vocal_2.onnx fa lo stesso lavoro nel profilo PORTABLE, anche senza una scheda video dedicata.',
  ],
  diagrams: [
    'Diagrammi',
    'Scegli chitarra o piano per vedere come suonare gli accordi del brano.',
    'Il diagramma parte dal nome dell’accordo e mostra una posizione possibile. La registrazione può usare le stesse note in un ordine diverso.',
  ],
  view: [
    'Lettura e testo',
    'A− e A+ regolano la dimensione, il sole e la luna cambiano il tema. Testo apre la correzione delle parole.',
    'Zoom e tema riguardano il foglio a schermo. Il riallineamento aggiorna invece la posizione del testo rispetto agli accordi.',
  ],
  alignment: [
    'Allineamento del testo',
    'Se hai già le parole, il programma cerca quando vengono cantate. Inserisci anche i ritornelli ripetuti.',
    'Per le lingue supportate, il modello confronta il testo con la voce isolata e stima inizio e fine di ogni parola. Un verso mancante può spostare quelli successivi.',
  ],
  tier: [
    'Profilo AI',
    'Per scegliere il modello attiva le impostazioni avanzate. Scegli PORTABLE per ridurre l’uso di memoria. Puoi provare STUDIO su un portatile, ma l’analisi può richiedere più tempo.',
    'Auto sceglie STUDIO su Apple MPS o con almeno 7,5 GiB di memoria video ROCm o CUDA. Con NVIDIA da 4 GB puoi scegliere STUDIO manualmente. Su CUDA sotto 6 GiB Qwen3-ASR usa sempre 0.6B. Il rilevamento delle note del basso usa la CPU in entrambi i casi.',
  ],
  models: [
    'Modelli locali',
    'Prima di andare offline scarica i modelli delle funzioni che userai. Se ne rimuovi uno, potrai scaricarlo di nuovo.',
    'Le fasi possono riusare lo stesso modello salvato sul disco. I MB indicano lo spazio dei file. Durante il calcolo servono anche memoria di sistema e, se usata, memoria video.',
  ],
  update: [
    'Aggiornamenti',
    'Controlla su GitHub se esiste una versione più recente. Senza connessione puoi continuare a lavorare.',
    'L’aggiornamento usa Git in modalità fast-forward. Eventuali modifiche locali possono impedirlo.',
  ],
  progress: [
    'Elaborazione',
    'Se premi Annulla durante un download o una separazione, attendi la conferma. L’operazione in corso può richiedere ancora tempo.',
    'La barra principale segue le fasi del lavoro. Quella di download conta i dati ricevuti. Il programma controlla le richieste di arresto tra una fase e l’altra e durante l’analisi delle note.',
  ],
  mixer: [
    'Mixer',
    'Carica una registrazione per separare voce, batteria, basso, chitarra, piano e altri suoni. Regola i volumi, attenua il rumore nelle pause e riduci il riverbero della stanza.',
    'Silenzia il tuo strumento per esercitarti. Esporta la base Minus-One, il mix completo o le singole tracce in WAV, FLAC o MP3. Puoi riunire le tracce in uno ZIP.',
  ],
  preset: [
    'Preset',
    'Scegli un punto di partenza e poi regola i singoli canali. Flat parte senza correzioni di carattere.',
    'Il preset imposta più controlli di mix insieme. Cambiarlo su tracce già separate evita di ripetere la separazione.',
  ],
  channel: [
    'Canali',
    'M silenzia, S isola. Il cursore verticale cambia il volume e L/R sposta il suono tra le casse.',
    'Il guadagno è in dB. A 0 dB il livello resta invariato. Il panorama distribuisce la traccia nel campo stereo. Il volume di ascolto regola solo le casse o le cuffie.',
  ],
  warmth: [
    'Corpo e calore',
    'Aumenta se lo strumento sembra sottile. Riduci se il mix diventa confuso.',
    'I filtri modificano le frequenze basse e alte. Su alcuni canali si aggiunge saturazione armonica.',
  ],
  punch: [
    'Spinta e presenza',
    'Aiuta uno strumento a emergere. Troppa spinta può appiattire gli accenti.',
    'Combina equalizzazione mirata e compressione dinamica. Il compressore riduce la differenza tra picchi e suoni più deboli.',
  ],
  space: [
    'Spazio e ambiente',
    'Stanza dà un ambiente corto, Sala più ampio, Chiesa una coda lunga. Prova con poco effetto.',
    'Il riverbero aggiunge riflessioni al segnale diretto. La quantità regola quanto segnale riverberato entra nel mix.',
  ],
  gate: [
    'Noise gate',
    'Abbassa il rumore nei silenzi. Se spariscono le code delle note, abbassa la soglia.',
    'Il gate attenua il segnale sotto la soglia in dB. Una soglia più vicina a zero interviene anche su suoni più forti.',
  ],
  dry: [
    'Rimbombo',
    'Riduce il suono della stanza. Confronta il risultato con la traccia originale prima di esportare.',
    'STUDIO può usare Mel-Band RoFormer per stimare il suono diretto. Il trattamento DSP usa filtri e gate. La percentuale di eco è una stima.',
  ],
  mixExport: [
    'Esportazione audio',
    'Mix unisce gli strumenti. Minus-One ne esclude uno per esercitarti. ZIP raccoglie le tracce.',
    'LUFS misura il volume percepito. La normalizzazione punta al livello indicato limitando i picchi. WAV e FLAC conservano i campioni, MP3 riduce la dimensione con perdita.',
  ],
  language: [
    'Lingua del cantato',
    'Se conosci la lingua, selezionala. Per un brano in milanese prova il profilo italiano/milanese con il glossario di Whisper.',
    'Con Auto il modello prova a riconoscere la lingua dalla voce. Il profilo milanese usa il riconoscimento italiano con suggerimenti di vocabolario.',
  ],
  asr: [
    'Trascrizione del cantato',
    'Whisper large-v3-turbo è il motore predefinito. Riconosce le parole e ne stima inizio e fine su NVIDIA (CUDA), AMD compatibili (CTranslate2 per ROCm) e Apple Silicon (MLX). Senza accelerazione disponibile usa la CPU.',
    'STUDIO e PORTABLE usano entrambi Whisper. Puoi cambiare il motore nelle impostazioni avanzate.',
  ],
  glossary: [
    'Glossario di Whisper',
    'Scrivi nomi o parole locali separati da virgole, per esempio «Madunina, minga».',
    'Whisper legge queste parole come suggerimenti prima di ascoltare la voce. Può scegliere una grafia diversa se il suono è ambiguo.',
  ],
  snap: [
    'Aggancio al ritmo',
    'Se un accordo suonato in anticipo finisce sul battito, riduci il valore. Aumentalo se i cambi sono appena fuori tempo.',
    'Con 100 ms un cambio a 80 ms dal battito può essere spostato sul battito. Il riconoscitore BTC dà più peso al primo movimento della battuta e lì ammette fino a 125 ms.',
  ],
  lyrics: [
    'Testo e tempi',
    'Incolla le parole nell’ordine cantato, ripetizioni comprese. La ricerca facoltativa su LRCLIB richiede Internet.',
    'Il programma confronta i tempi degli accordi con quelli delle parole. In italiano stima gli inizi delle sillabe dalle vocali e dalle consonanti e divide tra loro la durata della parola. Le sillabe cantate a lungo possono richiedere correzioni.',
  ],
  chords: [
    'Scelta degli accordi',
    'Apri un accordo, ascolta il passaggio e scegli una proposta o scrivi la tua. In Re/Fa♯ il Fa♯ è la nota più bassa.',
    'Neural BTC riconosce gli accordi della base, come Do, Sol e La minore. Il programma li allinea ai battiti rilevati da Beat This!.',
  ],
  transpose: [
    'Tonalità e capotasto',
    'Usa + e − per alzare o abbassare gli accordi. Orig. ripristina la tonalità iniziale. La registrazione resta invariata.',
    'Un passo equivale a un semitono. Con il capotasto al secondo tasto, una posizione di Do suona come Re. Il foglio mostra le posizioni da usare per compensare lo spostamento.',
  ],
  scroll: [
    'Scorrimento',
    'Scegli Auto per seguire il verso durante l’ascolto oppure un numero per far scorrere il foglio a velocità costante.',
    'Auto cerca la riga che corrisponde al tempo del player. Le velocità numerate spostano il foglio a intervalli regolari anche se metti in pausa.',
  ],
  player: [
    'Ascolto',
    'Spazio o K avvia e mette in pausa, M silenzia. Le frecce orizzontali spostano di 5 secondi, quelle verticali regolano il volume.',
    'La velocità è un fattore di riproduzione. Al 50% la durata raddoppia. Il rallentamento può introdurre artefatti.',
  ],
  sheet: [
    'Esporta il canzoniere',
    'Usa PDF per stampare, Markdown per modificare il testo o ChordPro per leggerlo in un’app musicale.',
    'Il PDF viene impaginato quando lo richiedi. ChordPro inserisce l’accordo tra parentesi quadre nel punto del cambio, così resta accanto alla parola anche se cambia il carattere.',
  ],
  setlist: [
    'Setlist',
    'Seleziona i brani e ordinali come li suonerai dal vivo.',
    'Il compilatore genera su richiesta un unico PDF A4 con indice a partire dai progetti locali.',
  ],
  source: [
    'Sorgente del basso',
    'Per un brano con tutti gli strumenti scegli Brano intero. Se hai registrato solo il basso, scegli Basso isolato. Dal Mixer riapre una traccia già separata. Spartito → TAB legge PDF, foto e MusicXML senza modelli audio.',
    'Con il brano intero il ritmo viene dal mix e le note dalla traccia di basso. Dal Mixer si usa il basso prima degli effetti e, per il ritmo, il mix o la batteria se disponibili.',
  ],
  pitch: [
    'Note del basso',
    'pYIN analizza il segnale audio sul processore (CPU) per stimare l’altezza delle note del basso isolato.',
    'Funziona meglio con una nota alla volta. Se una nota sembra sbagliata, cliccala per riascoltare il passaggio.',
  ],
  confidence: [
    'Affidabilità della nota',
    'Una percentuale bassa indica un passaggio da riascoltare. Anche una nota con un valore alto può essere sbagliata.',
    'Il valore riassume i punteggi del rilevatore durante la nota. Misura quanto il suono è regolare. Non verifica l’ottava, la corda o il tasto scelti.',
  ],
  beat: [
    'Ritmo e battute',
    'Beat This! riconosce le pulsazioni e l’inizio delle battute. Può usare ROCm, CUDA o MPS.',
    'Per il basso, se disattivi Beat This! o il ritmo è incerto, la libreria librosa stima il tempo in 4/4.',
  ],
  tab: [
    'Come leggere la TAB',
    'Ogni riga è una corda. In alto trovi la più acuta. 0 indica la corda a vuoto, 3 il terzo tasto. Il punto interrogativo segnala una nota fuori estensione.',
    'La stessa nota può trovarsi su più corde. Il programma confronta le posizioni fino al ventesimo tasto e favorisce quelle che richiedono meno spostamenti. L’accordatura cambia le posizioni suggerite.',
  ],
  duration: [
    'Durate musicali',
    'Un quarto vale un battito. Nello stesso tempo puoi suonare due ottavi, quattro sedicesimi o tre ottavi in terzina. Il punto allunga la nota della metà.',
    'Per scrivere il ritmo, il programma avvicina inizio e fine delle note alle suddivisioni del battito. La legatura indica che il suono continua senza un nuovo attacco. L’audio conserva il tempo originale.',
  ],
  midi: [
    'MIDI',
    'Apri il MIDI in un programma musicale per modificare le note o ascoltarle con un altro suono.',
    'Ogni nota ha un’altezza, un’intensità e due tempi, inizio e fine. Il MIDI conserva i tempi rilevati prima dell’arrotondamento sul pentagramma. Per stampare lo spartito usa MusicXML.',
  ],
  saved: [
    'Trascrizioni locali',
    'Scegli una versione per riaprirla. «Ricalcola note e battute» crea una copia e lascia intatta la precedente.',
    'Il ricalcolo usa solo il basso salvato in WAV. Senza la batteria il ritmo stimato può cambiare. Se elimini una versione rimuovi anche la sua copia audio.',
  ],
} as const;

export function Info({ topic }: { topic: keyof typeof tips }) {
  const [heading, plain, detail] = tips[topic];
  const id = useId();
  const button = useRef<HTMLButtonElement>(null);
  const [position, setPosition] = useState<DOMRect | null>(null);
  const show = () => setPosition(button.current?.getBoundingClientRect() ?? null);
  const hide = () => setPosition(null);
  const open = !!position;
  useEffect(() => {
    if (!open) return;
    const escape = (e: KeyboardEvent) => {
      if (e.key === 'Escape') hide();
    };
    const outside = (e: PointerEvent) => {
      if (!button.current?.contains(e.target as Node)) hide();
    };
    window.addEventListener('keydown', escape);
    window.addEventListener('pointerdown', outside);
    window.addEventListener('resize', hide);
    window.addEventListener('scroll', hide, true);
    return () => {
      window.removeEventListener('keydown', escape);
      window.removeEventListener('pointerdown', outside);
      window.removeEventListener('resize', hide);
      window.removeEventListener('scroll', hide, true);
    };
  }, [open]);
  return (
    <>
      <button
        ref={button}
        type="button"
        aria-label={'Guida · ' + heading}
        aria-describedby={open ? id : undefined}
        className="mx-0.5 inline-flex h-5 w-5 shrink-0 items-center justify-center rounded-full align-middle text-zinc-400 hover:text-brand focus-visible:outline-2 focus-visible:outline-yellow-400"
        onMouseEnter={show}
        onMouseLeave={hide}
        onFocus={show}
        onBlur={hide}
        onClick={(e) => {
          e.preventDefault();
          e.stopPropagation();
          show();
        }}
      >
        <Icon size={14} />
      </button>
      {position &&
        createPortal(
          <div
            role="tooltip"
            id={id}
            style={{
              left: Math.max(8, Math.min(position.left - 16, window.innerWidth - 328)),
              ...(position.bottom + 225 > window.innerHeight
                ? { bottom: window.innerHeight - position.top + 6 }
                : { top: position.bottom + 6 }),
            }}
            className="pointer-events-none fixed z-[9999] w-80 max-w-[calc(100vw-16px)] rounded-xl border border-zinc-600 bg-raised p-4 text-left text-xs leading-relaxed text-zinc-100 shadow-2xl"
          >
            <strong className="block pb-1 text-sm text-brand">{heading}</strong>
            {plain}
            <div className="mt-2 border-t border-zinc-700 pt-2 text-zinc-300">{detail}</div>
          </div>,
          document.body,
        )}
    </>
  );
}
