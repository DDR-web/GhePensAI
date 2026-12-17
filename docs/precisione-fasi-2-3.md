# Precisione del Canzoniere e dello spartito di basso

## Confronto sulla v0.6.5-beta

Il confronto usa una copia iniziale del codice e dello stesso bundle e una copia aggiornata. Le prove sono isolate dai progetti dell’utente. Per ripetere i test mirati usare `python -m pytest tests/test_precision.py tests/test_scores.py::test_unusable_neural_beats_retry_locally`.

| Prova | Prima | Dopo |
| --- | --- | --- |
| Secondo passaggio di aggancio sui 27 accordi di un progetto salvato | 25 confini su 26 con sovrapposizione oltre 1 ms | 0 su 26, sempre 27 accordi |
| «cantare» da 0 a 3 s, Fmaj7 e C con cambio a 1,1 s | Colonne 0 e 8, partendo da zero | 0 e 3, inizio di «ta» |
| Trasposizione con accordi alle colonne 0 e 2 | Il secondo finiva a 5 | Resta a 2. Le etichette sovrapposte occupano righe distinte |
| Eliminare Am, cambiare F in G7 e spostarlo alla colonna 22 | Al riallineamento tornavano Am e F | Dopo due riallineamenti resta G7 a 22 |
| Pulsazione da 0,5 s con battito aggiunto a 1,05 s | Griglia scartata | Recuperati i battiti a 120 BPM. Se la griglia neurale resta inutilizzabile, secondo tentativo con librosa |
| Riproduzione in Chromium a 1,96 s, nota scritta a 2,00 s | Nessuna cella attiva | Seconda battuta attiva. Una legatura da 3,5 a 4,7 s passa correttamente alla terza |
| La di 300 ms seguito da Si♭ di 80 ms senza secondo attacco rilevato | Una sola nota | Due se la seconda altezza è stabile e il livello si mantiene. Una se il livello decade nettamente |

Il corpus sintetico di basso con seme 64 conserva 127 corrispondenze su 127 in entrambe le versioni, con altezza corretta e attacco entro 50 ms. Il test di legato verifica la decisione del filtro dopo il riconoscimento del pitch. Non dimostra che pYIN identifichi sempre le due altezze. Il confronto sugli accordi usa gli eventi già estratti e non misura la correttezza armonica su audio annotato.

Le posizioni sillabiche sono stime ortografiche per italiano e preset lombardo. Le altre lingue conservano il metodo proporzionale. Le nuove modifiche sono salvate con i tempi degli eventi. In caso di riferimento ambiguo il riallineamento si interrompe prima di salvare. I file precedenti non contengono la cronologia necessaria a distinguere ogni modifica manuale dalle scelte automatiche. Le analisi già salvate non vengono riscritte in blocco.

## Diagnosi iniziale e criteri di verifica

Le sezioni seguenti documentano lo stato prima degli interventi e le motivazioni delle prove.

## Fase 2 · Canzoniere AI

### 1. Un solo istante per il cambio di accordo

In `ghepensai/chord_detector/neural_btc.py`, il metodo `_snap_to_beats` sposta l’inizio di un accordo e conserva la fine del precedente. Nella prova con Fa maggiore settima da 0 a 1,08 s e Do da 1,08 a 2 s, un battito a 1 s e una tolleranza di 140 ms, il Do viene anticipato a 1 s. Per 80 ms risultano attivi entrambi. Nel progetto locale esaminato, 25 passaggi su 26 presentavano sovrapposizioni superiori a 1 ms, fino a circa 89 ms. È un riscontro su un solo progetto, senza riferimento musicale. Il player in `SongbookCanvas.tsx` amplia inoltre ciascun intervallo di 80 ms per lato.

**Intervento proposto.** Per due accordi contigui, calcolare una volta il confine e usarlo per entrambi. Conservare le vere pause e impedire che due cambi molto rapidi finiscano sullo stesso battito. Nel player evidenziare un solo accordo alla volta. Verificare anticipi, ritardi, pause, accordi brevi e durata totale.

### 2. Conservare la posizione nel testo quando gli accordi sono vicini

In `ghepensai/aggregator/aligner.py`, `_chord_to_char_position` stima la posizione dentro la parola in proporzione alle lettere e al tempo trascorso. Una vocale lunga può occupare quasi tutta la parola cantata. In più, `_deduplicate_rich_items` sposta gli accordi per lasciare spazio alle etichette. Nella prova con Fmaj7 e C, alle colonne 0 e 2, la seconda posizione memorizzata diventa 8.

**Intervento proposto.** Separare l’ancoraggio musicale dalla spaziatura grafica. Allargare il testo o disporre gli accordi su due livelli quando si sovrappongono. Provare una suddivisione in sillabe per le lingue supportate e confrontarla con la stima attuale usando parole annotate, vocali tenute e due cambi nella stessa parola. Verificare che cambiare notazione o trasporre non sposti l’ancoraggio.

### 3. Mantenere le correzioni quando si riallinea il testo

In `ghepensai/server/app.py`, `patch_project_chord` aggiorna il foglio, mentre `_rebuild_sheet_with_transcript` lo ricrea dagli accordi rilevati e usa la tolleranza predefinita. Il nuovo testo può quindi far perdere correzioni o modificare la posizione dei cambi.

**Intervento proposto.** Salvare la tolleranza e le modifiche con un riferimento stabile all’evento originale. Riapplicare le correzioni riconoscibili e segnalare quelle ambigue. Verificare modifica, spostamento ed eliminazione, poi riallineamento e riapertura del progetto.

## Fase 3 · Spartito e TAB del basso

### 1. Recuperare una griglia con un singolo battito anomalo

In `ghepensai/notation/rhythm.py`, `_grid` rifiuta l’intera griglia se due battiti sono distanti meno di 100 ms. Su quattro secondi a 120 BPM, con un battito ogni 0,5 s, aggiungere un solo evento a 1,05 s dopo quello a 1 s rende indisponibili battute, pentagramma e MusicXML. Questo caso sintetico non dimostra la causa delle trascrizioni precedenti senza ritmo.

**Intervento proposto.** Confrontare i due battiti con i vicini e gli accenti di battuta. Rimuovere solo il doppione sostenuto da evidenze sufficienti. Se il dubbio resta, riprovare con librosa e indicare il metodo effettivo. Verificare anche silenzio, tempo variabile e accenti mancanti. Evitare di inventare battute per un brano privo di pulsazione.

### 2. Mostrare la nota giusta al cambio di pagina

Una nota che inizia a 1,96 s può essere scritta sulla battuta che comincia a 2 s. In `ScoreWorkspace.tsx` il player sceglie la nota dal tempo registrato, ma la pagina dal tempo della battuta. Per 40 ms la nota può già suonare ed essere ancora fuori pagina.

**Intervento proposto.** Usare l’identificativo della nota per individuare la prima cella da evidenziare. Durante una legatura seguire la porzione corrente. Verificare salto alla nota, velocità al 50%, pausa, ultima battuta e cambio di riga senza modificare il WAV o il MIDI.

### 3. Distinguere le code dalle note legate

In `ghepensai/notation/bass.py`, `clean_tails` può fondere una nota adiacente breve senza un attacco evidente. Nella prova con La di 300 ms e Si♭ di 80 ms, intensità 80 e 60, senza secondo attacco rilevato, resta un solo La di 380 ms. È utile se il Si♭ è una deriva di intonazione, ma può cancellare un abbellimento voluto.

**Intervento proposto.** Prima di fondere, verificare la stabilità della seconda altezza e la forma del decadimento. Confrontare per coppie code spurie e veri legati. Misurare separatamente note aggiunte, note perse, errori di ottava e scarto degli attacchi, includendo sedicesimi a 120 e 180 BPM.

## Ordine consigliato per la verifica musicale

Partire dai confini degli accordi e dal recupero della griglia. Sono difetti riproducibili anche senza addestrare modelli. Confrontare poi le correzioni sui medesimi estratti annotati, mantenendo distinti i risultati su traccia isolata e brano intero. Un minor numero di eventi, da solo, non dimostra un miglioramento.

## Verifica su basso reale con parte scritta

Per *Dock of the Bay* ho confrontato la TAB e il MusicXML originali con una lettura manuale del PDF fornito dal musicista. Ho espanso le ripetizioni, compresi due giri di coda, e allineato la prima battuta musicale a 1,18 s. Il confronto copre 68 battute complete, escludendo la ripresa in dissolvenza a 159 s. Il riferimento musicale è stato usato per valutare le modifiche. Il rilevatore usa solo l'audio.

| Misura sulle stesse battute | Prima | Dopo |
| --- | ---: | ---: |
| Attacchi rilevati | 290 | 280 |
| Altezza e posizione esatta nella battuta su 284 attacchi scritti | 177 | 239 |
| Attacchi fuori estensione standard | 16 | 0 |
| Pause di sedicesimo | 113 | 8 |

La metrica confronta le coppie di indice temporale quantizzato nella battuta e altezza MIDI reale. Le continuazioni legate sono escluse. Le durate richiedono un controllo separato. Tutte le quattro battute introduttive corrispondono anche per le durate. Diverse differenze restano nelle chiuse di A, nei Mi della sezione B e nel ponte. Lo stem può contenere variazioni esecutive e perdite dovute alla separazione. Un singolo brano usato per la messa a punto non misura l'accuratezza su altri brani.

La correzione di ottava richiede picchi armonici distinti e conferma della periodicità. L'inviluppo aiuta a recuperare gli attacchi che precedono la stabilizzazione dell'altezza. Nelle frasi prevalentemente in ottavi la quantizzazione delle durate riduce le pause spurie senza modificare i tempi MIDI. Il ricalcolo usa il mix per il ritmo quando disponibile. Le copie precedenti restano invariate.

I test in `tests/test_bass_alignment.py` riproducono i casi limite senza dipendere dai file privati. Il benchmark sintetico con seme 64 mantiene 127 corrispondenze su 127.

## Riattacchi, slide e registrazioni fuori intonazione

La stima globale di intonazione usa la media circolare delle frazioni di semitono. Richiede almeno tre altezze ben rappresentate, tre secondi di frame affidabili e stime concordi nelle due metà dei frame selezionati. Vicino al mezzo semitono la direzione della correzione è ambigua e la stima viene scartata. L'audio resta invariato.

Il controllo dei riattacchi confronta volume e fasi relative delle armoniche ai lati di un minimo di energia. Una variazione di volume da sola non basta a spezzare la nota. Durante uno slide si controlla se il pitch attraversa senza stabilizzarsi una posizione intermedia. Le battute ripetute con gli stessi intervalli, anche se trasposte, contribuiscono a scegliere la durata scritta in caso di arrotondamento incerto. Non aggiungono attacchi. Le durate del MIDI restano quelle rilevate.

### Prove riproducibili

Usare `python -m ghepensai.notation.benchmark pyin --articulations --seed 10` e ripetere con `--seed 220`. Ogni esecuzione genera 32 frasi di 20 note variando altezze, spaziatura, fase, dinamica, scarto di intonazione e sovrapposizione delle code. Il secondo gruppo è stato valutato a modifiche concluse. Le corrispondenze richiedono altezza corretta e attacco entro 50 ms, con abbinamento uno a uno.

| Gruppo | Corrispondenze prima | Dopo | F1 prima | Dopo |
| --- | ---: | ---: | ---: | ---: |
| Seme 10, 640 note | 498 | 597 | 85,5% | 94,8% |
| Seme 220, 640 note | 533 | 597 | 88,8% | 95,0% |
| Corpus sintetico iniziale, 127 note | 127 | 127 | 100% | 100% |

Nel secondo gruppo, sui soli riattacchi morbidi le corrispondenze passano da 213 a 277 su 320. Il resto delle note rimane a 320 su 320. Il controllo su quattro ulteriori stem reali locali ha consentito di osservare differenze di segmentazione e intonazione. Senza annotazioni indipendenti non si può attribuire loro un punteggio di accuratezza.

### Confronto con il manoscritto

Stesse 68 battute e stessa griglia del confronto precedente. Qui la verifica più severa richiede anche la durata totale esatta, sommando le continuazioni legate. La sezione B comprende le battute 13–20, 29–36 e 53–60. Il ponte comprende le battute 37–44.

| Passaggio | Attacchi rilevati prima → dopo | Altezza e attacco prima → dopo | Anche durata prima → dopo |
| --- | ---: | ---: | ---: |
| B, 81 attacchi scritti | 72 → 69 | 69 → 69 | 47 → 54 |
| Ponte, 29 attacchi scritti | 30 → 29 | 19 → 20 | 14 → 14 |
| Totale, 284 attacchi scritti | 280 → 275 | 239 → 240 | 191 → 202 |

Nella B i 12 Mi ripetuti senza un riattacco distinguibile nella registrazione rimangono assenti. Nel ponte, la discesa continua in battuta 44 ora mantiene il Re iniziale. Rimangono differenze rispetto alla parte scritta, fra cui la salita delle battute 38 e 40, dove lo stem e il mix contengono Mi e Fa al posto di Re e Mi. Il programma non usa il manoscritto né l'identità del brano.
