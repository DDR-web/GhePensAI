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

## Verifica indipendente su 17 linee di basso reali

Fonte dei WAV e degli XML di riferimento [IDMT-SMT-Bass-Single-Track, Jakob Abeßer, Fraunhofer IDMT](https://zenodo.org/records/7544099). Il test usa tutte le registrazioni isolate, incluse le note morte e gli armonici. Non misura gli effetti della separazione dal mix. Il motore pYIN su CPU riceve i WAV interi, senza riallineamento o parametri per brano. Si confrontano i tempi eseguiti prima della quantizzazione.

Per ripetere la prova dalla radice del progetto, estrarre l’archivio in `cache/idmt7544099` con le sottocartelle `audio` e `annotation`. L’MD5 dello ZIP è `c85540c664e8b13badd86880bacf11fa`. Dopo il download la prova funziona offline.

```bash
.venv/bin/python -m ghepensai.notation.benchmark pyin --idmt cache/idmt7544099
```

Ogni criterio usa un abbinamento uno a uno di cardinalità massima. Per l’attacco si ammettono 50 ms di scarto. La colonna «Nota» richiede anche lo stesso pitch MIDI. «Fine» aggiunge una tolleranza sulla fine pari al maggiore fra 50 ms e il 20% della durata annotata. Gli F1 aggregati sono rispettivamente 86,8%, 81,5% e 63,4%.

Per la diagnosi si abbinano gli attacchi entro 50 ms minimizzando lo scarto temporale. «Ottave» conta differenze di 12 semitoni in valore assoluto. «Riattacchi» stima le divisioni spurie contando gli attacchi non abbinati interni a una nota annotata, a oltre 50 ms da entrambi i bordi, con la stessa altezza della nota annotata e della rilevazione precedente iniziata nella stessa nota (anticipo ammesso di 50 ms). È un sottoinsieme dei 157 attacchi in più. Altri 101 attacchi annotati non trovano corrispondenza.

| WAV | Riferimento | Rilevate | Attacco | Nota | Fine | Ottave | Riattacchi |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 001 | 44 | 54 | 43 | 42 | 35 | 0 | 0 |
| 002 | 48 | 52 | 47 | 47 | 46 | 0 | 3 |
| 003 | 70 | 72 | 66 | 57 | 49 | 7 | 3 |
| 004 | 56 | 62 | 47 | 47 | 24 | 0 | 3 |
| 005 | 66 | 65 | 59 | 55 | 51 | 0 | 0 |
| 006 | 44 | 45 | 43 | 40 | 37 | 0 | 0 |
| 007 | 56 | 47 | 39 | 36 | 22 | 1 | 0 |
| 008 | 68 | 73 | 63 | 63 | 54 | 0 | 0 |
| 009 | 40 | 51 | 38 | 36 | 26 | 1 | 5 |
| 010 | 68 | 88 | 62 | 62 | 48 | 0 | 3 |
| 011 | 60 | 66 | 57 | 57 | 49 | 0 | 3 |
| 012 | 60 | 67 | 56 | 56 | 33 | 0 | 1 |
| 013 | 56 | 54 | 42 | 42 | 34 | 0 | 0 |
| 014 | 52 | 53 | 52 | 52 | 45 | 0 | 1 |
| 015 | 52 | 56 | 50 | 50 | 34 | 0 | 5 |
| 016 | 52 | 33 | 29 | 26 | 13 | 1 | 0 |
| 017 | 56 | 66 | 54 | 27 | 19 | 7 | 0 |
| Totale | 948 | 1004 | 847 | 795 | 619 | 17 | 27 |

Il primo limite da indagare sono le durate. Su 795 note con attacco e altezza corretti, 176 non superano il criterio sulla fine. La traccia 004 ne perde 23 su 47. Per l’altezza, nella 017 tutti i 32 armonici (HA) hanno un attacco abbinato ma solo 7 concordano con il pitch annotato. Sei differiscono di un’ottava e 19 di altri intervalli. Prima di intervenire sul rilevatore conviene verificare la relazione tra pitch annotato e frequenza suonata sugli armonici. La 016 in slap presenta invece 23 attacchi mancanti su 52. Queste osservazioni servono a progettare prove generali su nuove registrazioni.

### Durate e falsi riattacchi nelle code

La tabella precedente riporta la misura iniziale. Il nuovo controllo riunisce due segmenti contigui di pari altezza se il secondo dura 60–160 ms e il primo almeno 80 ms. Verifica il decadimento del volume e la correlazione della forma d’onda con sé stessa a distanza di un periodo nella finestra di 60 ms attorno al confine. Conserva il secondo attacco se cresce la velocity o se la confidenza aumenta raggiungendo almeno 0,8. Non riempie le pause. Il controllo precede la quantizzazione e non usa gli identificativi delle tracce.

| Misura sui 17 WAV | Prima | Dopo |
| --- | ---: | ---: |
| Note rilevate | 1.004 | 981 |
| Attacchi abbinati | 847 | 846 |
| Attacco e altezza corretti | 795 | 795 |
| Anche fine corretta | 619 | 629 |
| F1 attacchi | 86,8% | 87,7% |
| F1 attacco e altezza | 81,5% | 82,4% |
| F1 inclusa la fine | 63,4% | 65,2% |
| Errori di ottava | 17 | 17 |
| Falsi riattacchi stimati | 27 | 10 |

Le corrispondenze complete aumentano in sette tracce, calano da 24 a 23 nella 004 e restano invariate nelle altre nove. Nella 009 si perde un abbinamento solo temporale. Il guadagno di F1 deriva sia dalle dieci corrispondenze complete in più sia dal minor numero di eventi in eccesso. Il corpus è stato usato per valutare le modifiche durante lo sviluppo, quindi serviranno ulteriori registrazioni per stimare la generalizzazione.

Sul sintetico con seme 64 restano 127 corrispondenze complete su 127. Sulle articolazioni con seme 220 restano 597 corrispondenze per attacco e altezza e 574 includendo la fine, su 640 note.

### Pause, armonici e slap

Il confronto parte dalla versione con il controllo delle code. Il rilevatore cerca uno smorzamento netto seguito da un livello basso persistente. Per gli armonici confronta gli spettri prima e dopo l’attacco, verificando che la fondamentale attribuita dal tracker sia debole. Per recuperare un pizzicato saltato cerca almeno tre parziali coerenti dopo il transiente ed esclude il rumore a banda larga. Le decisioni dipendono solo dal segnale. Gli XML servono esclusivamente per il confronto.

Lo stesso comando con `--idmt` ora misura anche le pause interne di almeno 80 ms, escludendo silenzi iniziali e finali. L’abbinamento è uno a uno, con le stesse tolleranze temporali usate per le note. Una nota mancante può quindi alterare anche la misura delle pause. Il conteggio per tecnica indica quante note annotate hanno attacco e pitch corretti. Non misura la classificazione della tecnica esecutiva.

| Misura sui 17 WAV | Prima | Dopo |
| --- | ---: | ---: |
| Pause rilevate | 329 | 322 |
| Pause abbinate su 277 | 142 | 163 |
| F1 pause | 46,9% | 54,4% |
| Armonici (HA) su 32 | 7 | 28 |
| Slap con pollice (ST) su 114 | 82 | 91 |
| Slap con pizzicato (SP) su 50 | 22 | 43 |
| Attacchi slap entro 50 ms, qualsiasi pitch, su 164 | 110 | 143 |
| Note rilevate | 981 | 1.017 |
| Attacchi abbinati su 948 | 846 | 888 |
| Attacco e altezza corretti | 795 | 853 |
| Anche fine corretta | 629 | 674 |
| F1 attacchi | 87,7% | 90,4% |
| F1 attacco e altezza | 82,4% | 86,8% |
| F1 inclusa la fine | 65,2% | 68,6% |
| Errori di ottava | 17 | 14 |
| Falsi riattacchi stimati | 10 | 10 |

Nella 010 si perdono due pause abbinate e nella 016 si aggiunge un errore di ottava. Tutti gli armonici annotati sono nella 017 e lo slap compare in tre tracce. Il corpus ha guidato lo sviluppo e non costituisce una verifica su brani inediti. Sul sintetico restano 127 note complete con seme 64 e 574 con articolazioni e seme 220.

### Seconda verifica delle pause

Il confronto parte dalla versione della sezione precedente. Sullo stesso corpus IDMT, prima della quantizzazione, restano invariati la soglia di 80 ms e i criteri di abbinamento. Il comando è `.venv/bin/python -m ghepensai.notation.benchmark pyin --idmt cache/idmt7544099`.

Il rilevatore cerca uno smorzamento rapido e persistente anche quando il tracker segue l’altezza fino al pizzicato successivo. Tra due note forti scarta una breve risonanza debole solo se manca una risalita del livello e le parziali erano già presenti. Nelle interruzioni del tracker da 60 a 140 ms, il livello minimo e la periodicità o le parziali devono confermare la continuità del suono. La posizione del transiente aiuta a decidere se prolungare la nota precedente o anticipare la successiva. Le stesse regole si applicano a tutte le registrazioni.

| Misura sui 17 WAV | Prima | Dopo |
| --- | ---: | ---: |
| Pause abbinate su 277 | 163 | 185 |
| Pause rilevate senza corrispondenza | 159 | 132 |
| Pause annotate senza corrispondenza | 114 | 92 |
| Precisione delle pause | 50,6% | 58,4% |
| Richiamo delle pause | 58,8% | 66,8% |
| F1 pause | 54,4% | 62,3% |
| F1 attacchi | 90,4% | 92,0% |
| F1 attacco e altezza | 86,8% | 88,5% |
| F1 inclusa la fine | 68,6% | 70,9% |
| Note complete su 948 | 674 | 691 |

Per questo intervento ho tenuto da parte i WAV 003, 006, 009, 012 e 015 fino alla verifica finale. Per riprodurre i risultati di un gruppo sommare i conteggi in `cases` e calcolare `2 × rest_correct / (rest_predicted + rest_reference)`. Sulle 12 tracce di sviluppo l’F1 passa dal 50,1% al 61,7% (98 → 119 pause abbinate su 173). Sulle altre cinque passa dal 62,5% al 63,5% (65 → 66 su 104). Queste cinque erano già state usate nelle verifiche precedenti. Il guadagno complessivo non è una stima su brani inediti.

L’F1 delle pause migliora in dieci tracce, resta invariato in sei e cala nella 009 per una pausa aggiuntiva senza corrispondenza. Le note complete calano di una nella 009 e di due nella 013. Nella 007 si perde un attacco slap senza corrispondenza di altezza. Sul sintetico con seme 64 restano 127 note complete su 127. Sulle articolazioni con seme 220 le corrispondenze con attacco e altezza corretti passano da 597 a 614 e quelle complete da 574 a 591 su 640.

### Verifica esterna su FiloBass 1.0.0

Ho confrontato le due versioni dell’ultimo intervento sulle pause sui 48 stem integrali di [FiloBass, Riley e Dixon](https://zenodo.org/records/10069709), mai usati nello sviluppo precedente. Sono quasi cinque ore di contrabbasso jazz separato dal mix. Il confronto usa gli stessi risultati intermedi di pYIN per entrambe le versioni, senza modifiche al motore o adattamenti per brano. Ho verificato la ricostruzione della versione precedente riproducendo tutti i conteggi delle 17 tracce IDMT.

Il riferimento è il MIDI allineato alla performance. Il lettore tiene conto dei cambi di tempo e delle sovrapposizioni. Due file hanno un rilascio iniziale prima del primo attacco della stessa altezza. Il lettore esclude la coppia invertita, conservando i tempi successivi. Restano 52.556 note. Una pausa interna richiede almeno 80 ms senza note attive. Il confronto usa i criteri temporali IDMT invariati. Per la prova a 150 ms la soglia si applica sia alle stime sia al riferimento.

| Misura aggregata | Prima | Dopo |
| --- | ---: | ---: |
| Pause rilevate | 16.367 | 14.415 |
| Pause abbinate su 768 | 111 | 101 |
| Precisione pause | 0,68% | 0,70% |
| Richiamo pause | 14,45% | 13,15% |
| F1 pause | 1,30% | 1,33% |
| Pause da 150 ms abbinate su 213 | 53 | 46 |
| F1 pause da 150 ms | 1,65% | 1,33% |
| F1 attacchi | 80,32% | 82,23% |
| F1 attacchi e altezza | 74,10% | 75,87% |
| F1 inclusa la fine | 60,20% | 61,56% |
| Errori di ottava | 1.165 | 1.205 |

L’aumento di F1 delle pause dipende dalla riduzione delle pause stimate. Si perdono dieci corrispondenze. Il miglioramento delle pause osservato su IDMT non è confermato. I risultati delle note migliorano, con 669 corrispondenze complete in più.

Gli [autori di FiloBass, sezione 5](https://archives.ismir.net/ismir2023/paper/000059.pdf) valutano gli attacchi e segnalano la difficoltà di verificare le fini. Per un controllo acustico separato ho confrontato il livello RMS nella metà centrale della pausa con quello negli 80 ms su ciascun lato. Solo 67 pause MIDI hanno un livello centrale inferiore al 20% di entrambi i lati. Le corrispondenze scendono da 42 a 41. Viceversa, 499 delle 14.415 pause rilevate dopo la modifica superano questo controllo e in 375 casi una singola nota MIDI copre la metà centrale. Il calo di volume è un indizio, non una conferma musicale della pausa. Il forte divario richiede una verifica manuale degli stacchi su altre registrazioni.

Per ripetere la misura attuale estrarre lo ZIP (MD5 `ea1f52ffd492bf3654d720529f15bd9b`) in `cache/filobass`. Il lettore MIDI è opzionale e resta fuori dalla virtualenv.

```bash
.venv/bin/python -m pip install --target cache/filobass/deps --no-deps mido==1.3.3
PYTHONPATH=cache/filobass/deps .venv/bin/python -m ghepensai.notation.benchmark pyin --filobass "cache/filobass/FiloBass ISMIR Publication"
```

### Pause verificate sul segnale degli stem FiloBass

Il [riferimento CSV](filobass-pause.csv) contiene 143 intervalli su 48 stem, con tempi in centesimi di secondo dall'inizio dell'MP3. È una verifica visiva della forma d'onda e dello spettrogramma, senza validazione di un musicista all'ascolto. La selezione e la revisione degli estratti sono avvenute senza consultare le previsioni locali o il MIDI. Le etichette sono state fissate prima del confronto. Il corpus era già stato valutato sul MIDI.

Per ogni stem, l'RMS su 30 ms a passi di 10 ms propone intervalli sotto il 20% del massimo locale su 1,21 s. Tra i candidati con segnale presente su entrambi i lati si seleziona il contrasto maggiore nelle fasce 80–140 e 150–600 ms, a distanza di almeno 1,5 s tra i centri. Un brano non offre un secondo candidato. Un controllo di un secondo per brano privilegia il segnale con il rapporto più alto tra minimo e massimo locale. La revisione usa estratti di 1,2 s con spettrogramma da 20 a 810 Hz. Ho accettato gli stacchi con interruzione evidente delle bande armoniche e ripresa del suono, escludendo 17 casi con risonanze o transienti dubbi.

| Misura sui medesimi intervalli | Prima | Dopo |
| --- | ---: | ---: |
| Pause brevi abbinate su 41 | 17 | 15 |
| Pause lunghe abbinate su 37 | 24 | 27 |
| Pause abbinate su 78 | 41 (52,6%) | 42 (53,8%) |
| Almeno metà pausa coperta su 78 | 59 | 59 |
| Controlli con interruzione spuria su 48 | 32 | 25 |

Si contano solo pause rilevate di almeno 80 ms. L'inizio deve coincidere entro 50 ms e la fine entro il maggiore tra 50 ms e il 20% della durata di riferimento. Nei controlli è un errore una sovrapposizione di almeno 80 ms. Sei pause vengono recuperate e cinque perse. Sette controlli migliorano e nessuno peggiora. Il campione privilegia gli stacchi più netti e i tratti più continui. Le zone esterne non sono annotate, quindi non si stima un F1 globale.

Il confronto riutilizza le trascrizioni integrali di entrambe le versioni. Per ricalcolare la versione corrente dagli MP3 senza leggere i MIDI usare dalla radice del progetto

```bash
.venv/bin/python -m ghepensai.notation.benchmark pyin --filobass "cache/filobass/FiloBass ISMIR Publication" --audio-rests docs/filobass-pause.csv
```

### Recupero degli stacchi da 80 a 140 ms

Dopo la stima delle durate, il rilevatore controlla le coppie di note distanti meno di 80 ms tra fine e attacco successivo. Cerca una caduta rapida del livello da 80 a 140 ms prima del secondo attacco. La parte centrale dello stacco deve restare debole rispetto a entrambe le note. Il controllo esclude 20 ms per lato per compensare la finestra RMS centrata. Può solo anticipare la fine della prima nota. Non cambia attacchi, altezze o pause già pari o superiori a 80 ms.

Ho rieseguito la trascrizione integrale dei 48 MP3 e confrontato le note con quelle salvate prima dell'intervento. Sono cambiate 67 fini di nota. I criteri e il CSV della sezione precedente restano invariati. Per questo intervento ho usato i 24 stem in posizione dispari nell'ordine di prima apparizione nel CSV per lo sviluppo, riservando i 24 in posizione pari alla verifica. I due gruppi erano già stati misurati nella sessione precedente.

| Riferimento acustico FiloBass | Prima | Dopo |
| --- | ---: | ---: |
| Pause brevi, sviluppo | 11/21 | 17/21 |
| Pause brevi, verifica | 4/20 | 10/20 |
| Pause brevi, totale | 15/41 (36,6%) | 27/41 (65,9%) |
| Pause lunghe | 27/37 | 27/37 |
| Controlli con pause spurie | 25/48 | 25/48 |

Dodici nuove corrispondenze e nessuna persa nelle finestre verificate. Le altre 55 modifiche non hanno una conferma positiva da questo campione. Su entrambi i corpus tutti gli intervalli rilevati di almeno 150 ms conservano esattamente i confini precedenti.

Sui 17 WAV IDMT le pause abbinate salgono da 185 a 186 su 277, ma quelle rilevate passano da 317 a 324. L'F1 scende dal 62,3% al 61,9%. Restano 130 corrispondenze su 200 pause lunghe e 691 note complete su 948. Sul MIDI integrale FiloBass le pause abbinate passano da 101 a 103 su 768 e le note complete scendono da 31.283 a 31.246 su 52.556 (F1 dal 61,56% al 61,48%). I risultati sintetici con seme 64 e con articolazioni e seme 220 sono invariati.
