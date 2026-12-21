# GhePensAI Studio · stato della 0.8.0-beta

I numeri nella tabella identificano le tappe del piano iniziale. La versione `v0.8.0-beta` riunisce più tappe del piano.

Il percorso attuale è **Taglia & Monta → Mixer → Canzoniere AI → Spartiti & Tab**. Si può entrare direttamente in ogni modulo. Da Taglia & Monta si può anche inviare il brano o la selezione già trasposta a Spartiti & Tab.

| Piano | Stato riscontrato | Cosa resta da fare |
| --- | --- | --- |
| 0.6.4 · Benchmark basso | Confronto eseguito, pYIN scelto come motore principale. | Ampliare il controllo su registrazioni reali con note annotate, soprattutto pause e attacchi brevi. |
| 0.6.5 · Modelli | Download per operazione e controlli locali su pesi e file necessari. | I controlli di presenza e dimensione non garantiscono l'integrità di ogni peso. |
| 0.6.6 · Qualità e hardware | Profilo manuale e dispositivo distinti. STUDIO disponibile anche con calcolo su CPU. | Verificare tempi e memoria sui portatili reali. |
| 0.7.0 · Trascrizione basso | Basso monofonico da mix, traccia isolata o Mixer. Note, durate e MIDI. | Migliorare la precisione sugli attacchi brevi. |
| 0.7.1 · Ritmo | Battute, pause, legature e quantizzazione implementate. | Controllare i cambi di tempo e le pause su esecuzioni dal vivo. |
| 0.7.2 · TAB basso | Diteggiatura automatica, Standard, Drop D e Mi♭. | Consentire di scegliere manualmente corda e tasto per una nota. |
| 0.7.3 · Esportazione | GP5, MusicXML, MIDI e TAB testuale. | Verificare la resa dei file corretti nei programmi esterni. |
| 0.7.4 · Visualizzazione | Pentagramma e TAB con componenti React e SVG propri. | alphaTab era la tecnologia prevista. Valutarla solo in presenza di limiti concreti del renderer attuale. |
| 0.7.5 · Player | Audio reale, cambio traccia, focus basso, velocità e cursore. | Loop A–B disponibile anche nello spartito. Da provare su esecuzioni dal vivo. |
| 0.7.6 · Editor | Correzioni sulle importazioni e sugli spartiti salvati con copia separata. TAB senza griglia modificabile in secondi. | Aggiungere la diteggiatura manuale e la cronologia persistente. |
| 0.7.7 · Importazione | MusicXML e MXL diretti, PDF e foto con Audiveris locale o lettore sperimentale per basso manoscritto. | MIDI e GP5, prove su grafie diverse e partiture con armatura. |
| 0.7.8 · Spartito → TAB | Scelta della parte, ottava, accordatura, TAB e ascolto sintetico. | Verificare su partiture più complesse. |
| 0.8.0 · Batteria | Il Mixer isola la batteria. La trascrizione ritmica dedicata è ancora da realizzare. | Definire strumenti, colpi simultanei, notazione, correzione e formati di uscita. |
| 0.8.5 · Voce | Il Canzoniere unisce testo e accordi. | Manca la linea melodica cantata con note e durate. |
| 0.9.0–0.9.6 | Chitarra, pianoforte, arrangiamento e metal restano aperti. | I diagrammi degli accordi e gli stem separati non equivalgono alle trascrizioni strumentali. |
| 0.9.8–1.0 | Avviati licenze, installatori e test. | Verifiche native Windows, portatile NVIDIA e Apple Silicon, consolidamento dei quattro moduli e collaudo di rilascio. |

## Ordine di lavoro proposto

1. **Chiudere il percorso di studio.** Provare una registrazione con due brani, tagliare il parlato, trasporre un brano, inviarlo agli Spartiti, controllare che le note seguano la trasposizione e ripetere due battute a velocità ridotta. Il passaggio del WAV è già verificato. Provato il basso isolato di Dolphin Dance per 25 s a +2 semitoni. Restano il mix completo e il loop rallentato su due brani dal vivo.
2. **Correggere una nota una volta sola.** Usare lo stesso evento per pentagramma, TAB e file esportati. Conservare il risultato automatico, salvare le modifiche e verificare annulla e ripristina anche dopo la riapertura. Correggere lo spartito lascia invariato il suono della registrazione.
3. **Importare partiture offline.** Aggiungere MIDI e GP5 con prove su file reali. Gestire esplicitamente le note fuori estensione e le parti polifoniche.
4. **Passare alla batteria.** Riutilizzare la griglia ritmica, il player e i comandi di correzione. La prima prova utile è una battuta con cassa, rullante e charleston sovrapposti.

Queste sono priorità proposte, senza nuovi numeri di versione o date di pubblicazione.

## Riferimenti nel progetto

- [Benchmark del basso](amt-basso-0.6.4.md) e [controlli di precisione](precisione-fasi-2-3.md)
- [Gestione modelli](../ghepensai/model_manager.py), [hardware](../ghepensai/hardware.py) e [separazione](../ghepensai/separator/roformer_adapter.py)
- [Motore di notazione](../ghepensai/notation/), [API spartiti](../ghepensai/server/scores.py), [player e TAB](../frontend/src/components/ScoreWorkspace.tsx) e [pentagramma](../frontend/src/components/BassStaff.tsx)
- [Montaggio](../frontend/src/components/Montage.tsx) e [test audio](../tests/test_montage.py)
