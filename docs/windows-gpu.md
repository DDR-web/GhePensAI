# Studio su Windows x64

Installa Python 3.12 a 64 bit con il launcher `py` e aggiungi FFmpeg al PATH.
Dalla cartella del progetto apri **INSTALLA.bat** con un doppio clic.
L'installazione richiede Internet e diversi GB liberi. Attendi il messaggio
**Installazione completata** e controlla la riga con scheda e profilo.
Apri **AVVIA.bat** per usare Studio. I modelli AI si scaricano al primo utilizzo
o dal pannello Modelli AI. Puoi lasciare invariate le impostazioni di PowerShell.

## Controllare il PC prima del download

Da PowerShell, nella cartella del progetto, esegui `.\INSTALLA.bat --diagnosi`.
Vedrai la build di Windows, i nomi delle schede, la memoria dedicata, gli ID PCI,
la versione dei driver e l'ordine dei tentativi. La diagnosi non installa nulla.

Per la RX 7800 XT il setup cerca Windows 11 25H2 (build 26200) e il driver
Adrenalin 26.11.2 (Driver Store 32.0.32029.2010). Con versioni successive
il setup tenta comunque la verifica. Se manca il driver o non viene riconosciuto,
controlla gli [aggiornamenti AMD](https://www.amd.com/en/support) e ripeti la diagnosi.
Il setup non modifica i driver. Vedi la [matrice AMD](https://rocm.docs.amd.com/en/docs-10.2.0/compatibility/compatibility-matrix.html).

## Scelta della GPU

Il setup ordina le GPU per memoria dedicata e prova ROCm per i modelli Radeon
elencati in `windows_setup.py` o CUDA per NVIDIA. Su RX 7800 XT installa le
librerie AMD per gfx1101. Verifica che PyTorch veda la scheda selezionata
come dispositivo logico zero e controlla il calcolo FP16 e la FFT complessa.
Con almeno 7,5 GiB e profilo automatico, ROCm e CUDA attivano STUDIO. Con 16 GB di RAM e una NVIDIA da 4 GB (almeno 3,5 GiB utilizzabili) seleziona STUDIO manualmente. Consigliamo 8 GB di VRAM per avere più margine. Sotto 6 GiB CUDA, Qwen3-ASR usa 0.6B anche selezionando 1.7B. La prova su RTX 3050 Laptop è stata eseguita su Linux.

Se un tentativo fallisce, leggi l'errore prima del tentativo successivo.
Il setup può scaricare altre librerie per provare DirectML e infine CPU.
Entrambi usano PORTABLE in automatico. Alcune elaborazioni, inclusa la
separazione HTDemucs con DirectML, richiedono comunque la CPU.
Per installare direttamente la variante CPU usa `.\INSTALLA.bat --cpu`.

Gli ambienti sono in `.windows`. Solo dopo la verifica il setup aggiorna
`.windows/active.json`. Un nuovo avvio del setup riutilizza l'ambiente attivo
se la configurazione coincide e i controlli riescono. Gli ambienti precedenti
verificati restano su disco. Senza configurazione attiva AVVIA.bat usa la
precedente `.venv`, se presente. Dopo un cambio di scheda o driver ripeti il setup.
