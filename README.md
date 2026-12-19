# PW24 – Previsione della domanda e pianificazione delle scorte

**Project Work 24 · Informatica per le Aziende Digitali (L-31) · Università Telematica Pegaso · A.A. 2025/2026**  
**Tema 1 – La digitalizzazione dell’impresa** · Caso didattico: Gruppo Ferrero.

## Scopo e perimetro

Prototipo Python/Streamlit per analizzare la domanda mensile di quattro articoli, confrontare metodi previsivi e stimare le componenti di scorta. L’applicazione rappresenta un centro distributivo regionale ipotetico che rifornisce GDO e grossisti. Non è un sistema Ferrero, non si collega a ERP/WMS e non usa ordini, vendite o costi interni dell’azienda.

## Dati

La dashboard mostra i nomi completi degli articoli; le sigle interne del generatore non vengono esposte nei selettori, per non confonderle con le lettere degli scenari. Il dataset `00-Codice/dati/domanda_ferrero.csv` contiene 60 mesi sintetici (gennaio 2021–dicembre 2025), generati con seed fisso `42` da `00-Codice/genera_dati.py`.

Impronta SHA-256 del CSV incluso: `49b268881563891978aea4ded468586605eb6340451547c0d69a09b8044cc4d8`. Consente di verificare che il file utilizzato per i risultati sia identico a quello distribuito.

| Articolo | Profilo simulato |
|---|---|
| Nutella | Domanda relativamente regolare, lieve crescita |
| Kinder Bueno | Trend crescente e promozioni ipotizzate |
| Ferrero Rocher | Picco stagionale novembre–dicembre |
| Ovetti Kinder Sorpresa | Rialzo primaverile e contributo della Pasqua mobile |

Le serie sono espresse in cartoni spediti al mese. Livelli, trend, stagionalità, promozioni ed effetti di calendario sono ipotesi didattiche, non dati commerciali Ferrero. Il residuo può includere rumore e componenti non spiegate separatamente, come promozioni o calendario.

## Struttura del progetto

```text
PW24-Ferrero/
├── README.md
├── requirements.txt
├── requirements-dev.txt
├── 00-Codice/
│   ├── app.py                  # avvio, stato, parametri e navigazione
│   ├── viste_previsioni.py     # Previsioni e Accuratezza
│   ├── viste_scorte.py         # Scorte, Scenari e Articoli
│   ├── vista_metodo.py         # Metodo e limiti
│   ├── componenti_dashboard.py # formattatori e helper UI riusabili
│   ├── sezioni_dashboard.py    # nomi ammessi e dispatcher della sezione attiva
│   ├── modelli.py              # previsioni, metriche, validazione e scorte
│   ├── genera_dati.py          # generazione del dataset sintetico
│   ├── analisi_scenari.py      # ricalcolo ed export degli scenari
│   ├── utilita_dashboard.py    # caricamento, cache fingerprint e controlli dati
│   ├── controllo_finale.py     # checklist tecnica (eseguibile anche come main)
│   ├── test_*.py               # test automatici, inclusi smoke e import-safe
│   └── dati/domanda_ferrero.csv
└── 01-Relazione/
    └── risultati_scenari_scorta.csv
```

La cartella `01-Relazione` contiene i risultati che consentono di riprodurre le tabelle dell’elaborato. Il documento accademico e le immagini sono distribuiti separatamente.

## Installazione e avvio

Ambiente di prova con Python 3.12.16, Streamlit 1.66.1, pandas 2.3.2, NumPy 2.2.5 e Plotly 6.3.0. I requisiti includono anche configurazioni per altre versioni di Python fino alla 3.15, non provate in questa revisione. Eseguire i comandi nella cartella che contiene `requirements.txt`.

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
python -m streamlit run 00-Codice/app.py
```

Per la sola esecuzione della dashboard è sufficiente `requirements.txt`; `requirements-dev.txt` aggiunge pytest.

## Metodi previsivi e validazione

Sono confrontati cinque metodi: media mobile a 3 mesi, attenuazione esponenziale semplice, regressione lineare, Holt-Winters moltiplicativo e naive stagionale. I parametri α della SES e α, β, γ di Holt-Winters sono stimati solo sul training. Nel test, lo stato dei filtri si aggiorna quando il valore reale del mese precedente diventa disponibile; la regressione ricalcola la retta usando le sole osservazioni disponibili fino al mese da prevedere.

Con il dataset predefinito e 12 mesi di test:

1. i primi 48 mesi sono il periodo pre-test;
2. la selezione del metodo avviene su 12 origini rolling one-step, con training crescente da 36 a 47 mesi;
3. MAE, RMSE, MAPE e Bias sono calcolati aggregando tutti gli errori one-step delle origini pre-test; il MASE è la media dei valori per origine, ciascuno normalizzato con la scala del relativo training;
4. gli ultimi 12 mesi costituiscono il test finale indipendente e non partecipano alla selezione.

La dashboard permette di modificare la lunghezza del test; il numero di origini di selezione si adegua al training disponibile, mantenendo almeno 36 mesi per inizializzare Holt-Winters e almeno sei origini di selezione. Con 48 osservazioni il test è fisso a sei mesi. Per gli script di confronto e verifica con test di dodici mesi servono almeno 54 osservazioni. I risultati pubblicati si riferiscono al dataset completo di 60 mesi.

La valutazione indipendente si riferisce ai dati originali. Se si modificano i cursori della domanda, la scomposizione utilizza tutta la storia disponibile. I risultati così ottenuti servono a simulazioni retrospettive. Il confronto esportato da `analisi_scenari.py` mantiene il metodo del caso base. Nella dashboard, per replicarlo, impostare manualmente quel metodo quando si modifica il residuo.

Metriche: MAE, RMSE, MAPE, MASE stagionale e Bias. Il MAPE esclude i mesi con domanda reale nulla; il MASE normalizza il MAE con l’errore medio del naive stagionale calcolato sul solo training. Un MASE di 1,91 per Ovetti significa che il MAE del test è circa 1,91 volte la scala del naive stagionale stimata sul training: non significa che il metodo abbia perso contro un altro modello sul test. Bias = previsto − reale: positivo indica sovrastima, negativo sottostima.

La tabella rolling-origin mostra sia l’RMSE aggregato sia il numero di vittorie per singola origine. I due indicatori rispondono a domande diverse: il metodo viene scelto minimizzando l’RMSE aggregato, non contando le vittorie. Nella sezione Accuratezza sono disponibili istogramma, Q-Q plot e ACF degli errori one-step del test finale. Sono diagnostiche esplorative: con pochi mesi di test non dimostrano normalità o indipendenza degli errori.

## Scorte

La politica ipotizzata è a revisione periodica: `T` è l’intervallo di riordino e `L` il lead time. I valori inseriti in settimane sono convertiti in mesi (52/12 settimane per mese). `D` è la domanda media prevista nei successivi 12 mesi; `z` è il quantile normale del livello di servizio teorico; `σₑ` è l’RMSE del metodo selezionato sul test finale indipendente.

- Scorta ciclica: `D × T / 2`.
- Scorta di sicurezza: `z × σₑ × √(L + T)`.
- Pipeline: `D × L`.
- Scorta anticipata: media del profilo di accumulo ricavato dalla domanda futura e da un piano di produzione livellato lungo il trend.

Il magazzino comprende scorta ciclica, di sicurezza e anticipata; la pipeline è merce in viaggio e viene aggiunta solo per il totale di sistema. La formula di sicurezza è una stima semplificata: usa errori one-step per un orizzonte `L+T` e presuppone indipendenza approssimata, varianza stabile e normalità. L’RMSE include il bias e non coincide necessariamente con la deviazione standard degli errori.

## Test e rigenerazione dei risultati

```bash
python -m pytest -q 00-Codice
python 00-Codice/controllo_finale.py
python -m compileall -q 00-Codice
python 00-Codice/analisi_scenari.py
```

`analisi_scenari.py` rigenera `01-Relazione/risultati_scenari_scorta.csv` (16 righe: quattro articoli per quattro configurazioni). Il CSV include anche `mase_test_stagionale`, calcolato sugli ultimi 12 mesi con la scala stagionale stimata sul training. Per il residuo modificato si tratta di una simulazione retrospettiva. Il caricamento dei dati è condiviso con la dashboard e valida struttura, date mensili consecutive, valori numerici e positività; il separatore TAB è supportato. La cache della dashboard usa mtime, dimensione e SHA-256 del CSV per invalidarsi anche quando cambia il contenuto. La checklist esegue 27 verifiche sui dati, sulle previsioni, sulle scorte e sulle funzioni di interfaccia. Confronta tutte le righe del CSV con i risultati ricalcolati. Se un controllo tecnico fallisce, il comando termina con codice diverso da zero. Il collegamento GitHub è controllato solo se una copia locale della relazione Word è disponibile. I test di integrazione e la prova nel browser completano la verifica. Il test AppTest usa il runtime ufficiale di Streamlit ed è eseguito quando tale dipendenza è installata.

## Limiti e interpretazione

Gli importi in euro visualizzati dalla dashboard sono facoltativi e costituiscono soltanto un **ordine di grandezza** costruito da prezzi pubblici di riferimento per i formati commerciali e da coefficienti didattici modificabili. Le quote ipotetiche e il fattore 0,55 sono assunzioni illustrative: non sono stimati da bilanci o benchmark di altre imprese e non rappresentano COGS, margini, costi industriali o valori interni Ferrero. La valorizzazione non è usata per scegliere il metodo previsivo né modifica le quantità in cartoni; le conclusioni quantitative principali riguardano quindi le quantità fisiche.

Il prototipo non include dati aziendali reali, variabili esplicative per Pasqua e promozioni, intervalli previsivi, lead time variabile, lotti minimi, capacità, scadenze, costi d’ordine o di stock-out. Istogramma, Q-Q plot e ACF sono controlli esplorativi degli errori del test e non dimostrano normalità o indipendenza su un campione di 12 osservazioni. Il livello di servizio è un target teorico, non un fill rate misurato.

## Tracciabilità

La relazione documenta obiettivi, dati, metodi, formule, risultati, limiti e corrispondenza ai requisiti della traccia. Per verificare l’implementazione consultare `00-Codice/modelli.py`, `app.py`, `viste_previsioni.py`, `viste_scorte.py`, `vista_metodo.py`, `componenti_dashboard.py`, `sezioni_dashboard.py` e i test automatici. La checklist `controllo_finale.py` viene eseguita solo quando lanciata direttamente e può quindi essere importata senza avviare controlli o stampare output.
