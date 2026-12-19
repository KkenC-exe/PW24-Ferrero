"""
app.py
======
Mini-dashboard Streamlit per il Project Work 24:
previsione della domanda e pianificazione delle scorte (Ferrero, dati sintetici).

Avvio dalla cartella 00-Codice, dopo aver installato i requisiti dalla radice:
    python -m pip install -r ../requirements.txt
    python -m streamlit run app.py

L'app gestisce stato, controlli e calcoli condivisi. Le viste ricevono parametri espliciti.
"""

from functools import partial

import numpy as np
import pandas as pd
import streamlit as st

import modelli as md
from componenti_dashboard import nome_articolo as _nome_articolo
from genera_dati import ARTICOLI, FILE_CSV, PERIMETRO, UNITA, salva_csv
from sezioni_dashboard import MAX_STAGIONALITA, SEZIONI_DASHBOARD, renderizza_sezione
from utilita_dashboard import carica_csv_domanda, impronta_file
from vista_metodo import mostra_metodo_limiti
from viste_previsioni import mostra_accuratezza, mostra_previsioni
from viste_scorte import mostra_articoli, mostra_scenari, mostra_scorte

# L’interfaccia separa i controlli dello scenario dalla navigazione dei risultati.
# I calcoli statistici sono delegati a modelli.py per poterli testare separatamente.
st.set_page_config(page_title="PW24 – Previsione della domanda e scorte", layout="wide")

# ---------------------------------------------------------------------------
NOME_A_CHIAVE = {nome: chiave for chiave, nome in md.METODI.items()}
AUTO = "Automatico (il migliore)"


# Le funzioni di presentazione sono centralizzate in componenti_dashboard.py.
nome_articolo = partial(_nome_articolo, articoli=ARTICOLI)


# ---------------------------------------------------------------------------
# Dati e calcoli (in cache: si ricalcolano solo se cambiano gli argomenti)
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def _carica_dati_cache(file_mtime_ns, file_size, file_sha256):
    """Legge e valida il CSV; metadati e hash del contenuto fanno parte della cache key."""
    return carica_csv_domanda(FILE_CSV, list(ARTICOLI), min_mesi=48)


def carica_dati():
    """Carica il CSV e invalida la cache quando cambia il file su disco."""
    if not FILE_CSV.exists():  # al primo avvio il file viene creato automaticamente
        salva_csv()
    versione = impronta_file(FILE_CSV)
    return _carica_dati_cache(*versione), versione


@st.cache_data(show_spinner=False, max_entries=128)
def analisi(colonna, k_trend, k_stag, k_var, n_test, criterio, versione_dati):
    """Calcola test finale e selezione rolling-origin nel solo periodo pre-test."""
    serie_base = _carica_dati_cache(*versione_dati)[colonna].to_numpy(dtype=float)
    return md.analizza_serie(serie_base, k_trend, k_stag, k_var, n_test, criterio=criterio)


# Per una selezione indipendente servono 36 mesi di training iniziale, almeno 6
# origini di validazione one-step e almeno 6 mesi di test finale: minimo 48 mesi.
try:
    df, versione_dati = carica_dati()
except (OSError, ValueError, KeyError) as errore:
    st.error(f"Dati della domanda non disponibili o non validi: {errore}")
    st.stop()
articoli = [c for c in df.columns if c != "data"]
# Il token del file entra nelle chiavi delle cache dei calcoli: se il CSV viene
# rigenerato mentre l'app è aperta, la prossima interazione ricalcola i risultati.
max_test = min(18, len(df) - 42)
if max_test < 6:
    st.error(
        "Servono almeno 48 mesi: 36 per l'addestramento iniziale, almeno 6 origini di selezione e 6 per il test finale."
    )
    st.stop()

VALORI_INIZIALI = {
    "articolo": articoli[0],
    "k_trend": 1.0,
    "k_stag": 1.0,
    "k_var": 1.0,
    "lead_time": 2,
    "riordino": 4,
    "livello_servizio_percentuale": 95.0,
    "n_test": min(12, max_test),
    "criterio": "RMSE",
    "scelta": AUTO,
    "tasso_mantenimento": 20,
    "sezione_dashboard": "Previsioni",
}
# Il costo stimato è un parametro specifico dell'articolo: ogni prodotto mantiene
# il proprio valore modificato, senza trasferirlo accidentalmente agli altri.
for chiave_articolo, spec_articolo in ARTICOLI.items():
    VALORI_INIZIALI[f"costo_unitario_{chiave_articolo}"] = float(spec_articolo["costo_cartone"])

# Un widget con chiave dinamica può perdere il proprio stato quando viene smontato
# durante il passaggio a un altro articolo. Questo dizionario non è associato a un
# widget e conserva quindi separatamente i costi modificati per ciascun prodotto.
if "costi_unitari" not in st.session_state:
    st.session_state["costi_unitari"] = {
        chiave: float(spec["costo_cartone"]) for chiave, spec in ARTICOLI.items()
    }

# Inizializzare lo stato prima di creare i widget consente al reset di ripristinare
# gli stessi valori in modo coerente, senza passare contemporaneamente un valore
# predefinito ai widget già gestiti tramite session_state.
for chiave, valore in VALORI_INIZIALI.items():
    if chiave not in st.session_state:
        st.session_state[chiave] = valore


def reimposta():
    """Ripristina i parametri selezionabili e la sezione iniziale, senza modificare dati o modelli."""
    for chiave, valore in VALORI_INIZIALI.items():
        st.session_state[chiave] = valore
    st.session_state["costi_unitari"] = {
        chiave: float(spec["costo_cartone"]) for chiave, spec in ARTICOLI.items()
    }


def aggiorna_costo_unitario():
    """Salva il costo nel dizionario persistente prima che il widget venga smontato."""
    articolo_corrente = st.session_state["articolo"]
    chiave_widget = f"costo_unitario_{articolo_corrente}"
    st.session_state["costi_unitari"][articolo_corrente] = float(st.session_state[chiave_widget])


# ---------------------------------------------------------------------------
# Barra laterale: configurazione dello scenario
# ---------------------------------------------------------------------------
st.sidebar.header("Scenario")
colonna = st.sidebar.selectbox("Articolo", articoli, format_func=nome_articolo, key="articolo")

st.sidebar.subheader("Domanda")
k_trend = st.sidebar.slider(
    "Intensità del trend",
    0.0,
    3.0,
    step=0.1,
    key="k_trend",
    help="Regola la pendenza della domanda. A 0 il trend è eliminato; a 1 resta quello dei dati. La domanda media viene mantenuta costante.",
)
k_stag = st.sidebar.slider(
    "Intensità della stagionalità",
    0.0,
    MAX_STAGIONALITA,
    step=0.1,
    key="k_stag",
    help="Regola le oscillazioni stagionali. A 0 sono eliminate; a 1 restano quelle dei dati.",
)
k_var = st.sidebar.slider(
    "Intensità del residuo",
    0.0,
    3.0,
    step=0.05,
    key="k_var",
    help="Regola gli scostamenti non spiegati da trend e stagionalità. A 0 sono eliminati; a 1 resta il residuo dei dati. Può includere rumore, promozioni o effetti Pasqua non separati.",
)

st.sidebar.subheader("Approvvigionamento")
lead_time = st.sidebar.slider(
    "Lead time (settimane)",
    1,
    16,
    step=1,
    key="lead_time",
    help="Tempo tra l'ordine e l'arrivo della merce. È un parametro dello scenario del centro distributivo ipotetico, non un dato operativo Ferrero.",
)
riordino = st.sidebar.slider(
    "Intervallo di riordino (settimane)",
    1,
    8,
    step=1,
    key="riordino",
    help="Ogni quante settimane si emette un ordine (revisione periodica).",
)
livello_percentuale = st.sidebar.slider(
    "Livello di servizio",
    min_value=90.0,
    max_value=99.0,
    step=0.1,
    format="%.1f%%",
    key="livello_servizio_percentuale",
    help=(
        "Obiettivo teorico di protezione durante un ciclo di riordino. "
        "Puoi scegliere valori dal 90,0% al 99,0%, a passi di 0,1 punti percentuali. "
        "Non rappresenta il livello di servizio effettivamente misurato."
    ),
)
# L'interfaccia mostra una percentuale (es. 96,4), mentre il modello statistico
# riceve una probabilità in [0, 1) (es. 0,964), come richiesto da NormalDist.inv_cdf.
livello = livello_percentuale / 100.0

st.sidebar.subheader("Previsioni")
if max_test == 6:
    n_test = 6
    st.sidebar.caption("Mesi di test fissati a 6 con 48 osservazioni disponibili.")
else:
    if not 6 <= st.session_state["n_test"] <= max_test:
        st.session_state["n_test"] = VALORI_INIZIALI["n_test"]
    n_test = st.sidebar.slider(
        "Mesi di test",
        6,
        max_test,
        step=1,
        key="n_test",
        help="Ultimi mesi riservati alla valutazione finale. La selezione usa i mesi precedenti.",
    )
criterio = st.sidebar.selectbox("Criterio per scegliere il metodo", md.CRITERI, key="criterio")
scelta = st.sidebar.selectbox(
    "Metodo usato per le scorte",
    [AUTO] + list(md.METODI.values()),
    key="scelta",
    help="Le scorte si calcolano dalla previsione e dall'errore del metodo scelto.",
)

with st.sidebar.expander("Parametri economici (facoltativi)"):
    # La callback ha già aggiornato il dizionario quando il numero è stato modificato.
    # Ripristinare da lì il valore del widget consente il passaggio tra articoli senza perdite.
    chiave_costo_corrente = f"costo_unitario_{colonna}"
    st.session_state[chiave_costo_corrente] = st.session_state["costi_unitari"][colonna]
    costo_unitario = st.number_input(
        "Valore unitario proxy per cartone (€)",
        min_value=1.0,
        max_value=500.0,
        step=0.5,
        key=chiave_costo_corrente,
        on_change=aggiorna_costo_unitario,
        help="Parametro economico didattico, modificabile e memorizzato separatamente per articolo; non rappresenta un costo interno Ferrero.",
    )
    tasso_mantenimento = st.number_input(
        "Tasso annuo di mantenimento ipotetico (% del valore)",
        min_value=5,
        max_value=40,
        step=1,
        key="tasso_mantenimento",
    )

st.sidebar.button(
    "Ripristina parametri predefiniti",
    on_click=reimposta,
    help="Ripristina articolo, controlli, parametri economici e sezione iniziale. Gli scenari già registrati non vengono eliminati.",
)

# ---------------------------------------------------------------------------
# Calcoli necessari alla sezione selezionata
# ---------------------------------------------------------------------------
# Streamlit ripristina lo stato del widget prima di rieseguire lo script. Leggere
# la sezione qui evita di lanciare modelli che la pagina non usa: il riepilogo
# Articoli deve poter mostrare gli altri prodotti anche se quello selezionato
# nella sidebar non soddisfa le ipotesi della scomposizione.
sezione_richiesta = st.session_state.get("sezione_dashboard", VALORI_INIZIALI["sezione_dashboard"])
esito = None
risultati = {}
migliore = None
metodo_scorte = None
sigma_errore = None
scorte = None
scorte_base = None

if sezione_richiesta not in ("Articoli", "Metodo e limiti"):
    try:
        esito = analisi(colonna, k_trend, k_stag, k_var, n_test, criterio, versione_dati)
    except (OSError, ValueError, KeyError, np.linalg.LinAlgError) as errore:
        st.error(
            "Impossibile calcolare lo scenario di domanda con i dati e i parametri correnti. "
            f"Controlla la serie o modifica i parametri: {errore}"
        )
        st.stop()
    risultati = esito["risultati"]
    migliore = esito["metodo_selezionato"]

# Le scorte sono calcolate solo nelle sezioni che le visualizzano. Un metodo con
# domanda futura media nulla deve produrre un messaggio esplicito, non bloccare
# le pagine di accuratezza o il riepilogo degli articoli.
if sezione_richiesta in ("Scorte", "Scenari"):
    metodo_scorte = migliore if scelta == AUTO else NOME_A_CHIAVE[scelta]
    sigma_errore = risultati[metodo_scorte]["metriche"]["RMSE"]
    try:
        scorte = md.calcola_scorte(
            risultati[metodo_scorte]["futuro"], sigma_errore, lead_time, riordino, livello
        )
        base = analisi(colonna, 1.0, 1.0, 1.0, n_test, criterio, versione_dati)
        # Per isolare l'effetto dello scenario di domanda, il metodo previsivo
        # è lo stesso sui dati correnti e sulla base anche in modalità automatica.
        # In automatico il metodo viene scelto sui dati dello scenario corrente;
        # la baseline viene poi ricalcolata con quel metodo, senza cambiare algoritmo.
        scorte_base = md.calcola_scorte(
            base["risultati"][metodo_scorte]["futuro"],
            base["risultati"][metodo_scorte]["metriche"]["RMSE"],
            lead_time,
            riordino,
            livello,
        )
    except (OSError, ValueError, KeyError, np.linalg.LinAlgError) as errore:
        st.error(
            "Impossibile calcolare le scorte o lo scenario di riferimento con la previsione selezionata. "
            f"Scegli un altro metodo o verifica i dati: {errore}"
        )
        st.stop()

date = df["data"]
n_train = len(df) - n_test
date_future = pd.date_range(date.iloc[-1] + pd.offsets.MonthBegin(1), periods=md.ORIZZONTE, freq="MS")

# ---------------------------------------------------------------------------
# Intestazione e navigazione
# ---------------------------------------------------------------------------
# Il dispatcher esegue soltanto la vista selezionata.
st.title("Previsione della domanda e pianificazione delle scorte")
st.caption(
    "Project Work 24, Informatica per le Aziende Digitali (L-31), Università Telematica Pegaso. "
    f"Dati sintetici in {UNITA}; perimetro: {PERIMETRO}."
)

st.caption(
    "Scegli una sezione dalla barra qui sotto. I controlli a sinistra aggiornano lo scenario; "
    "la sezione selezionata mostra i risultati pertinenti."
)
sezione = st.radio(
    "Sezione della dashboard",
    list(SEZIONI_DASHBOARD),
    horizontal=True,
    key="sezione_dashboard",
    label_visibility="collapsed",
)
st.divider()

# ---------------------------------------------------------------------------
# Sezioni della dashboard
# ---------------------------------------------------------------------------
# Ogni sezione è una funzione autonoma; i dati comuni e i controlli restano
# calcolati una sola volta sopra il dispatcher. Il registro è in sezioni_dashboard.py.


domanda_originale = (k_trend, k_stag, k_var) == (1.0, 1.0, 1.0)
tipo_test = "test finale indipendente" if domanda_originale else "test simulato"
if sezione in ("Previsioni", "Accuratezza", "Scorte", "Scenari") and not domanda_originale:
    st.info(
        "Simulazione retrospettiva. Le componenti della domanda sono stimate su tutta la serie. "
        "Per valutare le previsioni sui dati originali, riporta a 1 i tre cursori della domanda."
    )


RENDERER_SEZIONI = {
    "Previsioni": partial(
        mostra_previsioni,
        st,
        colonna=colonna,
        date=date,
        date_future=date_future,
        n_train=n_train,
        criterio=criterio,
        tipo_test=tipo_test,
        esito=esito,
    ),
    "Accuratezza": partial(
        mostra_accuratezza,
        st,
        date=date,
        n_train=n_train,
        n_test=n_test,
        criterio=criterio,
        tipo_test=tipo_test,
        domanda_originale=domanda_originale,
        esito=esito,
    ),
    "Scorte": partial(
        mostra_scorte,
        st,
        date_future=date_future,
        metodo_scorte=metodo_scorte,
        sigma_errore=sigma_errore,
        lead_time=lead_time,
        riordino=riordino,
        livello=livello,
        scorte=scorte,
        scorte_base=scorte_base,
        costo_unitario=costo_unitario,
        tasso_mantenimento=tasso_mantenimento,
        esito=esito,
    ),
    "Scenari": partial(
        mostra_scenari,
        st,
        colonna=colonna,
        k_trend=k_trend,
        k_stag=k_stag,
        k_var=k_var,
        lead_time=lead_time,
        riordino=riordino,
        livello=livello,
        metodo_scorte=metodo_scorte,
        risultati=risultati,
        scorte=scorte,
    ),
    "Articoli": partial(
        mostra_articoli,
        st,
        articoli=articoli,
        analisi=analisi,
        n_test=n_test,
        criterio=criterio,
        versione_dati=versione_dati,
        lead_time=lead_time,
        riordino=riordino,
        livello=livello,
    ),
    "Metodo e limiti": partial(mostra_metodo_limiti, st, df=df, n_test=n_test),
}
renderizza_sezione(sezione, RENDERER_SEZIONI)
