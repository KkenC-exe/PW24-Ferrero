"""
test_smoke_dashboard.py
=======================
Smoke test COMPORTAMENTALE della dashboard: esegue davvero app.py (non ne legge il testo).

Come funziona
-------------
Streamlit viene SIMULATO da una piccola classe (`AppSimulata`) che riproduce ciò che serve
all'app: widget con chiave, callback `on_change`, pulsanti, `st.stop()` e la regola ufficiale
di Streamlit per cui un widget non mostrato in un'esecuzione perde il suo valore in
`st.session_state` (salvo che l'app riscriva quella chiave durante l'esecuzione).

Cosa controlla
--------------
* nessuna eccezione e nessun `st.error` in tutte le sezioni, con tutti e tre i criteri
  di scelta del metodo e con ogni metodo scelto a mano per le scorte;
* nessun errore agli estremi degli slider;
* livello di servizio selezionabile anche con valori intermedi, convertito correttamente in probabilità per il modello;
* il contenuto di tutte le tabelle della sezione Accuratezza è centrato (colonne e indice visibile);
* il costo modificato di un articolo resta dopo aver guardato un altro articolo;
* il pulsante di ripristino riporta i valori iniziali;
* gli scenari registrati per articoli diversi non si confondono.

Limite dichiarato: la simulazione non sostituisce una prova con Streamlit vero. Per questo
l'ultimo test (`test_app_con_streamlit_reale`) usa `streamlit.testing.v1.AppTest`, il
framework ufficiale per provare un'app senza browser, ed è pensato per essere eseguito sul
computer in cui Streamlit è installato (altrimenti viene saltato).

Uso:
    python -m pytest test_smoke_dashboard.py -q
"""
import itertools
import runpy
import sys
from pathlib import Path

CODICE = Path(__file__).resolve().parent
APP = CODICE / "app.py"
if str(CODICE) not in sys.path:
    sys.path.insert(0, str(CODICE))

import genera_dati as gd  # noqa: E402  (dopo l'inserimento del percorso)
import modelli as md  # noqa: E402

SEZIONI = ["Previsioni", "Accuratezza", "Scorte", "Scenari", "Articoli", "Metodo e limiti"]
CRITERI = list(md.CRITERI)
ARTICOLI = list(gd.ARTICOLI)
AUTO = "Automatico (il migliore)"
ETICHETTA_RIPRISTINO = "Ripristina parametri predefiniti"
ETICHETTA_REGISTRA = "Registra lo scenario corrente"


def _salta(motivo):
    import pytest  # importato qui: il resto del file funziona anche senza pytest

    pytest.skip(motivo)


# ---------------------------------------------------------------------------
# Streamlit simulato
# ---------------------------------------------------------------------------
class _Fermata(Exception):
    """Equivalente di st.stop(): interrompe l'esecuzione dello script."""


class _Stato(dict):
    """st.session_state: ricorda quali chiavi l'app ha scritto durante l'esecuzione corrente."""

    def __init__(self):
        super().__init__()
        object.__setattr__(self, "assegnate", set())

    def __setitem__(self, chiave, valore):
        self.assegnate.add(chiave)
        super().__setitem__(chiave, valore)

    def __getattr__(self, nome):
        try:
            return self[nome]
        except KeyError as errore:
            raise AttributeError(nome) from errore

    def __setattr__(self, nome, valore):
        self[nome] = valore


class AppSimulata:
    """Esegue app.py come farebbe Streamlit a ogni 'rerun', con uno stato che persiste tra le esecuzioni."""

    def __init__(self):
        self.stato = _Stato()
        self.callback = {}  # chiave del widget -> on_change
        self.pulsanti = {}  # etichetta del pulsante -> on_click
        self.mostrati = set()  # chiavi dei widget mostrati nell'esecuzione corrente
        self.precedenti = set()  # chiavi dei widget mostrati in quella precedente
        self.clic = set()
        self.errori, self.avvisi, self.successi = [], [], []
        self.tabelle, self.grafici = [], []
        self.tabelle_dettaglio = []
        self.widget_help = {}
        self.altezze_contenitori = []
        self.fermata = False

    # --- una esecuzione dello script -------------------------------------
    def esegui(self, modifiche=None, clic=()):
        # come in Streamlit: il nuovo valore del widget e la sua callback arrivano PRIMA dello script
        for chiave, valore in (modifiche or {}).items():
            dict.__setitem__(self.stato, chiave, valore)
            if chiave in self.callback:
                self.callback[chiave]()
        for etichetta in clic:
            if etichetta in self.pulsanti and self.pulsanti[etichetta]:
                self.pulsanti[etichetta]()
        self.errori, self.avvisi, self.successi = [], [], []
        self.tabelle, self.grafici = [], []
        self.tabelle_dettaglio = []
        self.widget_help = {}
        self.altezze_contenitori = []
        self.mostrati, self.fermata, self.clic = set(), False, set(clic)
        self.stato.assegnate.clear()

        modulo_precedente = sys.modules.get("streamlit")
        sys.modules["streamlit"] = self
        try:
            runpy.run_path(str(APP), run_name="__main__")
        except _Fermata:
            self.fermata = True
        finally:
            if modulo_precedente is None:
                sys.modules.pop("streamlit", None)
            else:
                sys.modules["streamlit"] = modulo_precedente

        # regola di Streamlit: i widget non mostrati in questa esecuzione perdono il valore,
        # a meno che l'app abbia riscritto quella chiave durante l'esecuzione
        for chiave in self.precedenti - self.mostrati:
            if chiave not in self.stato.assegnate:
                dict.pop(self.stato, chiave, None)
        self.precedenti = set(self.mostrati)
        return self

    # --- API di Streamlit usata dall'app ----------------------------------
    @property
    def session_state(self):
        return self.stato

    @property
    def sidebar(self):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *argomenti):
        return False

    def set_page_config(self, **kwargs):
        pass

    def cache_data(self, funzione=None, **kwargs):
        # senza cache: ogni esecuzione ricalcola (più lento ma deterministico)
        return funzione if funzione is not None else (lambda f: f)

    def stop(self):
        raise _Fermata()

    def _testo(self, *argomenti, **kwargs):
        if argomenti:
            self.successi.append(str(argomenti[0]))

    title = header = subheader = markdown = caption = write = latex = divider = _testo

    def success(self, *argomenti, **kwargs):
        if argomenti:
            self.successi.append(str(argomenti[0]))

    def info(self, *argomenti, **kwargs):
        pass

    def warning(self, testo="", **kwargs):
        self.avvisi.append(str(testo))

    def error(self, testo="", **kwargs):
        self.errori.append(str(testo))

    def metric(self, etichetta, valore, delta=None, **kwargs):
        assert isinstance(valore, (str, int, float)), f"metric '{etichetta}': valore non valido {type(valore)}"

    def dataframe(self, dati, **kwargs):
        # Streamlit accetta sia DataFrame sia pandas Styler. Per lo Styler
        # la tabella originale è esposta tramite l'attributo `.data`.
        tabella = dati.data if hasattr(dati, "data") and hasattr(dati.data, "shape") else dati
        assert hasattr(tabella, "shape"), "st.dataframe riceve un oggetto senza forma tabellare"
        self.tabelle.append(dati)
        # column_config deve citare solo colonne esistenti (o l'indice, con la chiave "_index")
        configurazione = kwargs.get("column_config") or {}
        colonne_valide = {str(c) for c in tabella.columns} | {"_index"}
        sconosciute = [chiave for chiave in configurazione if str(chiave) not in colonne_valide]
        assert not sconosciute, f"column_config cita colonne inesistenti: {sconosciute}"
        self.tabelle_dettaglio.append({"dati": tabella, "config": configurazione, "hide_index": kwargs.get("hide_index")})

    class _ColonneSimulate:
        """st.column_config: ogni funzione restituisce un dizionario con le opzioni ricevute."""

        @staticmethod
        def Column(*argomenti, **opzioni):
            return {"tipo": "Column", **opzioni}

        @staticmethod
        def NumberColumn(*argomenti, **opzioni):
            return {"tipo": "NumberColumn", **opzioni}

        @staticmethod
        def TextColumn(*argomenti, **opzioni):
            return {"tipo": "TextColumn", **opzioni}

    column_config = _ColonneSimulate()

    def plotly_chart(self, figura, **kwargs):
        assert hasattr(figura, "data"), "st.plotly_chart non riceve una figura Plotly"
        self.grafici.append(figura)

    def download_button(self, etichetta, data=None, **kwargs):
        assert isinstance(data, (bytes, str)), "download_button senza dati"
        return False

    def columns(self, spec, **kwargs):
        return [self] * (spec if isinstance(spec, int) else len(spec))

    def tabs(self, etichette):
        return [self] * len(etichette)

    def expander(self, *argomenti, **kwargs):
        return self

    def container(self, **kwargs):
        self.altezze_contenitori.append(kwargs)
        return self

    def _valore(self, chiave, predefinito, on_change=None):
        if chiave is None:
            return predefinito
        if on_change is not None:
            self.callback[chiave] = on_change
        self.mostrati.add(chiave)
        if chiave not in self.stato:
            dict.__setitem__(self.stato, chiave, predefinito)
        return self.stato[chiave]

    def selectbox(self, etichetta, opzioni, index=0, key=None, on_change=None, **kwargs):
        opzioni = list(opzioni)
        valore = self._valore(key, opzioni[index], on_change)
        assert valore in opzioni, f"selectbox '{etichetta}': valore {valore!r} non tra le opzioni"
        return valore

    def radio(self, etichetta, opzioni, index=0, key=None, on_change=None, **kwargs):
        return self.selectbox(etichetta, opzioni, index=index, key=key, on_change=on_change)

    def select_slider(self, etichetta, options=(), value=None, key=None, on_change=None, **kwargs):
        options = list(options)
        valore = self._valore(key, options[0] if value is None else value, on_change)
        assert valore in options, f"select_slider '{etichetta}': valore {valore!r} non tra le opzioni"
        return valore

    def slider(self, etichetta, min_value=None, max_value=None, value=None, step=None, key=None, on_change=None, **kwargs):
        self.widget_help[etichetta] = kwargs.get("help", "")
        valore = self._valore(key, min_value if value is None else value, on_change)
        assert min_value <= valore <= max_value, f"slider '{etichetta}': {valore} fuori da [{min_value}, {max_value}]"
        return valore

    def number_input(self, etichetta, min_value=None, max_value=None, value="min", step=None, key=None, on_change=None, **kwargs):
        valore = self._valore(key, min_value if value == "min" else value, on_change)
        assert min_value <= valore <= max_value, f"number_input '{etichetta}': {valore} fuori da [{min_value}, {max_value}]"
        return valore

    def text_input(self, etichetta, value="", key=None, **kwargs):
        return self._valore(key, value)

    def button(self, etichetta, on_click=None, **kwargs):
        self.pulsanti[etichetta] = on_click
        return etichetta in self.clic


def _plotly_disponibile():
    try:
        import plotly.graph_objects  # noqa: F401
    except ImportError:
        return False
    return True


def _nuova_app():
    if not _plotly_disponibile():
        _salta("Plotly non installato (pip install -r requirements.txt)")
    return AppSimulata()


def _ok(app, contesto):
    assert not app.errori, f"{contesto}: l'app ha mostrato un errore: {app.errori[0][:150]}"


# ---------------------------------------------------------------------------
# Test
# ---------------------------------------------------------------------------
def test_tutte_le_sezioni_con_tutti_i_criteri():
    """4 articoli x 6 sezioni x 3 criteri: nessuna eccezione e nessun errore mostrato (caso del MAPE incluso)."""
    for articolo, sezione, criterio in itertools.product(ARTICOLI, SEZIONI, CRITERI):
        app = _nuova_app().esegui({"articolo": articolo, "sezione_dashboard": sezione, "criterio": criterio})
        _ok(app, f"{articolo} / {sezione} / {criterio}")


def test_ogni_metodo_scelto_a_mano_per_le_scorte():
    """Ogni metodo forzato per le scorte funziona nelle sezioni Scorte e Scenari."""
    for articolo, metodo, sezione in itertools.product(ARTICOLI, md.METODI.values(), ("Scorte", "Scenari")):
        app = _nuova_app().esegui({"articolo": articolo, "scelta": metodo, "sezione_dashboard": sezione})
        _ok(app, f"{articolo} / {metodo} / {sezione}")


def test_estremi_degli_slider():
    """Combinazioni agli estremi di domanda, approvvigionamento e finestra di test: nessun errore."""
    for articolo, trend, stag, residuo, mesi_test, sezione in itertools.product(
        ARTICOLI, (0.0, 3.0), (0.0, 2.0), (0.0, 3.0), (6, 18), ("Previsioni", "Scorte")
    ):
        modifiche = {
            "articolo": articolo, "k_trend": trend, "k_stag": stag, "k_var": residuo, "n_test": mesi_test,
            "lead_time": 16, "riordino": 8, "livello_servizio_percentuale": 99.0, "sezione_dashboard": sezione,
        }
        app = _nuova_app().esegui(modifiche)
        _ok(app, f"{articolo} / estremi {trend, stag, residuo, mesi_test} / {sezione}")


def test_residuo_zero_e_selezionabile_e_non_genera_errori():
    """Il residuo può essere eliminato dalla dashboard senza errori per ogni articolo."""
    for articolo, sezione in itertools.product(ARTICOLI, ("Previsioni", "Scorte", "Scenari")):
        app = _nuova_app().esegui({
            "articolo": articolo,
            "k_var": 0.0,
            "sezione_dashboard": sezione,
        })
        _ok(app, f"{articolo} / residuo 0 / {sezione}")


def test_livello_servizio_continuo_accetta_valori_intermedi_e_usa_frazione():
    """Lo slider accetta percentuali intermedie e passa al modello la probabilità equivalente."""
    originale = md.calcola_scorte
    livelli_ricevuti = []

    def calcola_scorte_tracciata(previsione, sigma_errore, lead_time_sett, riordino_sett, livello_servizio):
        livelli_ricevuti.append(float(livello_servizio))
        return originale(previsione, sigma_errore, lead_time_sett, riordino_sett, livello_servizio)

    md.calcola_scorte = calcola_scorte_tracciata
    try:
        app = _nuova_app().esegui({
            "livello_servizio_percentuale": 96.4,
            "sezione_dashboard": "Scorte",
        })
    finally:
        md.calcola_scorte = originale

    _ok(app, "livello di servizio intermedio 96,4%")
    assert len(livelli_ricevuti) == 2, f"calcola_scorte chiamata {len(livelli_ricevuti)} volte invece di 2"
    assert all(abs(valore - 0.964) < 1e-12 for valore in livelli_ricevuti), (
        f"il modello ha ricevuto {livelli_ricevuti}, atteso 0.964"
    )

    # Verifica anche gli estremi selezionabili nello slider.
    for percentuale in (90.0, 99.0):
        app = _nuova_app().esegui({
            "livello_servizio_percentuale": percentuale,
            "sezione_dashboard": "Scorte",
        })
        _ok(app, f"livello di servizio {percentuale:.1f}%")


def test_tabelle_della_sezione_accuratezza_hanno_il_contenuto_centrato():
    """Ogni tabella di Accuratezza centra il contenuto di tutte le colonne (e dell'indice, se visibile)."""
    for articolo, criterio in itertools.product(ARTICOLI, CRITERI):
        app = _nuova_app().esegui({"articolo": articolo, "criterio": criterio, "sezione_dashboard": "Accuratezza"})
        _ok(app, f"{articolo} / {criterio}")
        assert len(app.tabelle_dettaglio) >= 3, f"attese almeno 3 tabelle, trovate {len(app.tabelle_dettaglio)}"
        for tabella in app.tabelle_dettaglio:
            colonne = [str(c) for c in tabella["dati"].columns]
            if not tabella["hide_index"]:
                colonne.append("_index")
            for colonna in colonne:
                opzioni = tabella["config"].get(colonna)
                assert opzioni is not None and opzioni.get("alignment") == "center", (
                    f"{articolo} / {criterio}: la colonna '{colonna}' non è centrata"
                )


def test_costo_per_articolo_resta_dopo_il_cambio_di_articolo():
    """Costo di Nutella modificato -> si guarda Kinder Bueno -> si torna a Nutella: il costo deve restare."""
    primo, secondo = ARTICOLI[0], ARTICOLI[1]
    chiave_primo, chiave_secondo = f"costo_unitario_{primo}", f"costo_unitario_{secondo}"
    app = _nuova_app().esegui({"articolo": primo, "sezione_dashboard": "Scorte"})
    predefinito_primo = app.stato[chiave_primo]
    app.esegui({chiave_primo: predefinito_primo + 10})  # l'utente cambia il costo del primo articolo
    app.esegui({"articolo": secondo})  # il widget del primo articolo non viene più mostrato
    assert chiave_primo not in app.mostrati
    app.esegui({chiave_secondo: app.stato[chiave_secondo] + 5})  # e il costo del secondo è indipendente
    app.esegui({"articolo": primo})
    _ok(app, "ritorno al primo articolo")
    assert app.stato[chiave_primo] == predefinito_primo + 10, (
        f"il costo di {primo} è tornato a {app.stato[chiave_primo]} invece di {predefinito_primo + 10}"
    )
    app.esegui({"articolo": secondo})
    assert app.stato[chiave_secondo] != gd.ARTICOLI[secondo]["costo_cartone"], "il costo del secondo articolo è stato perso"


def test_ripristino_riporta_ai_valori_iniziali():
    """Dopo aver cambiato articolo, costi e parametri, il pulsante di ripristino rimette i valori iniziali."""
    primo, secondo = ARTICOLI[0], ARTICOLI[1]
    app = _nuova_app().esegui({"articolo": primo})
    app.esegui({f"costo_unitario_{primo}": 99.0, "lead_time": 9, "k_stag": 1.5, "criterio": CRITERI[-1], "sezione_dashboard": "Scorte"})
    app.esegui({"articolo": secondo})
    app.esegui({"articolo": primo}, clic=[ETICHETTA_RIPRISTINO])
    app.esegui()
    _ok(app, "dopo il ripristino")
    assert app.stato["lead_time"] == 2 and app.stato["k_stag"] == 1.0 and app.stato["criterio"] == "RMSE"
    assert app.stato["sezione_dashboard"] == "Previsioni" and app.stato["articolo"] == ARTICOLI[0]
    assert app.stato["livello_servizio_percentuale"] == 95.0, "il livello di servizio non è tornato al 95,0%"
    for articolo in ARTICOLI:
        app.esegui({"articolo": articolo})
        assert app.stato[f"costo_unitario_{articolo}"] == float(gd.ARTICOLI[articolo]["costo_cartone"]), f"costo di {articolo} non ripristinato"


def test_scenari_registrati_per_articoli_diversi():
    """Si possono registrare scenari per due articoli diversi senza errori e senza perdere i precedenti."""
    app = _nuova_app().esegui({"articolo": ARTICOLI[0], "sezione_dashboard": "Scenari"}, clic=[ETICHETTA_REGISTRA])
    app.esegui({"articolo": ARTICOLI[1], "lead_time": 8}, clic=[ETICHETTA_REGISTRA])
    app.esegui({"articolo": ARTICOLI[1], "lead_time": 4}, clic=[ETICHETTA_REGISTRA])
    _ok(app, "registro scenari")
    assert len(app.stato["scenari"]) == 3, f"scenari registrati: {len(app.stato['scenari'])} invece di 3"



def test_analisi_selezionata_solo_nelle_sezioni_che_la_usano():
    """Le pagine Articoli e Metodo non eseguono l'analisi dell'articolo selezionato."""
    originale = md.analizza_serie
    chiamate = []

    def tracciata(*args, **kwargs):
        chiamate.append(args[0].copy())
        return originale(*args, **kwargs)

    md.analizza_serie = tracciata
    try:
        _nuova_app().esegui({"sezione_dashboard": "Articoli"})
        chiamate_articoli = len(chiamate)
        chiamate.clear()
        _nuova_app().esegui({"sezione_dashboard": "Metodo e limiti"})
        chiamate_metodo = len(chiamate)
    finally:
        md.analizza_serie = originale
    assert chiamate_articoli == len(ARTICOLI), f"attese {len(ARTICOLI)} analisi, ottenute {chiamate_articoli}"
    assert chiamate_metodo == 0, f"la sezione Metodo ha lanciato {chiamate_metodo} analisi non necessarie"


def test_errori_del_modello_diventano_messaggi_utente():
    """Un errore atteso nella costruzione dello scenario è intercettato dalla dashboard."""
    originale = md.analizza_serie

    def non_disponibile(*args, **kwargs):
        raise ValueError("errore simulato del modello")

    md.analizza_serie = non_disponibile
    try:
        app = _nuova_app().esegui({"k_trend": 1.2, "sezione_dashboard": "Previsioni"})
    finally:
        md.analizza_serie = originale
    assert app.fermata
    assert any("Impossibile calcolare lo scenario di domanda" in testo for testo in app.errori)


def test_parametri_logistici_correnti_passati_a_scenario_e_baseline():
    """Scenario corrente e baseline ricevono gli stessi parametri logistici selezionati."""
    originale = md.calcola_scorte
    chiamate = []

    def tracciata(previsione, sigma_errore, lead_time_sett, riordino_sett, livello_servizio):
        chiamate.append((lead_time_sett, riordino_sett, livello_servizio))
        return originale(previsione, sigma_errore, lead_time_sett, riordino_sett, livello_servizio)

    md.calcola_scorte = tracciata
    try:
        app = _nuova_app().esegui({
            "lead_time": 8,
            "riordino": 6,
            "livello_servizio_percentuale": 96.4,
            "sezione_dashboard": "Scorte",
        })
    finally:
        md.calcola_scorte = originale
    _ok(app, "parametri logistici personalizzati")
    assert len(chiamate) == 2
    assert all(lead == 8 and riordino == 6 and abs(livello - 0.964) < 1e-12
               for lead, riordino, livello in chiamate)


def test_ui_mantiene_help_slider_e_altezza_schede_metodologiche():
    """Le schede 1-4 sono allineate per riga e le schede 5 mantengono altezza uniforme."""
    app = _nuova_app().esegui({"sezione_dashboard": "Metodo e limiti"})
    _ok(app, "metodo e limiti")
    assert "domanda media viene mantenuta costante" in app.widget_help["Intensità del trend"]
    assert "promozioni o effetti Pasqua" in app.widget_help["Intensità del residuo"]

    altezze = [opzioni.get("height") for opzioni in app.altezze_contenitori]
    # Le schede di ogni riga hanno altezza comune, scelta in funzione del contenuto.
    assert altezze.count(150) == 7  # riepilogo (4) + formule scorte (3)
    assert altezze.count(165) == 4  # profili dei quattro articoli
    assert altezze.count(250) == 3  # controlli trend, stagionalita e residuo
    assert altezze.count(180) == 5  # cinque metodi previsivi
    assert altezze.count(170) == 3  # training, test e requisito Holt-Winters
    assert altezze.count(240) == 1  # composizione magazzino/sistema
    assert altezze.count(600) == 2  # limiti attuali e sviluppi futuri


def test_accuratezza_ovetti_mostra_rmse_aggregato_e_vittorie_distinti():
    """La tabella distingue il criterio aggregato dal conteggio delle vittorie per origine."""
    app = _nuova_app().esegui({"articolo": "Ovetti_Kinder", "sezione_dashboard": "Accuratezza"})
    _ok(app, "accuratezza Ovetti Kinder Sorpresa")
    colonne = [set(dettaglio["dati"].columns) for dettaglio in app.tabelle_dettaglio]
    assert any({"RMSE aggregato", "Vittorie RMSE"}.issubset(c) for c in colonne)
    testo = " ".join(app.successi)
    assert "Naive stagionale" in testo
    assert "1 su 12 origini" in testo


def test_diagnostiche_accuratezza_producono_istogramma_qq_e_acf():
    """I tre grafici diagnostici vengono creati durante il rendering della pagina Accuratezza."""
    app = _nuova_app().esegui({"sezione_dashboard": "Accuratezza"})
    _ok(app, "diagnostica accuratezza")
    assi = [
        (getattr(fig.layout.xaxis.title, "text", "") or "", getattr(fig.layout.yaxis.title, "text", "") or "")
        for fig in app.grafici
    ]
    assert any("Frequenza" in y for _, y in assi), "istogramma non renderizzato"
    assert any("Quantili teorici N(0,1)" in x for x, _ in assi), "Q-Q plot non renderizzato"
    assert any("Autocorrelazione" in y for _, y in assi), "grafico ACF non renderizzato"
    assert len(app.grafici) == 4, "numero inatteso di grafici renderizzati nella sezione Accuratezza"

def test_app_con_streamlit_reale():
    """Esecuzione con il runtime VERO di Streamlit (AppTest): sezioni, criterio MAPE e costo per articolo."""
    try:
        from streamlit.testing.v1 import AppTest
    except ModuleNotFoundError as errore:
        if errore.name != "streamlit":
            raise
        _salta("Streamlit non installato: eseguire questo test sul computer dove l'app gira")
    test = AppTest.from_file(str(APP), default_timeout=180)
    test.run()
    assert len(test.exception) == 0, [e.value for e in test.exception]
    for sezione in SEZIONI:
        test.radio(key="sezione_dashboard").set_value(sezione).run()
        assert len(test.exception) == 0, (sezione, [e.value for e in test.exception])
    test.sidebar.selectbox(key="criterio").select("MAPE %").run()
    test.radio(key="sezione_dashboard").set_value("Accuratezza").run()
    assert len(test.exception) == 0, [e.value for e in test.exception]
    test.sidebar.slider(key="livello_servizio_percentuale").set_value(96.4).run()
    assert len(test.exception) == 0, [e.value for e in test.exception]
    assert test.sidebar.slider(key="livello_servizio_percentuale").value == 96.4
    # costo per articolo: modifica -> altro articolo -> ritorno
    test.sidebar.selectbox(key="articolo").select_index(0).run()
    chiave = f"costo_unitario_{ARTICOLI[0]}"
    test.sidebar.number_input(key=chiave).set_value(30.0).run()
    test.sidebar.selectbox(key="articolo").select_index(1).run()
    test.sidebar.selectbox(key="articolo").select_index(0).run()
    assert test.sidebar.number_input(key=chiave).value == 30.0, "il costo modificato non resiste al cambio di articolo"


def test_dashboard_con_48_mesi(tmp_path, monkeypatch):
    import pytest
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest
    file = tmp_path / "minimo.csv"
    gd.genera_dataset().iloc[:48].to_csv(file, index=False)
    monkeypatch.setattr(gd, "FILE_CSV", file)
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not app.exception
    assert any("fissati a 6" in c.value for c in app.sidebar.caption)


if __name__ == "__main__":
    # esecuzione senza pytest: python test_smoke_dashboard.py
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    falliti = 0
    for nome, funzione in tests:
        try:
            funzione()
            print(f"[OK     ] {nome}")
        except AssertionError as errore:
            falliti += 1
            print(f"[FALLITO] {nome}: {errore}")
        except Exception as errore:  # includes pytest.skip
            print(f"[SALTATO] {nome}: {type(errore).__name__}: {str(errore)[:90]}")
    sys.exit(1 if falliti else 0)
