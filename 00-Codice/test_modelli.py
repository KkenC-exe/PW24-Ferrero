"""
test_modelli.py
===============
Test automatici di modelli.py: controllano che i calcoli restino corretti.

Uso (dalla cartella del progetto):

    python -m pytest -q

Lancia la suite completa; le asserzioni controllano anche proprietà numeriche e invarianti,
non soltanto che le funzioni terminino senza errori.
"""
from pathlib import Path

import numpy as np
import pandas as pd

import genera_dati as gd
import modelli as md
from sezioni_dashboard import MAX_STAGIONALITA

CARTELLA = Path(__file__).resolve().parent
N_TEST = 12  # mesi di test usati nei controlli


def carica_serie():
    """Carica dal CSV una serie del progetto da usare come input stabile per i test automatici."""
    try:
        df = pd.read_csv(gd.FILE_CSV, parse_dates=["data"])
    except FileNotFoundError:
        df = gd.genera_dataset()
    return {colonna: df[colonna].values.astype(float) for colonna in gd.ARTICOLI}


SERIE = carica_serie()


# ---------------------------------------------------------------------------
# Scenario: gli slider della domanda
# ---------------------------------------------------------------------------
# I test controllano proprietà attese dei metodi, non soltanto che le funzioni terminino senza errori.
def test_scenario_con_slider_a_1_coincide_con_i_dati():
    """Con trend, stagionalità e variabilità a 1 la domanda dello scenario è quella originale."""
    for colonna, y in SERIE.items():
        scenario = md.costruisci_scenario(md.scomponi_serie(y), 1, 1, 1)
        assert np.allclose(scenario, y, rtol=1e-9), \
            f"{colonna}: scenario diverso dai dati (differenza massima {np.abs(scenario - y).max():.1f})"


def test_slider_trend_non_cambia_la_domanda_media():
    """A parità di stagionalità e residuo, il trend modifica la forma ma non la media della domanda."""
    for colonna, y in SERIE.items():
        comp = md.scomponi_serie(y)
        for k_stag, k_var in ((1, 1), (0.5, 1), (1, 0.5)):
            medie = [md.costruisci_scenario(comp, k, k_stag, k_var).mean() for k in (0, 0.5, 1, 2, 3)]
            assert np.allclose(medie, medie[2], rtol=1e-12, atol=1e-8), (
                f"{colonna}: la domanda media cambia al variare del trend "
                f"(stagionalità={k_stag}, residuo={k_var}; medie={medie})"
            )



def test_slider_trend_mantiene_media_con_interazione_stagionalita_residuo():
    """La media resta uguale anche quando trend, stagionalità e residuo sono combinati."""
    for colonna, y in SERIE.items():
        comp = md.scomponi_serie(y)
        coppie = ((0.5, 0.5), (0.5, 1.5), (1.5, 0.5), (1.5, 1.5))
        for k_stag, k_var in coppie:
            medie = [md.costruisci_scenario(comp, k, k_stag, k_var).mean() for k in (0, 1, 2, 3)]
            assert np.allclose(medie, medie[1], rtol=1e-12, atol=1e-8), (
                f"{colonna}: media non conservata con k_stag={k_stag}, k_var={k_var}: {medie}"
            )

def test_stagionalita_a_zero_la_elimina():
    """Con la stagionalità a 0 la domanda media dei 12 mesi diventa quasi piatta."""
    for colonna, y in SERIE.items():
        scenario = md.costruisci_scenario(md.scomponi_serie(y), 1, 0, 1)
        medie_mensili = pd.Series(scenario).groupby(np.arange(len(y)) % 12).mean()
        rapporto = medie_mensili.max() / medie_mensili.min()
        assert rapporto < 1.3, f"{colonna}: con stagionalità 0 il rapporto picco/minimo resta {rapporto:.2f}"


def test_variabilita_a_zero_elimina_il_rumore():
    """Con la variabilità a 0 la serie è solo trend x stagionalità."""
    for colonna, y in SERIE.items():
        comp = md.scomponi_serie(y)
        senza_rumore = md.costruisci_scenario(comp, 1, 1, 0)
        assert np.allclose(senza_rumore, comp["trend"] * comp["stagionale"]), f"{colonna}: resta del rumore"


def test_slider_stagionalita_massimo_mantiene_indici_positivi():
    """Con i dati distribuiti, il massimo slider stagionale mantiene positivi gli indici modificati."""
    k = MAX_STAGIONALITA
    for colonna, y in SERIE.items():
        minimo = (1 + k * (md.scomponi_serie(y)["stagionale"] - 1)).min()
        assert minimo > 0, \
            f"{colonna}: con lo slider a {k} un indice stagionale diventa non positivo ({minimo:+.2f})"


# ---------------------------------------------------------------------------
# Previsioni: nessun look-ahead
# ---------------------------------------------------------------------------
def test_nessuna_previsione_usa_il_mese_da_prevedere():
    """Alterando la domanda del mese t, la previsione di quel mese non cambia (niente look-ahead)."""
    for colonna, y in SERIE.items():
        n = len(y)
        n_train = n - N_TEST
        base = md.esegui_previsioni(y, N_TEST)
        for t in (n_train, n_train + 5, n - 1):
            alterata = y.copy()
            alterata[t] *= 1.5
            risultati = md.esegui_previsioni(alterata, N_TEST)
            for metodo in md.FUNZIONI:
                assert np.isclose(base[metodo]["prev"][t], risultati[metodo]["prev"][t], rtol=1e-12), \
                    f"{colonna}, metodo '{metodo}': la previsione del mese {t} dipende dalla domanda di quel mese"


def test_i_parametri_dipendono_solo_dai_mesi_di_addestramento():
    """Alterare i mesi di test non cambia i parametri stimati (alfa, beta, gamma)."""
    for colonna, y in SERIE.items():
        alterata = y.copy()
        alterata[-5:] *= 2
        a = md.esegui_previsioni(y, N_TEST)
        b = md.esegui_previsioni(alterata, N_TEST)
        for metodo in ("ses", "hw"):
            assert a[metodo]["parametri"] == b[metodo]["parametri"], \
                f"{colonna}, metodo '{metodo}': i parametri dipendono dai mesi di test"


def test_media_mobile_e_naive_stagionale():
    """Media mobile = media dei 3 mesi precedenti; naive stagionale = stesso mese dell'anno prima."""
    y = np.arange(1, 25, dtype=float) * 10
    f, futuro, _ = md.prev_media_mobile(y, 12, 3)
    assert np.isclose(f[5], y[2:5].mean()) and np.isclose(futuro[0], y[-3:].mean())
    f, futuro, _ = md.prev_naive_stagionale(y, 12, 12)
    assert np.isclose(f[15], y[3]) and np.allclose(futuro, y[-12:])


# ---------------------------------------------------------------------------
# Holt-Winters
# ---------------------------------------------------------------------------
def test_regressione_non_prevede_domanda_negativa_sui_mesi_di_test():
    """Una regressione su domanda positiva ma in forte calo non deve produrre valori negativi."""
    y = np.array([100, 80, 60, 40, 20, 1, 1, 1, 1, 1, 1, 1] * 4, dtype=float)
    f, futuro, _ = md.prev_regressione(y, len(y) - 12, 12)
    assert np.all(f[np.isfinite(f)] >= 0)
    assert np.all(futuro >= 0)


def test_profilo_scorta_anticipata_non_pianifica_produzione_negativa():
    """Con domanda positiva molto concentrata all'inizio, il piano deve restare non negativo e bilanciato."""
    previsione = np.array([1000.0] + [1.0] * 11)
    produzione, profilo = md.profilo_scorta_anticipata(previsione)
    assert np.all(produzione >= 0)
    assert np.isfinite(produzione).all() and np.isfinite(profilo).all()
    assert np.isclose(produzione.sum(), previsione.sum())
    assert np.all(profilo >= 0)


def test_scomposizione_rifiuta_parametri_non_interi_con_errore_leggibile():
    """m e iterazioni non interi devono generare ValueError, non un TypeError interno."""
    y = np.arange(1, 61, dtype=float)
    for parametri, parte_messaggio in (({"m": 12.5}, "intero"), ({"iterazioni": 1.5}, "iterazioni")):
        try:
            md.scomponi_serie(y, **parametri)
        except ValueError as errore:
            assert parte_messaggio in str(errore)
        else:
            raise AssertionError(f"Atteso ValueError per parametri {parametri}")



def test_hw_inizializzazione_propaga_valueerror_non_legato_al_trend(monkeypatch):
    """Il fallback di Holt-Winters intercetta solo la condizione matematica prevista."""
    def errore_non_previsto(*args, **kwargs):
        raise ValueError("errore generico durante la scomposizione")

    monkeypatch.setattr(md, "scomponi_serie", errore_non_previsto)
    try:
        md._hw_stati_iniziali(np.full(24, 100.0))
    except ValueError as errore:
        assert str(errore) == "errore generico durante la scomposizione"
    else:
        raise AssertionError("L'errore non relativo al trend doveva essere propagato.")

def test_holt_winters_ritrova_una_serie_esatta():
    """Su una serie moltiplicativa senza rumore Holt-Winters sbaglia meno dell'1% (controllo del codice)."""
    t = np.arange(72)
    indici = np.array([1.3, 1.2, 1.0, 0.9, 0.8, 0.7, 0.6, 0.7, 0.9, 1.0, 1.1, 1.5])
    indici = indici / indici.mean()
    vera = (1000 + 8 * t) * indici[t % 12]
    f, futuro, _ = md.prev_holt_winters(vera[:60], 48, 12)
    mape_test = np.mean(np.abs(f[48:60] - vera[48:60]) / vera[48:60]) * 100
    mape_futuro = np.mean(np.abs(futuro - vera[60:72]) / vera[60:72]) * 100
    assert mape_test < 1.0 and mape_futuro < 2.0, \
        f"errore su serie esatta: test {mape_test:.2f}%, futuro {mape_futuro:.2f}%"


def test_holt_winters_rispetta_periodo_stagionale_personalizzato():
    """Il parametro m deve raggiungere scomposizione, filtro e previsione futura."""
    m = 8
    t = np.arange(64, dtype=float)
    stagionalita = np.array([1.30, 1.20, 1.05, 0.90, 0.75, 0.70, 0.85, 1.25])
    stagionalita = stagionalita / stagionalita.mean()
    y = (500 + 3.0 * t) * stagionalita[t.astype(int) % m]

    componenti = md.scomponi_serie(y[: 2 * m], m=m)
    assert componenti["indici"].shape == (m,)
    livello, trend, indici = md._hw_stati_iniziali(y, m=m)
    assert indici.shape == (m,)
    assert np.isfinite([livello, trend]).all()

    f, futuro, parametri = md.prev_holt_winters(y, n_train=48, h=8, m=m)
    assert f.shape == y.shape
    assert futuro.shape == (8,)
    # Con m=8 il filtro deve iniziare al mese 16, non al mese 24 del default annuale.
    assert np.isnan(f[: 2 * m]).all()
    assert np.isfinite(f[2 * m:]).all()
    assert np.isfinite(f[48:]).all() and np.isfinite(futuro).all()
    assert np.all(f[48:] >= 0) and np.all(futuro >= 0)
    errore_percentuale = np.mean(np.abs(f[48:56] - y[48:56]) / y[48:56]) * 100
    assert errore_percentuale < 0.1, f"periodo m={m} non rispettato; MAPE={errore_percentuale:.3f}%"
    assert set(parametri) == {"alfa", "beta", "gamma"}


def test_holt_winters_periodo_personalizzato_cicla_gli_indici_corretti():
    """Con m=8, il futuro deve ripetere gli otto indici iniziali, non un ciclo fisso di 12."""
    m = 8
    t = np.arange(56, dtype=float)
    stagionalita = np.array([1.35, 1.15, 1.0, 0.9, 0.75, 0.7, 0.85, 1.3])
    stagionalita = stagionalita / stagionalita.mean()
    y = (200 + 2.0 * t) * stagionalita[t.astype(int) % m]
    _, futuro, _ = md.prev_holt_winters(y, n_train=48, h=16, m=m)
    assert futuro.shape == (16,)
    assert np.isfinite(futuro).all()
    assert np.all(futuro >= 0)
    # Il secondo ciclo di otto mesi deve ripetere la stessa fase stagionale.
    # La sola variazione attesa fra i cicli è il trend lineare, non un periodo 12.
    rapporto_atteso = (200 + 2 * (56 + np.arange(m))) / (200 + 2 * (48 + np.arange(m)))
    rapporto_osservato = futuro[m:] / futuro[:m]
    assert np.allclose(rapporto_osservato, rapporto_atteso, rtol=0.005, atol=0.001), \
        f"Il ciclo futuro non rispetta m={m}: rapporti osservati {rapporto_osservato}"


def test_holt_winters_gestisce_serie_positive_in_forte_calo_iniziale():
    """Una serie positiva che rende non positiva la retta iniziale deve usare il fallback, non interrompere l'analisi."""
    t = np.arange(60, dtype=float)
    y = 1000 * np.exp(-0.22 * t) + 3
    try:
        md.scomponi_serie(y[:24])
    except ValueError as errore:
        assert "trend stimato non è strettamente positivo" in str(errore)
    else:
        raise AssertionError("Il caso di test non ha attivato il trend iniziale non positivo atteso")
    f, futuro, parametri = md.prev_holt_winters(y, 48, 12)
    assert np.isfinite(f[24:]).all() and np.isfinite(futuro).all()
    assert np.all(f[24:] >= 0) and np.all(futuro >= 0)
    assert set(parametri) == {"alfa", "beta", "gamma"}


def test_inizializzazione_holt_winters_non_inventa_un_trend():
    """Il trend di partenza di Holt-Winters resta piccolo (la vecchia inizializzazione dava +46% l'anno sul Rocher)."""
    for colonna, y in SERIE.items():
        trend = md._hw_stati_iniziali(y)[1] * 12 / y[:24].mean() * 100
        assert abs(trend) < 15, f"{colonna}: trend iniziale stimato {trend:+.1f}% l'anno"


# ---------------------------------------------------------------------------
# Metriche e scelta del metodo
# ---------------------------------------------------------------------------
def test_metriche_di_errore():
    """MAE, RMSE, MAPE e Bias calcolati a mano su due mesi (errori +10 e -20)."""
    m = md.metriche_errore([100, 200], [110, 180])
    assert np.isclose(m["MAE"], 15) and np.isclose(m["RMSE"], np.sqrt(250))
    assert np.isclose(m["MAPE %"], 10) and np.isclose(m["Bias"], -5)


def test_metriche_errore_gestisce_domanda_zero_senza_infinito():
    """I periodi a domanda zero non entrano nel MAPE; il conteggio usato è esplicito."""
    m = md.metriche_errore([0, 10, 20], [5, 12, 18])
    assert np.isfinite(m["MAPE %"]) and m["N MAPE"] == 2
    assert np.isclose(m["MAPE %"], 15.0)
    tutto_zero = md.metriche_errore([0, 0], [0, 1])
    assert np.isnan(tutto_zero["MAPE %"]) and tutto_zero["N MAPE"] == 0


def test_metriche_errore_rifiuta_array_non_validi():
    """Le metriche devono fallire con un messaggio esplicito su shape e valori invalidi."""
    for reale, previsto in (([], []), ([1, 2], [1]), ([1, np.nan], [1, 2]), ([-1, 2], [1, 2])):
        try:
            md.metriche_errore(reale, previsto)
        except ValueError:
            continue
        raise AssertionError(f"Input invalido accettato: reale={reale}, previsto={previsto}")



def test_mase_stagionale_usa_la_scala_naive_del_training():
    """MASE usa la media degli errori del naive stagionale sul solo training."""
    train = np.array([10, 12, 14, 16, 18, 20, 11, 13, 15, 17, 19, 21, 12, 14, 16, 18, 20, 22], dtype=float)
    scala = md.scala_mase_stagionale(train, periodo=12)
    attesa = np.mean(np.abs(train[12:] - train[:-12]))
    assert np.isclose(scala, attesa)
    reale = np.array([100.0, 120.0, 80.0])
    previsto = np.array([110.0, 110.0, 70.0])
    m = md.metriche_errore(reale, previsto, scala_mase=10.0)
    assert np.isclose(m["MAE"], 10.0)
    assert np.isclose(m["MASE"], 1.0)


def test_mase_non_definito_se_la_scala_stagionale_e_zero():
    """Una serie senza variazione stagionale di riferimento non deve dividere per zero."""
    m = md.metriche_errore([100, 110], [105, 108], scala_mase=0.0)
    assert np.isnan(m["MASE"])


def test_selezione_metodo_usa_solo_origini_precedenti_al_test_finale():
    """Alterare il test finale non può cambiare la scelta effettuata sul prefisso pre-test."""
    y = SERIE[next(iter(SERIE))].copy()
    risultato = md.analizza_serie(y, 1.0, 1.0, 1.0, 12, criterio="RMSE")
    y_alterata = y.copy()
    y_alterata[-12:] *= 1.7
    dopo = md.analizza_serie(y_alterata, 1.0, 1.0, 1.0, 12, criterio="RMSE")
    assert risultato["metodo_selezionato"] == dopo["metodo_selezionato"]
    folds = risultato["validazione_selezione"]["folds"]
    assert len(folds) == 12
    assert [f["inizio_test"] for f in folds] == list(range(36, 48))
    assert all(f["fine_test_esclusa"] <= 48 for f in folds)


def test_mase_finale_usa_scala_calcolata_sul_prefisso_di_training():
    """Il denominatore MASE resta invariato quando cambia il solo test finale."""
    y = SERIE[next(iter(SERIE))].copy()
    base = md.esegui_previsioni(y, 12)
    alterata = y.copy()
    alterata[-12:] *= 1.2
    dopo = md.esegui_previsioni(alterata, 12)
    for metodo in md.FUNZIONI:
        scala_base = base[metodo]["metriche"]["MAE"] / base[metodo]["metriche"]["MASE"]
        scala_dopo = dopo[metodo]["metriche"]["MAE"] / dopo[metodo]["metriche"]["MASE"]
        assert np.isclose(scala_base, scala_dopo)

def test_metodo_migliore_rifiuta_metrica_interamente_non_definita():
    """Il confronto non deve scegliere arbitrariamente un metodo quando tutti i MAPE sono NaN."""
    risultati = {
        "mm": {"metriche": {"MAPE %": float("nan")}},
        "ses": {"metriche": {"MAPE %": float("nan")}},
    }
    try:
        md.metodo_migliore(risultati, "MAPE %")
    except ValueError as errore:
        assert "non è definita" in str(errore)
        return
    raise AssertionError("Atteso ValueError quando nessun MAPE è definito")


def test_scomposizione_moltiplicativa_rifiuta_domanda_zero_con_messaggio():
    """Una serie a domanda zero non deve produrre NaN silenziosi nella scomposizione moltiplicativa."""
    y = SERIE[next(iter(SERIE))].copy()
    y[3] = 0
    try:
        md.scomponi_serie(y)
    except ValueError as errore:
        assert "strettamente positiva" in str(errore)
        return
    raise AssertionError("La scomposizione avrebbe dovuto rifiutare la domanda zero")


def test_scomposizione_rifiuta_trend_lineare_non_positivo():
    """Una serie incompatibile col trend positivo non deve produrre infiniti o NaN silenziosi."""
    y = np.geomspace(1_000_000, 1, 60)
    try:
        md.scomponi_serie(y)
    except ValueError as errore:
        assert "trend stimato" in str(errore)
        return
    raise AssertionError("Atteso ValueError per una scomposizione con trend non positivo")


def test_batteria_previsioni_rifiuta_domanda_zero_per_holt_winters():
    """Il confronto con Holt-Winters deve spiegare la sua ipotesi di domanda positiva."""
    y = SERIE[next(iter(SERIE))].copy()
    y[0] = 0
    try:
        md.esegui_previsioni(y, 12)
    except ValueError as errore:
        assert "strettamente positiva" in str(errore)
        return
    raise AssertionError("Atteso ValueError per domanda zero nel confronto dei modelli")


def test_esegui_previsioni_rifiuta_finestra_test_impossibile():
    """Non deve avviare i modelli con meno di 36 mesi di addestramento."""
    y = SERIE[next(iter(SERIE))]
    try:
        md.esegui_previsioni(y, len(y) - 35)
    except ValueError as errore:
        assert "36 mesi di addestramento" in str(errore)
        return
    raise AssertionError("Atteso ValueError per finestra di test troppo lunga")


def test_validazione_temporale_rifiuta_training_minimo_insufficiente_per_hw():
    """La validazione deve richiedere 36 mesi, come Holt-Winters, non solo 24."""
    y = SERIE[next(iter(SERIE))]
    try:
        md.validazione_temporale(y, orizzonte=6, train_minimo=24, passo=6)
    except ValueError as errore:
        assert "almeno 36 mesi" in str(errore)
        return
    raise AssertionError("Atteso ValueError con train_minimo inferiore a 36 mesi")


def test_calcola_scorte_non_restituisce_copertura_infinita():
    """La domanda prevista nulla deve produrre un errore esplicito, non giorni di copertura infiniti."""
    try:
        md.calcola_scorte(np.zeros(12), 1.0, 2, 4, 0.95)
    except ValueError as errore:
        assert "domanda media prevista è zero" in str(errore)
        return
    raise AssertionError("Atteso ValueError per domanda prevista media pari a zero")


def test_calcola_scorte_rifiuta_livello_servizio_che_genererebbe_sicurezza_negativa():
    """Un livello sotto il 50% produce z negativo e non è valido per questa politica di scorta."""
    for livello in (0.0, 0.49, 1.0):
        try:
            md.calcola_scorte(np.full(12, 100.0), 1.0, 2, 4, livello)
        except ValueError as errore:
            assert "50%" in str(errore)
        else:
            raise AssertionError(f"Atteso ValueError per livello di servizio {livello}")
    # Il 50% è un limite valido: z=0 e la scorta di sicurezza risulta nulla.
    risultato = md.calcola_scorte(np.full(12, 100.0), 1.0, 2, 4, 0.5)
    assert risultato["sicurezza"] == 0.0


def test_metriche_rifiutano_risultati_fuori_range_numerico():
    """Input finiti ma estremi non devono produrre metriche inf/NaN silenziose."""
    try:
        md.metriche_errore([1e-300], [1e308])
    except ValueError as errore:
        assert "rappresentabile" in str(errore).lower()
    else:
        raise AssertionError("Atteso ValueError per metriche fuori dal range numerico")


def test_calcola_scorte_rifiuta_domanda_media_non_rappresentabile():
    """Una media che trabocca non deve produrre scorte infinite."""
    try:
        md.calcola_scorte(np.full(12, 1e308), 1.0, 2, 4, 0.95)
    except ValueError as errore:
        assert "non è rappresentabile" in str(errore).lower()
    else:
        raise AssertionError("Atteso ValueError per domanda fuori dal range numerico")


def test_calcola_scorte_rifiuta_sicurezza_fuori_range_numerico():
    """Lo stock di sicurezza infinito deve essere intercettato prima di restituire il risultato."""
    try:
        md.calcola_scorte(np.full(12, 100.0), 1e308, 16, 8, 0.99)
    except ValueError as errore:
        assert "fuori dal campo numerico" in str(errore).lower()
    else:
        raise AssertionError("Atteso ValueError per scorta di sicurezza fuori dal range numerico")


def test_il_metodo_migliore_ha_l_errore_minimo():
    """Il metodo indicato come migliore ha davvero l'errore più basso secondo il criterio scelto."""
    for colonna, y in SERIE.items():
        risultati = md.esegui_previsioni(y, N_TEST)
        for criterio in md.CRITERI:
            migliore = md.metodo_migliore(risultati, criterio)
            minimo = min(r["metriche"][criterio] for r in risultati.values())
            assert risultati[migliore]["metriche"][criterio] == minimo, f"{colonna}, criterio {criterio}"


# ---------------------------------------------------------------------------
# Validazione temporale rolling-origin
# ---------------------------------------------------------------------------
def test_validazione_temporale_usa_finestre_multiple_e_stesso_orizzonte():
    """La validazione usa almeno due origini e confronta tutti i metodi su blocchi uguali."""
    for colonna, y in SERIE.items():
        risultato = md.validazione_temporale(y, orizzonte=6, train_minimo=36, passo=6)
        assert len(risultato["folds"]) == 4, f"{colonna}: attese 4 finestre, trovate {len(risultato['folds'])}"
        assert risultato["origini"] == [36, 42, 48, 54]
        for fold in risultato["folds"]:
            assert fold["fine_test_esclusa"] - fold["inizio_test"] == 6
            assert set(fold["metriche"]) == set(md.FUNZIONI)
            assert set(fold["vincitori"]) == set(md.CRITERI)
        for metodo in md.FUNZIONI:
            assert risultato["riepilogo"][metodo]["Numero finestre"] == 4


def test_validazione_temporale_non_usa_dati_successivi_nel_primo_fold():
    """Modificare dati successivi al primo blocco non cambia il risultato di quel fold."""
    y = SERIE[ next(iter(SERIE)) ].copy()
    base = md.validazione_temporale(y, orizzonte=6, train_minimo=36, passo=6)
    alterata = y.copy()
    alterata[42:] *= 1.7
    dopo = md.validazione_temporale(alterata, orizzonte=6, train_minimo=36, passo=6)
    for metodo in md.FUNZIONI:
        for criterio in ("MAE", "RMSE", "MAPE %", "Bias"):
            assert np.isclose(
                base["folds"][0]["metriche"][metodo][criterio],
                dopo["folds"][0]["metriche"][metodo][criterio],
            ), f"{metodo}: il primo fold dipende da dati successivi"


def test_validazione_temporale_rifiuta_serie_troppo_corta():
    """La funzione non deve presentare una singola finestra come validazione robusta."""
    try:
        md.validazione_temporale(np.arange(40, dtype=float), orizzonte=6, train_minimo=36, passo=6)
    except ValueError:
        return
    raise AssertionError("Atteso ValueError per una serie troppo corta per due finestre")


# ---------------------------------------------------------------------------
# Scorte
# ---------------------------------------------------------------------------
def test_formule_delle_scorte():
    """Cicliche = D*T/2, pipeline = D*L, sicurezza = z*sigma*radice(L+T), controllate a mano."""
    s = md.calcola_scorte(np.full(12, 10000.0), 500, 2, 4, 0.95)
    L, T = 2 / (52 / 12), 4 / (52 / 12)
    assert np.isclose(s["cicliche"], 10000 * T / 2)
    assert np.isclose(s["pipeline"], 10000 * L)
    assert np.isclose(s["sicurezza"], 1.6448536 * 500 * np.sqrt(L + T), rtol=1e-6)


def test_scorte_anticipate_nascono_solo_dalla_stagionalita():
    """Previsione piatta o con solo trend: anticipate = 0. Previsione stagionale: anticipate > 0 e piano in pareggio."""
    assert md.calcola_scorte(np.full(12, 10000.0), 500, 2, 4, 0.95)["anticipate"] == 0
    assert md.calcola_scorte(9000 + 100 * np.arange(12), 500, 2, 4, 0.95)["anticipate"] < 1e-6
    stagionale = 10000 * (1 + 0.4 * np.sin(2 * np.pi * np.arange(12) / 12))
    s = md.calcola_scorte(stagionale, 500, 2, 4, 0.95)
    assert s["anticipate"] > 0 and s["profilo"].min() == 0
    assert abs(np.cumsum(s["produzione"] - stagionale)[-1]) < 1e-6


def test_lead_time_piu_lungo_aumenta_pipeline_e_sicurezza():
    """A parità di domanda, allungare il lead time aumenta pipeline e scorta di sicurezza."""
    previsione = np.full(12, 10000.0)
    breve = md.calcola_scorte(previsione, 500, 2, 4, 0.95)
    lungo = md.calcola_scorte(previsione, 500, 8, 4, 0.95)
    assert lungo["pipeline"] > breve["pipeline"]
    assert lungo["sicurezza"] > breve["sicurezza"]


def test_intervallo_riordino_piu_lungo_aumenta_cicliche_e_sicurezza():
    """A parità di domanda e lead time, un intervallo di riordino maggiore aumenta ciclo e protezione."""
    previsione = np.full(12, 10000.0)
    breve = md.calcola_scorte(previsione, 500, 2, 2, 0.95)
    lungo = md.calcola_scorte(previsione, 500, 2, 8, 0.95)
    assert lungo["cicliche"] > breve["cicliche"]
    assert lungo["sicurezza"] > breve["sicurezza"]


def test_totali_delle_scorte_sono_coerenti():
    """Il magazzino somma le tre componenti fisiche e il sistema aggiunge la pipeline."""
    previsione = 10000 * (1 + 0.3 * np.sin(2 * np.pi * np.arange(12) / 12))
    s = md.calcola_scorte(previsione, 500, 2, 4, 0.95)
    assert np.isclose(s["magazzino"], s["cicliche"] + s["sicurezza"] + s["anticipate"])
    assert np.isclose(s["sistema"], s["magazzino"] + s["pipeline"])
    assert all(s[k] >= 0 for k in ("cicliche", "sicurezza", "anticipate", "pipeline", "magazzino", "sistema"))


def test_costi_economici_non_modificano_la_domanda_sintetica():
    """Cambiare i costi unitari non deve cambiare le 60 osservazioni di domanda generate."""
    prima = gd.genera_dataset()
    originali = {nome: spec["costo_cartone"] for nome, spec in gd.ARTICOLI.items()}
    try:
        for spec in gd.ARTICOLI.values():
            spec["costo_cartone"] = float(spec["costo_cartone"]) * 10
        dopo = gd.genera_dataset()
    finally:
        for nome, costo in originali.items():
            gd.ARTICOLI[nome]["costo_cartone"] = costo
    pd.testing.assert_frame_equal(prima, dopo)


def test_tutti_i_costi_stimati_sono_positivi():
    """Ogni articolo deve avere un costo stimato positivo per la valorizzazione economica facoltativa."""
    assert all(float(spec["costo_cartone"]) > 0 for spec in gd.ARTICOLI.values())


def test_metodi_previsionali_rifiutano_input_invalidi_con_errore_leggibile():
    """Le API dei singoli modelli non devono produrre NaN o traceback interni su parametri invalidi."""
    serie = np.arange(1, 61, dtype=float)
    casi = [
        (lambda: md.prev_media_mobile(serie, 36, 12, finestra=0), "finestra"),
        (lambda: md.prev_media_mobile(serie, 36, 12, finestra=70), "n_train"),
        (lambda: md.prev_ses(serie, 0, 12), "n_train"),
        (lambda: md.prev_ses(serie, 61, 12), "n_train"),
        (lambda: md.prev_regressione([], 3, 12), "monodimensionale"),
        (lambda: md.prev_naive_stagionale(serie, 36, 12, m=0), "periodo"),
        (lambda: md.prev_holt_winters(serie, 36, 12, m=12.5), "intero"),
    ]
    for funzione, messaggio in casi:
        try:
            funzione()
        except ValueError as errore:
            assert messaggio.lower() in str(errore).lower(), str(errore)
        else:
            raise AssertionError(f"L'input non valido doveva generare ValueError contenente {messaggio!r}")


def test_scenario_rifiuta_moltiplicatori_non_finiti_o_non_numerici():
    """Un parametro scenario NaN, negativo o testuale non deve propagare NaN nei risultati."""
    comp = md.scomponi_serie(SERIE["Nutella"])
    for fattori in ((float("nan"), 1, 1), (-1, 1, 1), ("non-numerico", 1, 1), ("1", 1, 1)):
        try:
            md.costruisci_scenario(comp, *fattori)
        except ValueError:
            continue
        raise AssertionError(f"Moltiplicatori non validi accettati: {fattori}")


def test_scenario_non_clippa_silenziosamente_componenti_non_positive():
    """Trend/stagionalità/residui incompatibili devono produrre un errore, non un pavimento artificiale."""
    n = 60
    ones = np.ones(n)

    # Indice stagionale positivo, ma con metà dei mesi sotto 0,5: k_stag=2
    # renderebbe negativi alcuni indici e la vecchia implementazione li portava
    # silenziosamente al 5% del livello medio.
    stagionale = np.tile(np.array([0.2] * 6 + [1.8] * 6, dtype=float), 5)
    comp_stagionale = {"trend": np.full(n, 100.0), "stagionale": stagionale, "residuo": ones}
    casi = [
        (lambda: md.costruisci_scenario(comp_stagionale, 1, 2, 1), "stagionalità"),
    ]

    # Trend storicamente positivo ma abbastanza decrescente da diventare
    # negativo se la pendenza viene amplificata con k_trend=3.
    comp_trend = {"trend": np.linspace(100.0, 1.0, n), "stagionale": ones, "residuo": ones}
    casi.append((lambda: md.costruisci_scenario(comp_trend, 3, 1, 1), "trend"))

    # Residuo positivo ma molto basso in un mese; con k_var=3 il fattore
    # modificato diventerebbe negativo.
    residuo = np.tile(np.array([0.2] + [1.0727272727272728] * 11, dtype=float), 5)
    comp_residuo = {"trend": np.full(n, 100.0), "stagionale": ones, "residuo": residuo}
    casi.append((lambda: md.costruisci_scenario(comp_residuo, 1, 1, 3), "variabilità"))

    for funzione, componente in casi:
        try:
            funzione()
        except ValueError as errore:
            assert componente in str(errore).lower(), str(errore)
        else:
            raise AssertionError(
                f"Il caso limite della componente {componente} doveva essere rifiutato esplicitamente"
            )


def test_scenario_k_uno_riproduce_anche_valori_positivi_molto_bassi():
    """Lo scenario neutro non deve alzare arbitrariamente una domanda sotto il 5% della media."""
    n = 60
    trend = np.full(n, 100.0)
    stagionale = np.ones(n)
    residuo = np.ones(n)
    residuo[0] = 0.001
    comp = {"trend": trend, "stagionale": stagionale, "residuo": residuo}
    scenario = md.costruisci_scenario(comp, 1, 1, 1)
    atteso = trend * stagionale * residuo
    assert np.isclose(scenario[0], atteso[0], rtol=1e-12, atol=0.0), (
        f"Il mese basso è stato alterato: atteso {atteso[0]}, ottenuto {scenario[0]}"
    )
    assert np.allclose(scenario, atteso, rtol=1e-12, atol=0.0)


def test_scenario_rifiuta_risultati_fuori_range_numerico():
    """I fattori finiti ma irrealisticamente grandi non devono propagare inf nei risultati."""
    comp = md.scomponi_serie(SERIE["Nutella"])
    for funzione in (
        lambda: md.costruisci_scenario(comp, k_var=1e308),
        lambda: md.descrivi_scenario(comp, k_var=1e308),
    ):
        try:
            funzione()
        except ValueError as errore:
            testo = str(errore).lower()
            assert any(parola in testo for parola in (
                "numeric", "numericamente", "rappresentabili", "non positivo", "non positiva"
            )), testo
        else:
            raise AssertionError("Atteso ValueError per parametri scenario fuori dal range numerico")


def test_metriche_rifiutano_previsioni_di_domanda_negative():
    """Le metriche non devono accettare previsioni fisicamente impossibili per la domanda."""
    try:
        md.metriche_errore([10, 20], [9, -1])
    except ValueError as errore:
        assert "negative" in str(errore).lower() or "negativi" in str(errore).lower()
    else:
        raise AssertionError("Una previsione di domanda negativa è stata accettata")


def test_calcola_scorte_rifiuta_parametri_non_numerici_con_valueerror():
    """Parametri testuali o booleani non devono produrre TypeError da np.isfinite."""
    previsione = np.full(12, 100.0)
    casi = [
        ("sigma_errore", "errato", (previsione, "errato", 2, 4, 0.95)),
        ("lead_time_sett", "2", (previsione, 50, "2", 4, 0.95)),
        ("livello_servizio", True, (previsione, 50, 2, 4, True)),
    ]
    for nome, valore, argomenti in casi:
        try:
            md.calcola_scorte(*argomenti)
        except ValueError:
            continue
        except Exception as errore:
            raise AssertionError(f"{nome}={valore!r} ha generato {type(errore).__name__}, non ValueError") from errore
        raise AssertionError(f"{nome}={valore!r} è stato accettato")


def test_funzioni_principali_rifiutano_booleani_come_parametri_interi():
    """True/False non devono passare accidentalmente come 1/0 per orizzonti o passi."""
    try:
        md.esegui_previsioni(SERIE["Nutella"], True)
    except ValueError:
        pass
    else:
        raise AssertionError("n_test=True è stato accettato come un mese di test")
    try:
        md.validazione_temporale(SERIE["Nutella"], passo=True)
    except ValueError:
        pass
    else:
        raise AssertionError("passo=True è stato accettato come un mese")


# ---------------------------------------------------------------------------
def test_metodi_previsionali_diretti_rifiutano_overflow_numerico():
    """I metodi chiamati direttamente non devono restituire inf/NaN su input finiti ma fuori range."""
    serie = np.tile([1e308, 1e307], 30)
    casi = [
        ("media mobile", lambda: md.prev_media_mobile(serie, 48, 6)),
        ("attenuazione esponenziale", lambda: md.prev_ses(serie, 48, 6)),
        ("regressione lineare", lambda: md.prev_regressione(serie, 48, 6)),
        ("Holt-Winters", lambda: md.prev_holt_winters(serie, 48, 6)),
    ]
    for nome, funzione in casi:
        try:
            f, futuro, _ = funzione()
        except ValueError as errore:
            assert any(parola in str(errore).lower() for parola in ("numericamente", "scala", "rappresentabile")), (
                f"Messaggio poco esplicativo per {nome}: {errore}"
            )
        else:
            assert np.isfinite(f[48:]).all() and np.isfinite(futuro).all(), (
                f"{nome} ha restituito valori non finiti senza segnalare l'overflow"
            )
            raise AssertionError(f"{nome} avrebbe dovuto rifiutare l'input fuori range numerico")


def test_holt_winters_e_invariante_rispetto_alla_scala_della_domanda():
    """Cambiare unità (ad es. cartoni in miliardi di cartoni) non deve cambiare il profilo relativo HW."""
    fattore = 1e-100
    t = np.arange(72, dtype=float)
    stagionale = np.array([1.30, 1.20, 1.05, 0.90, 0.75, 0.70, 0.85, 1.25, 1.10, 0.95, 0.90, 1.05])
    stagionale = stagionale / stagionale.mean()
    serie = (500 + 3.0 * t) * stagionale[t.astype(int) % 12]
    f_base, futuro_base, parametri_base = md.prev_holt_winters(serie, n_train=60, h=12)
    f_piccola, futuro_piccola, parametri_piccola = md.prev_holt_winters(serie * fattore, n_train=60, h=12)
    assert parametri_piccola == parametri_base, "La scala della domanda ha cambiato la scelta dei parametri HW"
    assert np.allclose(f_piccola[24:] / fattore, f_base[24:], rtol=1e-8, atol=1e-6), (
        "Le previsioni one-step dipendono dalla scala assoluta della domanda"
    )
    assert np.allclose(futuro_piccola / fattore, futuro_base, rtol=1e-8, atol=1e-6), (
        "Le previsioni future dipendono dalla scala assoluta della domanda"
    )


def test_profilo_scorta_anticipata_e_invariante_alla_scala_della_domanda():
    """La soglia numerica del profilo deve essere relativa, non cancellare scorte in unità piccole."""
    fattore = 1e-12
    previsione = np.array([10, 100, 80, 20, 100, 40, 5, 90, 30, 60, 25, 75.0])
    produzione, profilo = md.profilo_scorta_anticipata(previsione)
    produzione_piccola, profilo_piccolo = md.profilo_scorta_anticipata(previsione * fattore)
    assert np.allclose(produzione_piccola / fattore, produzione, rtol=1e-10, atol=1e-8)
    assert np.allclose(profilo_piccolo / fattore, profilo, rtol=1e-10, atol=1e-8), (
        "Il profilo anticipato è stato azzerato da una soglia assoluta"
    )
    assert np.count_nonzero(profilo_piccolo) > 0, "Il profilo a scala piccola non deve essere tutto zero"


def test_holt_winters_non_taglia_indici_stagionali_positivi_molto_piccoli():
    """Un indice stagionale valido sotto 1e-3 non deve essere sostituito da un pavimento fisso."""
    m = 12
    n = 72
    t = np.arange(n, dtype=float)
    stagionalita = np.ones(m, dtype=float)
    stagionalita[0] = 1e-4
    stagionalita[1:] = (m - stagionalita[0]) / (m - 1)
    stagionalita /= stagionalita.mean()
    serie = (1000.0 + 2.0 * t) * stagionalita[t.astype(int) % m]

    componenti = md.scomponi_serie(serie, m=m)
    assert np.isclose(componenti["indici"][0], 1e-4, rtol=1e-10, atol=1e-14)

    _, futuro, _ = md.prev_holt_winters(serie, n_train=60, h=12, m=m)
    atteso_primo_mese = (1000.0 + 2.0 * n) * stagionalita[0]
    assert np.isclose(futuro[0], atteso_primo_mese, rtol=1e-4, atol=1e-7), (
        f"L'indice stagionale positivo {stagionalita[0]:.1e} è stato alterato: "
        f"previsione {futuro[0]:.6f}, atteso circa {atteso_primo_mese:.6f}"
    )
    assert futuro[0] < 0.2, "Il mese stagionale molto debole non deve essere sovrastimato dal pavimento fisso"


def test_profilo_scorta_anticipata_gestisce_range_estremo_senza_warning():
    """Previsioni estreme devono restituire numeri finiti o un errore esplicito, senza warning silenziosi."""
    import warnings

    previsione = np.full(60, 1.7e308)
    with warnings.catch_warnings(record=True) as osservati:
        warnings.simplefilter("always", RuntimeWarning)
        try:
            produzione, profilo = md.profilo_scorta_anticipata(previsione)
        except ValueError as errore:
            assert "non rappresentabile" in str(errore).lower()
        else:
            assert np.isfinite(produzione).all() and np.isfinite(profilo).all(), (
                "Il profilo ha restituito inf/NaN senza errore"
            )
            assert np.allclose(produzione / previsione, 1.0, rtol=1e-12, atol=1e-12)
            assert np.all(profilo == 0.0)
        assert not osservati, f"La funzione ha emesso warning numerici: {[str(w.message) for w in osservati]}"


def test_proprieta_metriche_e_previsioni_su_tutti_gli_articoli():
    """Tutte le previsioni e metriche del dataset valido devono essere finite, non negative e coerenti con le formule."""
    for articolo, y in SERIE.items():
        risultati = md.esegui_previsioni(y, N_TEST)
        reale = y[-N_TEST:]
        for metodo, risultato in risultati.items():
            previste = np.asarray(risultato["prev"], dtype=float)
            futuro = np.asarray(risultato["futuro"], dtype=float)
            assert previste.shape == y.shape, f"{articolo}/{metodo}: forma previsione storica inattesa"
            assert futuro.ndim == 1 and futuro.size == md.ORIZZONTE, f"{articolo}/{metodo}: orizzonte futuro inatteso"
            assert np.isfinite(previste[-N_TEST:]).all() and np.isfinite(futuro).all(), f"{articolo}/{metodo}: NaN/inf in output"
            assert np.all(previste[-N_TEST:] >= 0) and np.all(futuro >= 0), f"{articolo}/{metodo}: previsione negativa"
            m = risultato["metriche"]
            err = previste[-N_TEST:] - reale
            mae = float(np.mean(np.abs(err)))
            mse = float(np.mean(err ** 2))
            mape = float(np.mean(np.abs(err / reale)) * 100)
            assert np.isfinite([m["MAE"], m["RMSE"], m["MAPE %"], m["MASE"], m["Bias"]]).all(), f"{articolo}/{metodo}: metrica non finita"
            assert m["MAE"] >= 0 and m["RMSE"] >= 0 and m["MAPE %"] >= 0 and m["MASE"] >= 0, f"{articolo}/{metodo}: metrica d'errore negativa"
            assert np.isclose(m["MAE"], mae, rtol=1e-10, atol=1e-8), f"{articolo}/{metodo}: MAE non corrisponde alla definizione"
            assert np.isclose(m["RMSE"] ** 2, mse, rtol=1e-10, atol=1e-7), f"{articolo}/{metodo}: RMSE^2 non coincide con MSE"
            assert np.isclose(m["MAPE %"], mape, rtol=1e-10, atol=1e-8), f"{articolo}/{metodo}: MAPE non corrisponde alla definizione"
            assert np.isclose(m["Bias"], np.mean(err), rtol=1e-10, atol=1e-8), f"{articolo}/{metodo}: Bias non corrisponde alla definizione"
            scala = md.scala_mase_stagionale(y[:-N_TEST], md.M)
            assert np.isclose(m["MASE"], mae / scala, rtol=1e-10, atol=1e-8), f"{articolo}/{metodo}: MASE non corrisponde alla definizione"


def test_proprieta_scorte_non_negative_finite_e_conservazione_delle_componenti():
    """Componenti, totali e formule delle scorte devono essere matematicamente coerenti."""
    for articolo, y in SERIE.items():
        analisi = md.analizza_serie(y, 1.0, 1.0, 1.0, md.ORIZZONTE)
        metodo = analisi["metodo_selezionato"]
        risultato = analisi["risultati"][metodo]
        previsione = risultato["futuro"]
        sigma = risultato["metriche"]["RMSE"]
        scorte = md.calcola_scorte(previsione, sigma, 2, 4, 0.95)
        chiavi = ("domanda_media", "z", "L_mesi", "T_mesi", "cicliche", "sicurezza", "anticipate", "pipeline", "magazzino", "sistema", "giorni_copertura", "picco_anticipate")
        assert np.isfinite([scorte[k] for k in chiavi]).all(), f"{articolo}: valore scorta non finito"
        assert all(scorte[k] >= 0 for k in ("domanda_media", "z", "cicliche", "sicurezza", "anticipate", "pipeline", "magazzino", "sistema", "giorni_copertura", "picco_anticipate")), f"{articolo}: componente scorta negativa"
        assert np.isclose(scorte["cicliche"], scorte["domanda_media"] * scorte["T_mesi"] / 2, rtol=1e-10, atol=1e-7)
        assert np.isclose(scorte["pipeline"], scorte["domanda_media"] * scorte["L_mesi"], rtol=1e-10, atol=1e-7)
        assert np.isclose(scorte["magazzino"], scorte["cicliche"] + scorte["sicurezza"] + scorte["anticipate"], rtol=1e-10, atol=1e-7)
        assert np.isclose(scorte["sistema"], scorte["magazzino"] + scorte["pipeline"], rtol=1e-10, atol=1e-7)


def test_analizza_serie_richiede_almeno_sei_origini_pre_test():
    """La selezione della dashboard non scende sotto sei origini one-step."""
    serie = SERIE["Nutella"][:48]
    analisi = md.analizza_serie(serie, 1.0, 1.0, 1.0, 6, criterio="RMSE")
    assert len(analisi["validazione_selezione"]["origini"]) == 6
    try:
        md.analizza_serie(serie, 1.0, 1.0, 1.0, 7, criterio="RMSE")
    except ValueError as errore:
        assert "6 origini" in str(errore)
    else:
        raise AssertionError("La selezione ha accettato meno di sei origini one-step")


if __name__ == "__main__":
    import pytest
    raise SystemExit(pytest.main(["-q", str(CARTELLA)]))


def test_cache_isolata_e_serie_base_esatta():
    import genera_dati
    y = genera_dati.genera_dataset()["Nutella"].to_numpy(dtype=float)
    a = md.analizza_serie(y, 1, 1, 1, 12)
    np.testing.assert_array_equal(a["serie"], y)
    a["validazione_selezione"]["folds"].clear()
    b = md.analizza_serie(y, 1, 1, 1, 12)
    assert len(b["validazione_selezione"]["folds"]) == 12
