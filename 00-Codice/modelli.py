"""
modelli.py
==========
Logica di calcolo del Project Work 24. Non dipende da Streamlit, quindi si può
testare e spiegare separatamente dall'interfaccia.

    1. Scenario   : scomposizione della domanda e modifica di trend, stagionalità, variabilità
    2. Previsioni : 5 metodi, valutati SENZA look-ahead su una finestra di test
    3. Scorte     : cicliche, di sicurezza, anticipate e pipeline, derivate dalle previsioni

Convenzioni
-----------
* Le serie sono mensili. Il periodo stagionale è M = 12 mesi.
* Lead time e intervallo di riordino sono espressi in SETTIMANE nell'interfaccia e
  convertiti in mesi (1 mese = 52/12 settimane) nelle formule.
* Errore = previsto - reale: Bias > 0 significa che si prevede più della domanda
  (rischio di eccesso di scorte), Bias < 0 che si prevede meno (rischio di rottura).
"""
from copy import deepcopy
from statistics import NormalDist
from functools import lru_cache

import numpy as np

M = 12
SETTIMANE_PER_MESE = 52 / 12
ORIZZONTE = 12  # mesi di previsione e di pianificazione delle scorte



class _TrendMoltiplicativoNonPositivo(ValueError):
    """Errore specifico: il trend stimato non consente una scomposizione moltiplicativa."""


# ---------------------------------------------------------------------------
# 1. SCENARIO
# ---------------------------------------------------------------------------
# La parte scenario separa trend, stagionalità e residuo; la parte previsionale confronta metodi distinti.
def scomponi_serie(y, m=M, iterazioni=10):
    """
    Scomposizione moltiplicativa  y = T x S x R

        T = trend lineare (include il livello medio)
        S = indici stagionali mensili (media 1)
        R = residuo (rumore ed eventi non spiegati da T e S)

    Si stimano T e S per approssimazioni successive: il trend si calcola sulla serie
    destagionalizzata, gli indici sulla serie senza trend. In questo modo gli indici
    stagionali non assorbono il trend (errore della versione precedente).
    """
    # Validare i parametri PRIMA di usarli in range, modulo o dimensioni array:
    # un float non intero altrimenti genera TypeError poco informativi.
    if (not isinstance(m, (int, np.integer)) or isinstance(m, (bool, np.bool_)) or m < 2):
        raise ValueError("Il periodo stagionale m deve essere un intero >= 2.")
    if (not isinstance(iterazioni, (int, np.integer)) or isinstance(iterazioni, (bool, np.bool_))
            or iterazioni < 1):
        raise ValueError("Il numero di iterazioni deve essere un intero positivo.")
    y = np.asarray(y, dtype=float)
    if y.ndim != 1:
        raise ValueError("La serie domanda deve essere monodimensionale.")
    if len(y) < 2 * m:
        raise ValueError(f"La scomposizione richiede almeno {2 * m} osservazioni.")
    if not np.isfinite(y).all():
        raise ValueError("La serie domanda contiene valori mancanti o non finiti.")
    if np.any(y <= 0):
        raise ValueError("La scomposizione moltiplicativa richiede domanda strettamente positiva; correggere o documentare i mesi a zero.")
    t = np.arange(len(y))
    S = np.ones(len(y))
    indici = np.ones(m)
    for _ in range(iterazioni):
        b, a = np.polyfit(t, y / S, 1)
        T = a + b * t
        if not np.isfinite(T).all() or np.any(T <= 0):
            raise _TrendMoltiplicativoNonPositivo(
                "Il trend stimato non è strettamente positivo: la scomposizione moltiplicativa "
                "non è adatta a questa serie senza una diversa specificazione del modello."
            )
        rapporti = y / T
        indici = np.array([rapporti[t % m == k].mean() for k in range(m)])
        indici = indici / indici.mean()
        S = indici[t % m]
    b, a = np.polyfit(t, y / S, 1)
    T = a + b * t
    if not np.isfinite(T).all() or np.any(T <= 0):
        raise _TrendMoltiplicativoNonPositivo(
            "Il trend stimato non è strettamente positivo: la scomposizione moltiplicativa "
            "non è adatta a questa serie senza una diversa specificazione del modello."
        )
    R = y / (T * S)
    return {"trend": T, "stagionale": S, "residuo": R, "indici": indici}


def costruisci_scenario(comp, k_trend=1.0, k_stag=1.0, k_var=1.0):
    """
    Ricompone la domanda variando uno o più fattori.

    Con k = 1 per tutte e tre si ricostruisce la serie originale entro la
    tolleranza della virgola mobile. Le componenti non positive non vengono
    sostituite da un pavimento artificiale: lo scenario viene rifiutato con un
    messaggio esplicito se un moltiplicatore rende incompatibile una componente.
    Il trend viene scalato rispetto al livello medio, quindi cambiare k_trend
    modifica la pendenza ma non la domanda media.
    """
    _valida_fattori_scenario(k_trend, k_stag, k_var)
    try:
        T, S, R = (np.asarray(comp[nome], dtype=float) for nome in ("trend", "stagionale", "residuo"))
    except (KeyError, TypeError, ValueError) as errore:
        raise ValueError("La scomposizione deve contenere trend, stagionale e residuo numerici.") from errore
    if (T.ndim != 1 or T.size == 0 or S.shape != T.shape or R.shape != T.shape
            or not np.isfinite(T).all() or not np.isfinite(S).all() or not np.isfinite(R).all()
            or np.any(T <= 0) or np.any(S <= 0) or np.any(R <= 0)):
        raise ValueError("Le componenti dello scenario devono avere stessa lunghezza, valori finiti e positivi.")
    livello = T.mean()
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        T2 = livello + k_trend * (T - livello)
        S2 = 1 + k_stag * (S - 1)
        R2 = 1 + k_var * (R - 1)

        # Non sostituire componenti negative o domanda molto bassa con un
        # pavimento arbitrario: ciò deformerebbe silenziosamente lo scenario e
        # potrebbe persino violare l'invariante k_trend=k_stag=k_var=1 => y.
        # In caso di componenti non positive chiedere all'utente di ridurre il
        # moltiplicatore che le ha rese incompatibili con il modello.
        if not np.isfinite(T2).all() or np.any(T2 <= 0):
            raise ValueError(
                "L'intensità del trend rende non positivo il trend in alcuni mesi. "
                "Riduci il moltiplicatore del trend per mantenere una domanda ammissibile."
            )
        if not np.isfinite(S2).all() or np.any(S2 <= 0):
            raise ValueError(
                "L'intensità della stagionalità rende non positivo un indice stagionale. "
                "Riduci il moltiplicatore della stagionalità."
            )
        if not np.isfinite(R2).all() or np.any(R2 <= 0):
            raise ValueError(
                "La variabilità impostata rende non positivo un fattore residuo. "
                "Riduci il moltiplicatore della variabilità."
            )
        serie = T2 * S2 * R2
        # Il trend viene presentato nell'interfaccia come una modifica della
        # pendenza a parità di domanda media. La media di T resta invariata, ma
        # il prodotto T*S*R può cambiare leggermente per le interazioni fra
        # componenti. Quando k_trend cambia, normalizza la serie finale alla
        # media che si avrebbe con lo stesso k_stag/k_var e k_trend=1.
        # Così il controllo del trend non altera il volume medio, anche quando
        # stagionalità e residuo sono diversi dal caso base.
        if k_trend != 1:
            riferimento = T * S2 * R2
            if (not np.isfinite(riferimento).all() or np.any(riferimento <= 0)
                    or not np.isfinite(serie).all() or np.any(serie <= 0)):
                raise ValueError(
                    "Non è possibile normalizzare la domanda media con questi parametri; "
                    "riduci l'intensità di stagionalità o variabilità."
                )
            media_riferimento = float(np.mean(riferimento))
            media_corrente = float(np.mean(serie))
            if not np.isfinite(media_riferimento) or not np.isfinite(media_corrente) or media_corrente <= 0:
                raise ValueError("La domanda media dello scenario non è rappresentabile numericamente.")
            serie = serie * (media_riferimento / media_corrente)
    if not np.isfinite(serie).all() or np.any(serie <= 0):
        raise ValueError(
            "I parametri dello scenario generano valori non positivi o fuori dal campo numerico "
            "rappresentabile; riduci l'intensità dei parametri."
        )
    return serie


def descrivi_scenario(comp, k_trend=1.0, k_stag=1.0, k_var=1.0):
    """Sintesi in % delle tre caratteristiche dello scenario (per l'interfaccia)."""
    _valida_fattori_scenario(k_trend, k_stag, k_var)
    T = np.asarray(comp["trend"], dtype=float)
    S = np.asarray(comp["stagionale"], dtype=float)
    R = np.asarray(comp["residuo"], dtype=float)
    if (T.ndim != 1 or T.size < 2 or S.shape != T.shape or R.shape != T.shape
            or not np.isfinite(T).all() or not np.isfinite(S).all() or not np.isfinite(R).all()
            or np.any(T <= 0) or np.any(S <= 0) or np.any(R <= 0)):
        raise ValueError("Le componenti dello scenario devono avere stessa lunghezza, valori finiti e positivi.")
    pendenza = (T[-1] - T[0]) / (len(T) - 1)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        descrizione = {
            "crescita_annua": pendenza * 12 / T.mean() * k_trend * 100,
            "ampiezza_stagionale": (S.max() - S.min()) / 2 * k_stag * 100,
            "variabilita": R.std() * k_var * 100,
        }
    if not all(np.isfinite(valore) for valore in descrizione.values()):
        raise ValueError("I parametri generano statistiche di scenario non rappresentabili numericamente.")
    return descrizione


# ---------------------------------------------------------------------------
# 2. METODI PREVISIONALI
# Ogni funzione restituisce (f, futuro, parametri):
#   f[t]    = previsione a un passo per il mese t, calcolata SOLO con y[:t]
#             (NaN dove il metodo non è ancora utilizzabile)
#   futuro  = previsione dei prossimi h mesi dopo l'ultimo dato
# I parametri dei metodi (alfa, beta, gamma) sono stimati solo sui primi n_train mesi.
# ---------------------------------------------------------------------------
def _valida_input_previsione(y, n_train, h, nome_metodo, min_train=1, domanda_positiva=False):
    """Convalida gli argomenti comuni dei metodi prima di eseguire operazioni NumPy."""
    try:
        serie = np.asarray(y, dtype=float)
    except (TypeError, ValueError) as errore:
        raise ValueError(f"{nome_metodo}: la serie deve contenere valori numerici.") from errore
    if serie.ndim != 1 or serie.size == 0:
        raise ValueError(f"{nome_metodo}: la serie deve essere monodimensionale e non vuota.")
    if not np.isfinite(serie).all():
        raise ValueError(f"{nome_metodo}: la serie contiene valori mancanti o non finiti.")
    if np.any(serie < 0) or (domanda_positiva and np.any(serie <= 0)):
        dominio = "strettamente positiva" if domanda_positiva else "non negativa"
        raise ValueError(f"{nome_metodo}: la domanda deve essere {dominio}.")
    if (not isinstance(n_train, (int, np.integer)) or isinstance(n_train, (bool, np.bool_))
            or n_train < min_train or n_train > len(serie)):
        raise ValueError(
            f"{nome_metodo}: n_train deve essere un intero compreso tra {min_train} e {len(serie)}."
        )
    if (not isinstance(h, (int, np.integer)) or isinstance(h, (bool, np.bool_)) or h < 1):
        raise ValueError(f"{nome_metodo}: l'orizzonte h deve essere un intero positivo.")
    return serie


def _numero_finito(nome, valore):
    """Converte solo scalari numerici reali; evita TypeError interni su stringhe e array."""
    if isinstance(valore, (bool, np.bool_)) or not isinstance(
        valore, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"Il parametro {nome} deve essere un numero reale finito.")
    numero = float(valore)
    if not np.isfinite(numero):
        raise ValueError(f"Il parametro {nome} deve essere un numero reale finito.")
    return numero


def _valida_fattori_scenario(k_trend, k_stag, k_var):
    """I moltiplicatori dello scenario devono essere finiti e non negativi."""
    for nome, valore in (("k_trend", k_trend), ("k_stag", k_stag), ("k_var", k_var)):
        numerico = _numero_finito(nome, valore)
        if numerico < 0:
            raise ValueError(f"Il parametro {nome} deve essere non negativo.")


def _valida_output_previsione(nome_metodo, f, futuro, h, primo_indice_valido):
    """Respinge output numerici non rappresentabili senza vietare i NaN iniziali attesi.

    I NaN precedenti a ``primo_indice_valido`` rappresentano mesi per cui il metodo
    non dispone ancora della finestra minima per formulare una previsione a un passo.
    Da quel punto in poi, e per tutte le previsioni future, i valori devono essere finiti.
    """
    f = np.asarray(f, dtype=float)
    futuro = np.asarray(futuro, dtype=float)
    if f.ndim != 1 or futuro.shape != (h,):
        raise ValueError(f"{nome_metodo}: il modello ha restituito array con dimensioni inattese.")
    if (primo_indice_valido < 0 or primo_indice_valido > f.size
            or not np.isfinite(f[primo_indice_valido:]).all()
            or not np.isfinite(futuro).all()
            or np.isinf(f[:primo_indice_valido]).any()):
        raise ValueError(
            f"{nome_metodo}: la previsione non è rappresentabile numericamente per questi valori; "
            "riduci la scala dei dati o verifica la serie storica."
        )
    if np.any(f[primo_indice_valido:] < 0) or np.any(futuro < 0):
        raise ValueError(f"{nome_metodo}: il modello ha prodotto una previsione di domanda negativa.")
    return f, futuro


def prev_media_mobile(y, n_train, h, finestra=3):
    """Produce previsioni a un passo e una previsione futura costante usando la media degli ultimi `finestra` mesi disponibili. `n_train` delimita i dati utilizzabili per stimare il modello; `h` è il numero di mesi futuri richiesti. I valori iniziali non prevedibili restano NaN."""
    if (not isinstance(finestra, (int, np.integer)) or isinstance(finestra, (bool, np.bool_))
            or finestra < 1):
        raise ValueError("La finestra della media mobile deve essere un intero positivo.")
    y = _valida_input_previsione(y, n_train, h, "Media mobile", min_train=finestra)
    if finestra > len(y):
        raise ValueError("La finestra della media mobile non può superare la lunghezza della serie.")
    f = np.full(len(y), np.nan)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        for t in range(finestra, len(y)):
            f[t] = y[t - finestra:t].mean()
        futuro = np.full(h, y[-finestra:].mean())
    f, futuro = _valida_output_previsione("Media mobile", f, futuro, h, finestra)
    return f, futuro, {"finestra": finestra}


ALFA_SES = np.linspace(0.05, 0.95, 19)


def _ses_filtro(y, alfa):
    """Applica il filtro di smoothing esponenziale semplice. Ogni osservazione aggiorna il livello con peso `alfa`; valori più alti reagiscono maggiormente agli ultimi dati. Restituisce i livelli filtrati, senza scegliere il parametro."""
    f = np.full(len(y), np.nan)
    livello = y[0]
    for t in range(1, len(y)):
        f[t] = livello
        livello = livello + alfa * (y[t] - livello)
    return f, livello


def prev_ses(y, n_train, h):
    """Seleziona alfa minimizzando l’errore quadratico sui soli dati di addestramento, poi costruisce previsioni a un passo e future. Il futuro del modello SES è costante e pari all’ultimo livello stimato."""
    y = _valida_input_previsione(y, n_train, h, "Attenuazione esponenziale", min_train=2)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        sse = np.array([
            np.sum((y[1:n_train] - _ses_filtro(y[:n_train], a)[0][1:]) ** 2)
            for a in ALFA_SES
        ], dtype=float)
    parametri_validi = np.isfinite(sse)
    if not np.any(parametri_validi):
        raise ValueError(
            "Attenuazione esponenziale: nessun valore di alfa ha un errore rappresentabile numericamente; "
            "riduci la scala della domanda."
        )
    # Se qualche alfa provoca overflow, non deve invalidare gli altri candidati
    # che hanno una SSE finita e confrontabile.
    sse_scelta = np.where(parametri_validi, sse, np.inf)
    alfa = float(ALFA_SES[int(np.argmin(sse_scelta))])
    f, livello = _ses_filtro(y, alfa)
    futuro = np.full(h, livello)
    f, futuro = _valida_output_previsione("Attenuazione esponenziale", f, futuro, h, 1)
    return f, futuro, {"alfa": alfa}


def prev_regressione(y, n_train, h):
    """Regressione lineare sul tempo, ricalcolata a ogni mese con i soli dati passati."""
    y = _valida_input_previsione(y, n_train, h, "Regressione lineare", min_train=3)
    n = len(y)
    f = np.full(n, np.nan)
    try:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            for t in range(3, n):
                b, a = np.polyfit(np.arange(t), y[:t], 1)
                # Una domanda prevista non può essere negativa. Anche le previsioni
                # a un passo usate per valutare il test vanno troncate a zero.
                f[t] = max(0.0, a + b * t)
            b, a = np.polyfit(np.arange(n), y, 1)
            futuro = np.maximum(a + b * np.arange(n, n + h), 0)
    except np.linalg.LinAlgError as errore:
        raise ValueError(
            "Regressione lineare: la stima numerica non è riuscita per la scala o la forma dei dati."
        ) from errore
    f, futuro = _valida_output_previsione("Regressione lineare", f, futuro, h, 3)
    return f, futuro, {"pendenza_mensile": float(b)}


def prev_naive_stagionale(y, n_train, h, m=M):
    """Riferimento: la previsione di un mese è la domanda dello stesso mese dell'anno prima."""
    if (not isinstance(m, (int, np.integer)) or isinstance(m, (bool, np.bool_)) or m < 1):
        raise ValueError("Il periodo della naive stagionale m deve essere un intero positivo.")
    y = _valida_input_previsione(y, n_train, h, "Naive stagionale", min_train=m)
    if m > len(y):
        raise ValueError("Il periodo stagionale non può superare la lunghezza della serie.")
    n = len(y)
    f = np.full(n, np.nan)
    f[m:] = y[:-m]
    futuro = np.array([y[n - m + (i % m)] for i in range(h)])
    return f, futuro, {}


GRIGLIA_ALFA = np.array([0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8])
GRIGLIA_BETA = np.array([0.0, 0.01, 0.03, 0.06, 0.1, 0.2])
GRIGLIA_GAMMA = np.array([0.05, 0.1, 0.2, 0.3, 0.5, 0.7])


def _hw_stati_iniziali(y, m=M):
    """Inizializza livello, trend e stagionalità; usa un fallback per forti cali iniziali.

    La stima usuale tramite scomposizione viene mantenuta per i dati ordinari. Se la
    retta stimata sulle prime due stagioni attraversa lo zero (pur con domanda sempre
    positiva), la scomposizione moltiplicativa non è definita e si inizializzano gli
    indici dalle medie delle due stagioni e il trend dalla differenza dei livelli.
    """
    iniziali = np.asarray(y[:2 * m], dtype=float)
    if iniziali.ndim != 1 or len(iniziali) < 2 * m or not np.isfinite(iniziali).all() or np.any(iniziali <= 0):
        raise ValueError("Holt-Winters richiede almeno due stagioni iniziali finite e strettamente positive.")
    try:
        comp = scomponi_serie(iniziali, m=m)
        T = comp["trend"]
        return T[-1], (T[-1] - T[0]) / (2 * m - 1), comp["indici"].copy()
    except _TrendMoltiplicativoNonPositivo:
        # Il fallback è ammesso solo per questa condizione matematica specifica;
        # gli altri ValueError restano errori reali e vengono propagati.
        pass

    prima, seconda = iniziali[:m], iniziali[m:2 * m]
    profilo_stagionale = (prima + seconda) / 2
    indici = profilo_stagionale / profilo_stagionale.mean()
    livello_prima = float(np.mean(prima / indici))
    livello_seconda = float(np.mean(seconda / indici))
    livello = max(livello_seconda, np.finfo(float).tiny)
    trend = (livello_seconda - livello_prima) / m
    # Impedisce che il primo livello+trend sia nullo/negativo e destabilizzi
    # gli aggiornamenti moltiplicativi successivi.
    trend = max(trend, -0.9 * livello)
    return livello, trend, indici.copy()


def _hw_filtro(y, alfa, beta, gamma, m=M):
    """
    Holt-Winters moltiplicativo: livello + trend additivo + stagionalità moltiplicativa.

        previsione:   f[t] = (l + b) * s[t mod m]
        livello:      l = alfa * y/s + (1 - alfa) * (l + b)
        trend:        b = beta * (l_nuovo - l) + (1 - beta) * b
        stagionalità: s = gamma * y/(l + b) + (1 - gamma) * s

    alfa, beta, gamma sono array di lunghezza P: si provano tutte le combinazioni
    in parallelo (vettorizzazione numpy). Restituisce le previsioni a un passo
    (n x P) e gli stati finali.
    """
    y = np.asarray(y, dtype=float)
    n, P = len(y), len(alfa)
    livello0, trend0, s0 = _hw_stati_iniziali(y, m)
    l = np.full(P, livello0)
    b = np.full(P, trend0)
    s = np.tile(s0[:, None], (1, P))
    f = np.full((n, P), np.nan)
    # Il livello e il trend hanno le unità della domanda. Un pavimento assoluto
    # (es. 1e-6 cartoni) rende il modello dipendente dall'unità di misura e può
    # dominare una serie valida espressa su scala piccola. Usa invece una soglia
    # relativa alla scala dei dati, con il minimo numerico come protezione finale.
    scala_domanda = float(np.max(np.abs(y)))
    pavimento_base = max(float(np.nextafter(0.0, 1.0)), scala_domanda * np.finfo(float).eps)
    for t in range(2 * m, n):
        k = t % m
        base = np.maximum(l + b, pavimento_base)
        # Gli indici stagionali sono rapporti adimensionali: il pavimento fisso 1e-3
        # alterava serie valide con un mese molto debole (per esempio S=1e-4).
        # Usa solo il minimo normale float come protezione contro divisioni per zero;
        # se il rapporto risultante non è rappresentabile, la selezione/output testati
        # più avanti rifiutano esplicitamente il caso anziché deformare l'indice.
        sk = np.maximum(s[k], np.finfo(float).tiny)
        f[t] = base * sk
        l_nuovo = alfa * y[t] / sk + (1 - alfa) * base
        b = beta * (l_nuovo - l) + (1 - beta) * b
        # Mantiene positiva la base livello+trend richiesta dal modello
        # moltiplicativo ed evita indici stagionali enormi se la serie cala rapidamente.
        b = np.maximum(b, -0.95 * l_nuovo)
        s[k] = gamma * y[t] / base + (1 - gamma) * sk
        l = l_nuovo
    return f, (l, b, s)


def prev_holt_winters(y, n_train, h, m=M):
    """Cerca i parametri Holt–Winters nella griglia predefinita valutando l’errore sul solo training. Con i parametri migliori produce previsioni a un passo e per `h` mesi, mantenendo separata la fase di selezione da quella di valutazione."""
    if (not isinstance(m, (int, np.integer)) or isinstance(m, (bool, np.bool_)) or m < 2):
        raise ValueError("Il periodo stagionale di Holt-Winters deve essere un intero >= 2.")
    y = _valida_input_previsione(
        y, n_train, h, "Holt-Winters moltiplicativo", min_train=3 * m, domanda_positiva=True
    )
    n = len(y)
    A, B, G = (g.ravel() for g in np.meshgrid(GRIGLIA_ALFA, GRIGLIA_BETA, GRIGLIA_GAMMA, indexing="ij"))
    # i parametri migliori si scelgono guardando SOLO i mesi di addestramento
    try:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            f_train, _ = _hw_filtro(y[:n_train], A, B, G, m=m)
            # Sommare solo i mesi effettivamente previsti evita che i NaN di
            # inizializzazione partecipino al calcolo dell'errore.
            errori = y[2 * m:n_train, None] - f_train[2 * m:n_train]
            sse = np.sum(errori ** 2, axis=0)
    except np.linalg.LinAlgError as errore:
        raise ValueError(
            "Holt-Winters: la stima numerica non è riuscita per la scala o la forma dei dati."
        ) from errore
    parametri_validi = np.isfinite(sse)
    if not np.any(parametri_validi):
        raise ValueError(
            "Holt-Winters: nessuna combinazione di parametri ha un errore rappresentabile numericamente; "
            "riduci la scala della domanda."
        )
    sse_scelta = np.where(parametri_validi, sse, np.inf)
    i = int(np.argmin(sse_scelta))
    # poi il filtro scorre su tutti i dati aggiornando gli stati, senza ristimare i parametri
    try:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            f, (l, b, s) = _hw_filtro(y, A[i:i + 1], B[i:i + 1], G[i:i + 1], m=m)
            futuro = np.array([(l[0] + (j + 1) * b[0]) * s[(n + j) % m, 0] for j in range(h)])
    except np.linalg.LinAlgError as errore:
        raise ValueError(
            "Holt-Winters: il filtro non è riuscito per la scala o la forma dei dati."
        ) from errore
    futuro = np.maximum(futuro, 0)
    f, futuro = _valida_output_previsione("Holt-Winters", f[:, 0], futuro, h, 2 * m)
    parametri = {"alfa": float(A[i]), "beta": float(B[i]), "gamma": float(G[i])}
    return f, futuro, parametri


METODI = {
    "mm": "Media mobile (3 mesi)",
    "ses": "Attenuazione esponenziale",
    "reg": "Regressione lineare",
    "hw": "Holt-Winters moltiplicativo",
    "sn": "Naive stagionale (riferimento)",
}
FUNZIONI = {
    "mm": prev_media_mobile,
    "ses": prev_ses,
    "reg": prev_regressione,
    "hw": prev_holt_winters,
    "sn": prev_naive_stagionale,
}
CRITERI = ["RMSE", "MAE", "MAPE %", "MASE"]


def scala_mase_stagionale(addestramento, periodo=M):
    """Restituisce la scala del MASE stagionale dal solo campione di training.

    Il denominatore è l'errore assoluto medio del naive stagionale sul training:
    mean(|y[t] - y[t-periodo]|). Un valore nullo rende il MASE non definito.
    """
    train = np.asarray(addestramento, dtype=float)
    if train.ndim != 1 or not np.isfinite(train).all():
        raise ValueError("Il training per il MASE deve essere monodimensionale e finito.")
    if (not isinstance(periodo, (int, np.integer)) or isinstance(periodo, (bool, np.bool_))
            or periodo < 1 or train.size <= periodo):
        raise ValueError("Per il MASE servono più osservazioni di training del periodo stagionale.")
    with np.errstate(over="ignore", invalid="ignore"):
        scala = float(np.mean(np.abs(train[periodo:] - train[:-periodo])))
    if not np.isfinite(scala):
        raise ValueError("La scala stagionale del MASE non è rappresentabile numericamente.")
    return scala


def metriche_errore(reale, previsto, scala_mase=None):
    """Calcola MAE, RMSE, MAPE, MASE e Bias con controlli sugli input.

    Il MAPE è definito soltanto quando la domanda reale è positiva. I periodi
    a domanda nulla restano nelle metriche in cartoni ma sono esclusi dal MAPE.
    Il MASE usa una scala di riferimento stagionale calcolata esclusivamente
    sul training; se la scala non è disponibile o è nulla, restituisce NaN.
    """
    reale = np.asarray(reale, dtype=float)
    previsto = np.asarray(previsto, dtype=float)
    if reale.ndim != 1 or previsto.ndim != 1:
        raise ValueError("Valori reali e previsti devono essere array monodimensionali.")
    if reale.size == 0 or reale.shape != previsto.shape:
        raise ValueError("Valori reali e previsti devono avere la stessa lunghezza non nulla.")
    if not np.isfinite(reale).all() or not np.isfinite(previsto).all():
        raise ValueError("Valori reali e previsti devono essere tutti finiti.")
    if np.any(reale < 0):
        raise ValueError("La domanda reale non può contenere valori negativi.")
    if np.any(previsto < 0):
        raise ValueError("Le previsioni di domanda non possono contenere valori negativi.")

    # Le osservazioni possono essere finite individualmente ma troppo grandi per
    # le operazioni successive (quadrati, somme o rapporti). Evita di restituire
    # metriche inf/NaN silenziose in questi casi numericamente non rappresentabili.
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        e = previsto - reale
        mape_validi = reale > 0
        mape = (
            float(np.mean(np.abs(e[mape_validi] / reale[mape_validi])) * 100)
            if np.any(mape_validi) else float("nan")
        )
        mae = float(np.mean(np.abs(e)))
        rmse = float(np.sqrt(np.mean(e ** 2)))
        bias = float(np.mean(e))
        mase = (float(mae / scala_mase)
                if scala_mase is not None and np.isfinite(scala_mase) and scala_mase > 0
                else float("nan"))
    for nome, valore in (("MAE", mae), ("RMSE", rmse), ("Bias", bias)):
        if not np.isfinite(valore):
            raise ValueError(f"La metrica {nome} non è rappresentabile con questi valori numerici.")
    if np.any(mape_validi) and not np.isfinite(mape):
        raise ValueError("Il MAPE non è rappresentabile con questi valori numerici.")
    return {
        "MAE": mae,
        "RMSE": rmse,
        "MAPE %": mape,
        "N MAPE": int(np.count_nonzero(mape_validi)),
        "MASE": mase,
        "Bias": bias,
    }


def esegui_previsioni(y, n_test, h=ORIZZONTE):
    """
    Applica i 5 metodi. Valutazione: gli ultimi `n_test` mesi sono la finestra di test,
    uguale per tutti i metodi; ogni mese è previsto a un passo usando solo i mesi precedenti.
    """
    y = np.asarray(y, dtype=float)
    if y.ndim != 1 or not np.isfinite(y).all():
        raise ValueError("La serie domanda deve essere monodimensionale e contenere valori finiti.")
    if np.any(y <= 0):
        raise ValueError(
            "La batteria di metodi include Holt-Winters moltiplicativo e richiede domanda strettamente positiva. "
            "Per serie con mesi a zero serve una diversa specificazione del modello."
        )
    if (not isinstance(n_test, (int, np.integer)) or isinstance(n_test, (bool, np.bool_))
            or n_test < 1 or n_test > len(y) - 3 * M):
        raise ValueError(f"n_test non valido: servono almeno {3 * M} mesi di addestramento e almeno 1 mese di test.")
    if (not isinstance(h, (int, np.integer)) or isinstance(h, (bool, np.bool_)) or h < 1):
        raise ValueError("L'orizzonte di previsione h deve essere un intero positivo.")
    n_train = len(y) - n_test
    scala_mase = scala_mase_stagionale(y[:n_train], M)
    risultati = {}
    for chiave, funzione in FUNZIONI.items():
        f, futuro, parametri = funzione(y, n_train, h)
        f = np.asarray(f, dtype=float)
        futuro = np.asarray(futuro, dtype=float)
        if f.shape != y.shape or futuro.shape != (h,):
            raise ValueError(f"Il metodo '{chiave}' ha restituito array con dimensioni inattese.")
        if np.isinf(f).any() or not np.isfinite(f[n_train:]).all():
            raise ValueError(f"Il metodo '{chiave}' non ha previsioni finite per tutta la finestra di test.")
        if not np.isfinite(futuro).all():
            raise ValueError(f"Il metodo '{chiave}' ha prodotto previsioni future non finite.")
        risultati[chiave] = {
            "prev": f,
            "futuro": futuro,
            "parametri": parametri,
            "metriche": metriche_errore(y[n_train:], f[n_train:], scala_mase),
        }
    return risultati


def metodo_migliore(risultati, criterio="RMSE"):
    """Restituisce il metodo con la metrica finita più bassa; segnala metriche non definibili."""
    if not risultati:
        raise ValueError("Non ci sono risultati previsionali da confrontare.")
    if criterio not in CRITERI:
        raise ValueError(f"Criterio non riconosciuto: {criterio!r}. Scegliere tra {CRITERI}.")
    validi = {
        metodo: valori["metriche"][criterio]
        for metodo, valori in risultati.items()
        if criterio in valori.get("metriche", {})
        and np.isfinite(valori["metriche"][criterio])
    }
    if not validi:
        raise ValueError(
            f"La metrica {criterio} non è definita su nessun metodo per questi dati. "
            "Per MAPE servono almeno un periodo con domanda reale positiva; in alternativa scegliere MAE o RMSE."
        )
    return min(validi, key=validi.get)


def validazione_temporale(y, orizzonte=6, train_minimo=36, passo=6):
    """Valutazione rolling-origin a orizzonte fisso, senza usare dati futuri.

    A ogni origine si addestrano i metodi esclusivamente sui dati precedenti e si
    prevedono i successivi ``orizzonte`` mesi senza aggiornare il modello con i
    valori reali del blocco di test. Le origini avanzano di ``passo`` mesi.

    Restituisce:
      - ``folds``: metriche di ciascun blocco e vincitore per criterio;
      - ``riepilogo``: media, deviazione standard e numero di vittorie per metodo.

    Per Holt-Winters servono almeno 36 mesi iniziali. Se i dati non bastano per
    almeno due origini, viene sollevato ValueError invece di dare un risultato
    apparentemente robusto basato su un solo test.
    """
    y = np.asarray(y, dtype=float)
    if y.ndim != 1 or not np.isfinite(y).all():
        raise ValueError("La serie deve essere monodimensionale e contenere solo valori finiti.")
    if np.any(y <= 0):
        raise ValueError(
            "La validazione che include Holt-Winters moltiplicativo richiede domanda strettamente positiva."
        )
    if (not isinstance(orizzonte, (int, np.integer)) or isinstance(orizzonte, (bool, np.bool_)) or orizzonte < 1
            or not isinstance(train_minimo, (int, np.integer)) or isinstance(train_minimo, (bool, np.bool_)) or train_minimo < 3 * M
            or not isinstance(passo, (int, np.integer)) or isinstance(passo, (bool, np.bool_)) or passo < 1):
        raise ValueError(
            f"Parametri non validi: orizzonte e passo devono essere interi positivi; "
            f"train_minimo deve essere almeno {3 * M} mesi per Holt-Winters."
        )
    origini = list(range(train_minimo, len(y) - orizzonte + 1, passo))
    if len(origini) < 2:
        raise ValueError(
            f"Servono almeno due finestre temporali: con training minimo {train_minimo}, "
            f"orizzonte {orizzonte} e passo {passo}, la serie è troppo corta."
        )

    folds = []
    metriche_per_metodo = {k: [] for k in FUNZIONI}
    reali_per_metodo = {k: [] for k in FUNZIONI}
    previsti_per_metodo = {k: [] for k in FUNZIONI}
    vittorie = {criterio: {k: 0 for k in FUNZIONI} for criterio in CRITERI}
    for numero, origine in enumerate(origini, start=1):
        train = y[:origine]
        reale = y[origine:origine + orizzonte]
        metriche_fold = {}
        scala_mase = scala_mase_stagionale(train, M)
        for chiave, funzione in FUNZIONI.items():
            _, futuro, _ = funzione(train, len(train), orizzonte)
            metriche = metriche_errore(reale, futuro, scala_mase)
            metriche_fold[chiave] = metriche
            metriche_per_metodo[chiave].append(metriche)
            reali_per_metodo[chiave].append(reale.copy())
            previsti_per_metodo[chiave].append(np.asarray(futuro, dtype=float).copy())
        vincitori = {}
        for criterio in CRITERI:
            candidati = {
                k: metriche_fold[k][criterio]
                for k in FUNZIONI
                if np.isfinite(metriche_fold[k][criterio])
            }
            vincitore = min(candidati, key=candidati.get) if candidati else None
            if vincitore is not None:
                vittorie[criterio][vincitore] += 1
            vincitori[criterio] = vincitore
        folds.append({
            "fold": numero,
            "train_mesi": origine,
            "inizio_test": origine,
            "fine_test_esclusa": origine + orizzonte,
            "metriche": metriche_fold,
            "vincitori": vincitori,
        })

    riepilogo = {}
    for chiave, lista in metriche_per_metodo.items():
        riepilogo[chiave] = {}
        # Le metriche di errore sono aggregate su tutte le osservazioni validate,
        # così RMSE e MAE restano distinti anche nella CV one-step. Il MASE è la
        # media dei MASE per fold, ciascuna calcolata sul relativo training.
        reali_completi = np.concatenate(reali_per_metodo[chiave])
        previsti_completi = np.concatenate(previsti_per_metodo[chiave])
        aggregate = metriche_errore(reali_completi, previsti_completi)
        for criterio_errore in ("MAE", "RMSE", "MAPE %", "Bias"):
            riepilogo[chiave][f"{criterio_errore} medio"] = aggregate[criterio_errore]
            valori_fold = np.array([m[criterio_errore] for m in lista], dtype=float)
            finiti = valori_fold[np.isfinite(valori_fold)]
            riepilogo[chiave][f"{criterio_errore} std"] = (
                float(finiti.std(ddof=1)) if finiti.size > 1
                else (0.0 if finiti.size == 1 else float("nan"))
            )
        valori_mase = np.array([m["MASE"] for m in lista], dtype=float)
        mase_finiti = valori_mase[np.isfinite(valori_mase)]
        riepilogo[chiave]["MASE medio"] = float(mase_finiti.mean()) if mase_finiti.size else float("nan")
        riepilogo[chiave]["MASE std"] = (
            float(mase_finiti.std(ddof=1)) if mase_finiti.size > 1
            else (0.0 if mase_finiti.size == 1 else float("nan"))
        )
        for criterio in CRITERI:
            riepilogo[chiave][f"Vittorie {criterio}"] = vittorie[criterio][chiave]
        riepilogo[chiave]["Numero finestre"] = len(folds)
    return {"folds": folds, "riepilogo": riepilogo, "orizzonte": orizzonte, "origini": origini}


# ---------------------------------------------------------------------------
# 3. SCORTE
# ---------------------------------------------------------------------------
def profilo_scorta_anticipata(previsione):
    """
    Piano di produzione livellato sul trend previsto: si produce lungo la retta
    interpolante della previsione, senza inseguire la stagionalità. La differenza
    cumulata (produzione - domanda prevista), riportata a zero nel suo punto più basso,
    è la scorta che serve accumulare in anticipo per coprire i picchi stagionali.

    I calcoli intermedi sono effettuati su una domanda normalizzata alla sua scala
    massima: ciò evita overflow nella regressione e rende la tolleranza del profilo
    proporzionale all'unità di misura, anziché imporre un limite assoluto.
    """
    F = np.asarray(previsione, dtype=float)
    if F.ndim != 1 or F.size < 2 or not np.isfinite(F).all():
        raise ValueError("La previsione per le scorte anticipate deve contenere almeno due valori finiti.")
    if np.any(F < 0):
        raise ValueError("La previsione della domanda non può contenere valori negativi.")
    scala = float(np.max(F))
    if scala == 0.0:
        return np.zeros_like(F), np.zeros_like(F)

    # Normalizzare prima della regressione previene overflow/somme non finite
    # anche quando ogni osservazione, presa singolarmente, è un float finito.
    Fn = F / scala
    k = np.arange(len(Fn))
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        b, a = np.polyfit(k, Fn, 1)
        produzione_lineare = a + b * k
        produzione_n = produzione_lineare.copy()
        if np.any(produzione_n < 0):
            # Un piano fisico non può avere produzione negativa. Si azzerano i mesi
            # impossibili e si riscalano i rimanenti per conservare il volume totale.
            produzione_n = np.maximum(produzione_n, 0.0)
            totale_produzione = float(produzione_n.sum())
            totale_domanda = float(Fn.sum())
            if totale_domanda > 0 and totale_produzione > 0:
                produzione_n *= totale_domanda / totale_produzione
            elif totale_domanda > 0:
                produzione_n[:] = totale_domanda / len(Fn)
        cumulato = np.cumsum(produzione_n - Fn)
        profilo_n = cumulato - cumulato.min()
        # Soglia relativa alla scala normalizzata: preserva i profili anche se
        # le unità originali sono piccole (es. milioni di cartoni).
        profilo_n[profilo_n < 1e-9] = 0.0
        produzione = produzione_n * scala
        profilo = profilo_n * scala

    if not np.isfinite(produzione).all() or not np.isfinite(profilo).all():
        raise ValueError(
            "Il profilo di scorta anticipata non è rappresentabile numericamente per questa scala di domanda."
        )
    return produzione, profilo


# Le formule di scorta sono stime aggregate: interpretarle insieme alle ipotesi su domanda e lead time.
def calcola_scorte(previsione, sigma_errore, lead_time_sett, riordino_sett, livello_servizio):
    """
    Politica ipotizzata: revisione periodica ogni T, consegna dopo il lead time L.

        Cicliche   = D * T / 2              (quantità d'ordine Q = D * T, consumata linearmente)
        Sicurezza  = z * sigma_e * sqrt(L + T)   (copre L + T: periodo di riordino + attesa della consegna)
        Pipeline   = D * L                  (merce ordinata e non ancora arrivata)
        Anticipate = media del profilo di accumulo stagionale (vedi profilo_scorta_anticipata)

    D = domanda media PREVISTA nei prossimi mesi (non lo storico).
    sigma_e = RMSE dell'errore di previsione del metodo scelto, sulla finestra di test
    (mensile); si assume che gli errori di mesi diversi siano indipendenti.
    """
    previsione = np.asarray(previsione, dtype=float)
    if previsione.ndim != 1 or previsione.size < 2 or not np.isfinite(previsione).all():
        raise ValueError("La previsione deve contenere almeno due valori finiti.")
    if np.any(previsione < 0):
        raise ValueError("La previsione della domanda non può contenere valori negativi.")
    sigma_errore = _numero_finito("sigma_errore", sigma_errore)
    lead_time_sett = _numero_finito("lead_time_sett", lead_time_sett)
    riordino_sett = _numero_finito("riordino_sett", riordino_sett)
    livello_servizio = _numero_finito("livello_servizio", livello_servizio)
    if sigma_errore < 0:
        raise ValueError("L'errore di previsione sigma deve essere non negativo.")
    if lead_time_sett <= 0:
        raise ValueError("Il lead time deve essere maggiore di zero.")
    if riordino_sett <= 0:
        raise ValueError("L'intervallo di riordino deve essere maggiore di zero.")
    if not 0.5 <= livello_servizio < 1:
        raise ValueError(
            "Il livello di servizio deve essere compreso tra 0,5 (50%) incluso e 1 (100%) escluso; "
            "valori inferiori produrrebbero una scorta di sicurezza negativa."
        )

    L = lead_time_sett / SETTIMANE_PER_MESE
    T = riordino_sett / SETTIMANE_PER_MESE
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        D = float(np.mean(previsione))
    if not np.isfinite(D):
        raise ValueError("La domanda media prevista non è rappresentabile con questi valori numerici.")
    if D <= 0:
        raise ValueError("La domanda media prevista è zero: non è possibile calcolare i giorni di copertura.")
    z = NormalDist().inv_cdf(livello_servizio)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        produzione, profilo = profilo_scorta_anticipata(previsione)
        cicliche = D * T / 2
        sicurezza = z * sigma_errore * np.sqrt(L + T)
        pipeline = D * L
        anticipate = float(profilo.mean())
        magazzino = cicliche + sicurezza + anticipate
        sistema = magazzino + pipeline
        giorni_copertura = magazzino / (D / 30.4)
        picco_anticipate = float(profilo.max())
    scalari = (D, z, cicliche, sicurezza, pipeline, anticipate, magazzino, sistema, giorni_copertura, picco_anticipate)
    if not all(np.isfinite(valore) for valore in scalari) or not np.isfinite(produzione).all() or not np.isfinite(profilo).all():
        raise ValueError(
            "Il calcolo delle scorte ha prodotto valori fuori dal campo numerico rappresentabile; "
            "verifica domanda, errore di previsione e parametri logistici."
        )
    return {
        "domanda_media": D,
        "z": z,
        "L_mesi": L,
        "T_mesi": T,
        "cicliche": cicliche,
        "sicurezza": sicurezza,
        "anticipate": anticipate,
        "pipeline": pipeline,
        "picco_anticipate": picco_anticipate,
        "magazzino": magazzino,  # cicliche + sicurezza + anticipate (merce nel magazzino)
        "sistema": sistema,  # include la merce in viaggio
        "giorni_copertura": giorni_copertura,
        "produzione": produzione,
        "profilo": profilo,
    }


# ---------------------------------------------------------------------------
# Funzione di comodo: scenario + previsioni
# ---------------------------------------------------------------------------
@lru_cache(maxsize=256)
def _validazione_selezione_cache(serie_pre_test_tuple):
    """Memorizza la validazione costosa per una precisa serie pre-test immutabile."""
    serie_pre_test = np.asarray(serie_pre_test_tuple, dtype=float)
    return validazione_temporale(
        serie_pre_test, orizzonte=1, train_minimo=3 * M, passo=1
    )


def analizza_serie(y_base, k_trend, k_stag, k_var, n_test, h=ORIZZONTE, criterio="RMSE"):
    """Costruisce lo scenario, seleziona il metodo prima del test e valuta sul test finale.

    La selezione usa origini rolling one-step esclusivamente nel periodo precedente
    al test finale. Il test resta così un blocco indipendente per la valutazione dei
    metodi e per la stima descrittiva dell'errore usato nella scorta di sicurezza.
    """
    comp = scomponi_serie(y_base)
    # Nel caso base conserva esattamente i dati letti, senza errori di ricomposizione.
    _valida_fattori_scenario(k_trend, k_stag, k_var)
    if (k_trend, k_stag, k_var) == (1.0, 1.0, 1.0):
        y = np.array(y_base, dtype=float, copy=True)
    else:
        # Simulazione retrospettiva con componenti stimate sulla storia completa.
        y = costruisci_scenario(comp, k_trend, k_stag, k_var)
    # La dashboard riserva almeno sei origini one-step alla selezione:
    # 36 mesi per inizializzare Holt-Winters + 6 mesi validati + test finale.
    origini_minime = 6
    if (not isinstance(n_test, (int, np.integer)) or isinstance(n_test, (bool, np.bool_))
            or n_test < 1 or n_test > len(y) - (3 * M + origini_minime)):
        raise ValueError(
            f"n_test non valido: servono almeno {3 * M} mesi di training iniziale "
            f"e {origini_minime} origini one-step di selezione prima del test finale."
        )
    if criterio not in CRITERI:
        raise ValueError(f"Criterio non riconosciuto: {criterio!r}. Scegliere tra {CRITERI}.")
    n_train = len(y) - n_test
    # La validazione vede soltanto il prefisso pre-test. Ogni origine prevede
    # un mese, coerentemente con il test finale one-step e con l'aggiornamento
    # dello stato quando il valore reale diventa disponibile.
    validazione = _validazione_selezione_cache(tuple(y[:n_train].tolist()))
    risultati = esegui_previsioni(y, n_test, h)
    riepilogo_selezione = {
        chiave: {"metriche": {criterio: valori[f"{criterio} medio"]}}
        for chiave, valori in validazione["riepilogo"].items()
    }
    metodo_selezionato = metodo_migliore(riepilogo_selezione, criterio)
    return {
        "serie": y,
        "caratteristiche": descrivi_scenario(comp, k_trend, k_stag, k_var),
        "risultati": risultati,
        "validazione_selezione": deepcopy(validazione),
        "metodo_selezionato": metodo_selezionato,
        "criterio_selezione": criterio,
    }
