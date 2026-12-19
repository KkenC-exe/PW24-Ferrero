"""Schede esplicative del metodo e dei limiti del progetto."""

import modelli as md
from genera_dati import ARTICOLI, UNITA


def mostra_metodo_limiti(st, *, df, n_test):
    st.markdown("### Dal dato alla decisione")
    st.caption(
        "Il percorso della dashboard: costruzione della domanda, simulazione degli scenari, "
        "confronto delle previsioni e stima delle scorte."
    )

    # Riepilogo immediato del perimetro: pochi numeri aiutano a orientare la lettura.
    # Le schede delle sezioni 1-4 usano altezze comuni all'interno di ogni riga:
    # si ottiene un allineamento visivo senza imporre 600 px a contenuti molto brevi.
    riepilogo = st.columns(4)
    valori_riepilogo = [
        ("Periodo osservato", f"{len(df)} mesi", f"{df['data'].min():%m/%Y} – {df['data'].max():%m/%Y}"),
        ("Articoli", "4", "Quattro profili di domanda sintetici"),
        ("Metodi previsivi", "5", "Confrontati sullo stesso periodo di test"),
        ("Orizzonte futuro", f"{md.ORIZZONTE} mesi", "Usato anche per il calcolo delle scorte"),
    ]
    for col, (etichetta, valore, dettaglio) in zip(riepilogo, valori_riepilogo):
        with col:
            with st.container(border=True, height=150):
                st.metric(etichetta, valore)
                st.caption(dettaglio)

    st.divider()
    st.markdown("#### 1. Dati e perimetro")
    st.markdown(
        f"Le serie sono **sintetiche** e coprono {len(df)} mesi, da "
        f"**{df['data'].min():%m/%Y}** a **{df['data'].max():%m/%Y}**. "
        f"L'unità è il **{UNITA}**. Il caso rappresentato è un centro distributivo regionale ipotetico: "
        "la domanda è quella della grande distribuzione organizzata e dei grossisti serviti dal centro, "
        "non le vendite ai consumatori finali."
    )
    st.latex(
        r"Y_t = \text{Livello}_t \cdot \text{Trend}_t \cdot "
        r"\text{Stagionalita}_t \cdot \text{Pasqua}_t \cdot "
        r"\text{Promozioni}_t \cdot \text{Rumore}_t"
    )
    st.markdown("**Profili utilizzati per i quattro articoli**")
    prodotti_descritti = [
        ("Nutella", ARTICOLI["Nutella"]["ipotesi"]),
        ("Kinder Bueno", ARTICOLI["Kinder_Bueno"]["ipotesi"]),
        ("Ferrero Rocher", ARTICOLI["Ferrero_Rocher"]["ipotesi"]),
        ("Ovetti Kinder Sorpresa", ARTICOLI["Ovetti_Kinder"]["ipotesi"]),
    ]
    for col, (nome, descrizione) in zip(st.columns(4), prodotti_descritti):
        with col:
            with st.container(border=True, height=165):
                st.markdown(f"**{nome}**")
                st.caption(descrizione)

    st.caption(
        "La generazione parte da livello, trend, stagionalità, effetto della Pasqua mobile, "
        "promozioni e rumore casuale. Crescita, indici stagionali, promozioni e variabilità "
        "sono ipotesi documentate in `genera_dati.py`, non osservazioni aziendali."
    )

    st.divider()
    st.markdown("#### 2. Scomposizione e scenari")
    st.markdown(
        "Per costruire gli scenari, ogni serie viene scomposta in trend, stagionalità e residuo:"
    )
    st.latex(r"Y_t = T_t \cdot S_t \cdot R_t")
    st.markdown(
        "Il **residuo** raccoglie gli scostamenti non spiegati da trend e stagionalità. "
        "Può quindi contenere rumore, promozioni ed effetti della Pasqua mobile che non sono "
        "separati come variabili esplicative nella scomposizione."
    )
    controlli_scenario = [
        (
            "Trend",
            "0–3 · passo 0,1",
            "0 elimina la crescita o decrescita; 1 mantiene quella originaria; valori superiori "
            "ne amplificano la pendenza. La domanda media viene mantenuta costante.",
        ),
        (
            "Stagionalità",
            "0–2 · passo 0,1",
            "0 elimina le oscillazioni stagionali; 1 mantiene il profilo dei dati; valori superiori "
            "ne aumentano l'ampiezza.",
        ),
        (
            "Residuo",
            "0–3 · passo 0,05",
            "0 elimina gli scostamenti residui; 1 mantiene quelli originali; valori superiori "
            "li amplificano. Il residuo non coincide soltanto con il rumore casuale.",
        ),
    ]
    for col, (nome, intervallo, descrizione) in zip(st.columns(3), controlli_scenario):
        with col:
            with st.container(border=True, height=250):
                st.markdown(f"**{nome}**")
                st.metric("Intervallo del controllo", intervallo)
                st.caption(descrizione)
    st.caption(
        "Con tutti e tre i controlli a 1 si ricostruisce la serie originale. "
        "Il controllo del trend modifica la pendenza senza cambiare la domanda media dello scenario "
        "a parità delle altre impostazioni."
    )

    st.divider()
    st.markdown("#### 3. Previsioni e validazione")
    metodi_descritti = [
        ("Media mobile", "Media degli ultimi 3 mesi disponibili."),
        (
            "Attenuazione esponenziale",
            "Aggiorna il livello dando un peso α alle osservazioni più recenti.",
        ),
        (
            "Regressione lineare",
            "Ricalcola la retta a ogni mese usando tutti i dati osservati fino al mese precedente.",
        ),
        (
            "Holt-Winters moltiplicativo",
            "Aggiorna livello e trend e descrive la stagionalità con indici moltiplicativi.",
        ),
        (
            "Naive stagionale",
            "Usa come previsione il valore dello stesso mese dell'anno precedente; è il riferimento semplice.",
        ),
    ]
    for col, (nome, descrizione) in zip(st.columns(3), metodi_descritti[:3]):
        with col:
            with st.container(border=True, height=180):
                st.markdown(f"**{nome}**")
                st.caption(descrizione)
    for col, (nome, descrizione) in zip(st.columns(2), metodi_descritti[3:]):
        with col:
            with st.container(border=True, height=180):
                st.markdown(f"**{nome}**")
                st.caption(descrizione)

    dati_test = st.columns(3)
    parametri_test = [
        ("Addestramento", f"{len(df) - n_test} mesi", "Dati precedenti alla finestra di test"),
        ("Test", f"{n_test} mesi", "Ultimi mesi selezionabili dalla barra laterale; default 12"),
        ("Holt-Winters", "36 mesi minimi", "Tre stagioni annuali per inizializzare il modello"),
    ]
    for col, (etichetta, valore, dettaglio) in zip(dati_test, parametri_test):
        with col:
            with st.container(border=True, height=170):
                st.metric(etichetta, valore)
                st.caption(dettaglio)

    st.markdown(
        "Nel test principale ogni previsione è **a un passo**: per il mese t si usano soltanto "
        "le osservazioni disponibili fino a t−1. Quando il valore reale del mese diventa disponibile, "
        "lo stato del modello viene aggiornato per formulare la previsione del mese successivo. "
        "La regressione ricalcola la retta su una finestra crescente; per attenuazione esponenziale "
        "e Holt-Winters i parametri vengono invece scelti solo sul training e poi mantenuti fissi, "
        "mentre gli stati si aggiornano con i valori osservati."
    )
    st.markdown(
        "I parametri **α** dell'attenuazione esponenziale e **α, β, γ** di Holt-Winters "
        "sono selezionati esclusivamente sui mesi di addestramento. La scelta dei parametri "
        "non usa quindi gli errori della finestra di test."
    )
    st.caption(
        "Metriche: MAE = errore assoluto medio; RMSE = radice dell'errore quadratico medio; "
        "MAPE = errore percentuale assoluto medio (solo mesi con domanda positiva); "
        "MASE = MAE normalizzato con l'errore del naive stagionale sul training; "
        "Bias = previsto − reale: positivo indica sovrastima, negativo sottostima. "
        "Il metodo è selezionato sulla validazione rolling pre-test, non sul test finale."
    )

    n_train_pre_test = len(df) - n_test
    origini_rolling = list(range(36, n_train_pre_test))
    st.markdown(f"**Selezione rolling-origin: {len(origini_rolling)} origini one-step**")
    st.markdown(
        "La selezione del metodo viene svolta soltanto sul periodo precedente al test finale. "
        "Si parte da 36 mesi di addestramento e si procede mese per mese: a ogni origine si prevede "
        "il mese successivo, poi si incorpora l'osservazione disponibile e si aggiorna lo stato. "
        "Con il dataset di 60 mesi e il test predefinito di 12 mesi si ottengono 12 origini di selezione "
        "(training da 36 a 47 mesi); gli ultimi 12 mesi restano esclusi dalla scelta."
    )
    st.caption(
        "Il test finale è valutato separatamente sugli ultimi mesi selezionati dalla barra laterale. "
        "I parametri di attenuazione sono stimati solo nel training di ciascuna origine; la regressione "
        "ricalcola la retta con la storia disponibile. In questo modo la finestra finale non partecipa "
        "alla selezione del metodo."
    )

    st.divider()
    st.markdown("#### 4. Dalle previsioni alle scorte")
    st.markdown(
        "La politica ipotizzata è a revisione periodica: si emette un ordine ogni T settimane e "
        "la merce arriva dopo un lead time L. Le quantità sono calcolate dalla previsione dei "
        "successivi 12 mesi e dall'errore del metodo scelto."
    )
    formule_scorte = [
        ("Scorta ciclica", r"\text{Ciclica} = \frac{D \cdot T}{2}"),
        ("Scorta di sicurezza", r"\text{Sicurezza} = z \cdot \sigma_e \sqrt{L + T}"),
        ("Scorta in pipeline", r"\text{Pipeline} = D \cdot L"),
    ]
    for col, (nome, formula) in zip(st.columns(3), formule_scorte):
        with col:
            with st.container(border=True, height=150):
                st.markdown(f"**{nome}**")
                st.latex(formula)
    st.markdown(
        "D è la domanda media prevista (cartoni al mese); T è l'intervallo di revisione e L il lead time. "
        "I due tempi sono inseriti in settimane nell'interfaccia e convertiti in mesi nel calcolo "
        "(52/12 settimane per mese). z è il quantile della normale standard associato al livello "
        "di servizio teorico selezionabile tra 90% e 99%; σₑ è approssimata con l'RMSE degli errori di previsione sul test, "
        "espresso in cartoni al mese."
    )
    with st.container(border=True, height=240):
        st.markdown("**Come si compongono magazzino e sistema**")
        st.latex(r"\text{Magazzino} = \text{Ciclica} + \text{Sicurezza} + \text{Anticipata}")
        st.latex(r"\text{Sistema} = \text{Magazzino} + \text{Pipeline}")
        st.caption(
            "La componente anticipata è calcolata dal profilo di accumulo generato confrontando "
            "la domanda stagionale prevista con una produzione livellata lungo il trend. "
            "La pipeline rappresenta la merce in viaggio: è inclusa nel totale di sistema, non nel magazzino fisico."
        )
    st.caption(
        "L'RMSE è usato come proxy della scala dell'errore di previsione, non della variabilità generale "
        "della domanda. Poiché incorpora anche il Bias, non è una stima pura della deviazione standard "
        "degli errori e può sovrastimarla quando esiste una distorsione sistematica."
    )

    st.divider()
    st.markdown("#### 5. Limiti e sviluppi futuri")
    col_limiti, col_sviluppi = st.columns(2)
    # Altezza condivisa per mantenere le due schede allineate; l'eventuale
    # contenuto eccedente resta consultabile all'interno della singola scheda.
    with col_limiti:
        with st.container(border=True, height=600):
            st.markdown("**Limiti attuali**")
            st.markdown(
                "- Le serie sono sintetiche e rappresentano le spedizioni di un centro distributivo ipotetico, non dati reali Ferrero né vendite al consumatore.\n"
                "- La selezione del metodo usa il periodo pre-test con origini rolling one-step; il campione di validazione resta limitato e sintetico.\n"
                "- Il test finale comprende un numero limitato di errori; istogramma e Q-Q plot sono diagnostici esplorativi, non prove di normalità o indipendenza.\n"
                "- L'RMSE include il Bias e può sovrastimare la deviazione standard degli errori; non vengono prodotti intervalli di previsione.\n"
                "- La scorta di sicurezza usa errori a un passo mensili per coprire L+T: il fattore √(L+T) presuppone errori indipendenti e varianza costante; il quantile z presuppone una distribuzione normale.\n"
                "- Pasqua e promozioni non sono variabili esplicative dei metodi previsivi: i loro effetti possono restare nel residuo. Lead time, costi e vincoli logistici sono semplificati o ipotizzati."
            )
    with col_sviluppi:
        with st.container(border=True, height=600):
            st.markdown("**Sviluppi futuri**")
            st.markdown(
                "- Sostituire le serie sintetiche con dati storici reali e verificati per articolo e centro distributivo.\n"
                "- Inserire la data mobile della Pasqua, promozioni e calendario commerciale come variabili esplicative.\n"
                "- Stimare intervalli di previsione e modelli dell'errore che consentano variabilità non costante.\n"
                "- Ampliare la validazione a più serie, periodi e orizzonti, mantenendo separati selezione e test finale.\n"
                "- Modellare lead time variabile, lotti minimi, capacità, scadenze e vincoli di trasporto.\n"
                "- Integrare costi d'ordine, costi di rottura e quantità economica d'ordine (EOQ), ottimizzando il costo totale e simulando il rischio di stockout."
            )
