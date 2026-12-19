"""Previsioni e accuratezza. Le viste ricevono i dati elaborati per la sessione corrente."""

from statistics import NormalDist

import numpy as np
import pandas as pd
import plotly.graph_objects as go

import modelli as md
from componenti_dashboard import (
    COLORE_DOMANDA,
    COLORI_METODI,
    NOMI_BREVI,
    configura_colonne_centrate,
    fmt,
    iso,
    nome_articolo,
)
from genera_dati import ARTICOLI
from utilita_dashboard import autocorrelazione_campionaria


def mostra_previsioni(st, *, colonna, date, date_future, n_train, criterio, tipo_test, esito):
    y = esito["serie"]
    migliore = esito["metodo_selezionato"]
    risultati = esito["risultati"]
    spec = ARTICOLI.get(colonna)
    if spec:
        st.markdown(f"**{nome_articolo(colonna, ARTICOLI)}**: {spec['pattern'].lower()}.")
    car = esito["caratteristiche"]
    c1, c2, c3 = st.columns(3)
    c1.metric("Crescita annua del trend", f"{car['crescita_annua']:+.1f}%".replace(".", ","))
    c2.metric("Ampiezza stagionale", f"±{car['ampiezza_stagionale']:.0f}%")
    c3.metric("Variabilità residua", f"{car['variabilita']:.0f}%")

    fig = go.Figure()
    fig.add_vrect(
        x0=iso(date.iloc[n_train]),
        x1=iso(date.iloc[-1]),
        fillcolor="#8A99AD",
        opacity=0.12,
        line_width=0,
        layer="below",
    )
    fig.add_vrect(
        x0=iso(date_future[0]),
        x1=iso(date_future[-1]),
        fillcolor="#2A9D8F",
        opacity=0.08,
        line_width=0,
        layer="below",
    )
    fig.add_trace(
        go.Scatter(
            x=date,
            y=y,
            mode="lines+markers",
            name="Domanda (scenario corrente)",
            line=dict(color=COLORE_DOMANDA, width=2),
            marker=dict(size=4),
        )
    )
    for chiave, r in risultati.items():
        visibile = True if chiave == migliore else "legendonly"
        fig.add_trace(
            go.Scatter(
                x=date.iloc[n_train:],
                y=r["prev"][n_train:],
                mode="lines",
                name=md.METODI[chiave],
                legendgroup=chiave,
                visible=visibile,
                line=dict(color=COLORI_METODI[chiave], width=2),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=date_future,
                y=r["futuro"],
                mode="lines",
                name=md.METODI[chiave],
                legendgroup=chiave,
                showlegend=False,
                visible=visibile,
                line=dict(color=COLORI_METODI[chiave], width=2, dash="dash"),
            )
        )
    fig.add_annotation(
        x=iso(date.iloc[n_train]),
        y=1,
        yref="paper",
        text="Mesi di test",
        showarrow=False,
        xanchor="left",
        yanchor="bottom",
    )
    fig.add_annotation(
        x=iso(date_future[0]),
        y=1,
        yref="paper",
        text="Previsione",
        showarrow=False,
        xanchor="left",
        yanchor="bottom",
    )
    fig.update_layout(
        height=470,
        margin=dict(l=10, r=10, t=50, b=10),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.08, x=0),
        yaxis_title="Cartoni al mese",
        separators=",.",
    )
    fig.update_yaxes(tickformat=",.0f")
    fig.update_xaxes(tickformat="%m/%Y", hoverformat="%m/%Y")
    st.plotly_chart(fig)
    st.caption(
        "Nei mesi di test ogni previsione riguarda il mese successivo e usa solo i dati precedenti. "
        "Il tratteggio è la previsione dei prossimi 12 mesi. Si vede il metodo migliore; "
        "per confrontare gli altri, clicca sui loro nomi nella legenda."
    )
    valore_selezione = esito["validazione_selezione"]["riepilogo"][migliore][f"{criterio} medio"]
    st.success(
        f"Metodo selezionato prima del test secondo {criterio}: **{md.METODI[migliore]}** "
        f"(punteggio aggregato sulle origini pre-test = {fmt(valore_selezione, 2)})."
    )
    st.caption(
        f"Sul {tipo_test}, il {criterio} di {md.METODI[migliore]} è "
        f"{fmt(risultati[migliore]['metriche'][criterio], 2)}."
    )


def mostra_accuratezza(st, *, date, n_train, n_test, criterio, tipo_test, domanda_originale, esito):
    y = esito["serie"]
    migliore = esito["metodo_selezionato"]
    risultati = esito["risultati"]
    qualifica = "indipendente" if domanda_originale else "simulata"
    tabella = pd.DataFrame({md.METODI[k]: r["metriche"] for k, r in risultati.items()}).T
    tabella = tabella[["MAE", "RMSE", "MAPE %", "MASE", "N MAPE", "Bias"]].round(2)
    tabella["Scelto"] = ["sì" if k == migliore else "" for k in risultati]
    st.markdown(
        f"Valutazione {qualifica} sugli ultimi **{n_test} mesi**: il metodo è stato selezionato prima, "
        "sulle origini rolling del periodo precedente. Le metriche qui sotto non partecipano alla selezione."
    )
    st.dataframe(
        tabella,
        column_config=configura_colonne_centrate(
            tabella, st, decimali=1, formati={"N MAPE": "%d"}, mostra_indice=True
        ),
    )

    valori = [risultati[k]["metriche"][criterio] for k in risultati]
    fig_a = go.Figure(
        go.Bar(
            x=[NOMI_BREVI[k] for k in risultati],
            y=valori,
            marker_color=[COLORI_METODI[k] for k in risultati],
            text=[fmt(v, 1) for v in valori],
            textposition="outside",
        )
    )
    fig_a.update_layout(
        height=360,
        margin=dict(l=10, r=10, t=30, b=10),
        yaxis_title=criterio,
        showlegend=False,
        separators=",.",
    )
    st.plotly_chart(fig_a)

    st.caption(
        "Bias = previsto meno reale: positivo se il metodo sovrastima, negativo se sottostima. "
        "N MAPE indica i mesi con domanda positiva inclusi nel MAPE. MASE è il MAE diviso per "
        "l'errore assoluto medio del naive stagionale sul solo training; valori inferiori a 1 indicano "
        "un errore medio inferiore alla scala di riferimento. Un MASE superiore a 1 indica che il "
        "MAE del test supera quella scala storica: non è un confronto tra metodi sul test. "
        "Il metodo è selezionato prima del test."
    )
    p_ses = risultati["ses"]["parametri"]
    p_hw = risultati["hw"]["parametri"]
    st.caption(
        "Parametri stimati sui soli mesi di addestramento: "
        f"attenuazione esponenziale α = {p_ses['alfa']:.2f}; "
        f"Holt-Winters α = {p_hw['alfa']:.2f}, β = {p_hw['beta']:.2f}, γ = {p_hw['gamma']:.2f}."
    )

    st.markdown("#### Selezione del metodo: rolling-origin prima del test")
    validazione = esito["validazione_selezione"]
    st.markdown(
        f"La selezione usa **{len(validazione['folds'])} origini mensili one-step** nel solo periodo "
        f"precedente al test finale. A ogni origine il modello è stimato sui dati disponibili fino al mese "
        "precedente e prevede il mese successivo. Il test finale non entra né nella selezione del metodo "
        "né nella stima dei parametri."
    )
    righe_rob = []
    for chiave, valori_rob in validazione["riepilogo"].items():
        righe_rob.append(
            {
                "Metodo": md.METODI[chiave],
                "MAE aggregato": valori_rob["MAE medio"],
                "RMSE aggregato": valori_rob["RMSE medio"],
                "MAPE aggregato %": valori_rob["MAPE % medio"],
                "MASE medio": valori_rob["MASE medio"],
                "Bias aggregato": valori_rob["Bias medio"],
                f"Vittorie {criterio}": valori_rob[f"Vittorie {criterio}"],
                "Origini": valori_rob["Numero finestre"],
                f"{criterio} dev. std.": valori_rob[f"{criterio} std"],
            }
        )
    colonna_criterio_score = {
        "MAE": "MAE aggregato",
        "RMSE": "RMSE aggregato",
        "MAPE %": "MAPE aggregato %",
        "MASE": "MASE medio",
    }[criterio]
    riepilogo_rob = pd.DataFrame(righe_rob).sort_values(colonna_criterio_score).round(3)
    st.dataframe(
        riepilogo_rob,
        hide_index=True,
        width="stretch",
        column_config=configura_colonne_centrate(riepilogo_rob, st),
    )
    st.success(
        f"Metodo selezionato prima del test: **{md.METODI[migliore]}**. "
        f"È risultato primo in {validazione['riepilogo'][migliore][f'Vittorie {criterio}']} "
        f"su {len(validazione['folds'])} origini secondo {criterio}."
    )
    righe_fold = []
    for fold in validazione["folds"]:
        indice_test = fold["inizio_test"]
        vincitore_fold = fold["vincitori"][criterio]
        metrica_fold = (
            fold["metriche"][vincitore_fold][criterio] if vincitore_fold is not None else float("nan")
        )
        righe_fold.append(
            {
                "Origine": fold["fold"],
                "Training (mesi)": fold["train_mesi"],
                "Mese validato": date.iloc[indice_test].strftime("%m/%Y"),
                "Vincitore": md.METODI[vincitore_fold] if vincitore_fold is not None else "Non definito",
                criterio: metrica_fold,
            }
        )
    st.caption("Dettaglio delle origini di selezione, tutte collocate prima del blocco di test finale:")
    dettaglio_fold = pd.DataFrame(righe_fold).round(3)
    st.dataframe(
        dettaglio_fold,
        hide_index=True,
        width="stretch",
        column_config=configura_colonne_centrate(dettaglio_fold, st),
    )
    st.caption(
        "MAE, RMSE, MAPE e Bias sono aggregati su tutti gli errori one-step delle origini pre-test; "
        "il MASE è la media dei valori per origine, ciascuno normalizzato con la scala del relativo training. "
        "La colonna Vittorie conta quante singole origini sono vinte da ciascun metodo; la selezione "
        "automatica usa invece il criterio aggregato sull'intero insieme degli errori. Perciò il metodo "
        "selezionato può vincere meno origini di un concorrente. Il test finale è mostrato separatamente "
        "e non partecipa alla selezione."
    )

    st.markdown("#### Diagnostica degli errori one-step sul test finale")
    errori = np.asarray(risultati[migliore]["prev"][n_train:] - y[n_train:], dtype=float)
    errori_ordinati = np.sort(errori)
    deviazione = float(np.std(errori, ddof=1)) if errori.size > 1 else 0.0
    residui_standardizzati = (
        (errori_ordinati - float(np.mean(errori))) / deviazione
        if deviazione > 0
        else np.zeros_like(errori_ordinati)
    )
    quantili_teorici = np.asarray(
        [NormalDist().inv_cdf((indice + 0.5) / errori.size) for indice in range(errori.size)]
    )
    fig_ist = go.Figure(
        go.Histogram(
            x=errori,
            nbinsx=max(4, min(8, int(np.sqrt(errori.size)) + 1)),
            name="Errori one-step",
            marker_color="#4C78A8",
        )
    )
    fig_ist.update_layout(
        height=300,
        margin=dict(l=10, r=10, t=30, b=10),
        xaxis_title="Errore (previsto − reale), cartoni/mese",
        yaxis_title="Frequenza",
        showlegend=False,
    )
    fig_qq = go.Figure()
    fig_qq.add_trace(
        go.Scatter(
            x=quantili_teorici,
            y=residui_standardizzati,
            mode="markers",
            name="Quantili osservati",
            marker=dict(size=8, color="#2A9D8F"),
        )
    )
    estremi = float(max(2.5, np.max(np.abs(quantili_teorici)) + 0.2))
    fig_qq.add_trace(
        go.Scatter(
            x=[-estremi, estremi],
            y=[-estremi, estremi],
            mode="lines",
            name="Riferimento normale",
            line=dict(color="#777777", dash="dash"),
        )
    )
    fig_qq.update_layout(
        height=300,
        margin=dict(l=10, r=10, t=30, b=10),
        xaxis_title="Quantili teorici N(0,1)",
        yaxis_title="Quantili residui standardizzati",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    # Mostra effettivamente i primi due grafici: la costruzione delle figure da sola
    # non le rende visibili in Streamlit.
    col_ist, col_qq = st.columns(2)
    with col_ist:
        st.plotly_chart(fig_ist, width="stretch")
    with col_qq:
        st.plotly_chart(fig_qq, width="stretch")

    # ACF campionaria classica: indicazione esplorativa di eventuale dipendenza seriale.
    # Con il test predefinito restano 12 errori; perciò l'ACF va letta con cautela.
    lag, acf = autocorrelazione_campionaria(errori, max_lag=5)
    banda_acf = 1.96 / np.sqrt(errori.size)
    fig_acf = go.Figure(go.Bar(x=lag, y=acf, name="ACF campionaria", marker_color="#4C78A8"))
    fig_acf.add_hrect(
        y0=-banda_acf, y1=banda_acf, fillcolor="#72B7B2", opacity=0.16, line_width=0, layer="below"
    )
    fig_acf.add_hline(y=0, line_color="#777777", line_width=1)
    fig_acf.update_layout(
        height=280,
        margin=dict(l=10, r=10, t=30, b=10),
        xaxis_title="Ritardo (mesi)",
        yaxis_title="Autocorrelazione",
        yaxis=dict(range=[-1, 1]),
        showlegend=False,
    )
    st.markdown("**Autocorrelazione degli errori (ACF)**")
    st.plotly_chart(fig_acf)
    st.caption(
        f"Diagnostica del metodo selezionato ({md.METODI[migliore]}) su {errori.size} errori one-step "
        f"del {tipo_test}. L'istogramma descrive la forma degli errori; il Q-Q plot confronta "
        "i quantili campionari con quelli normali; l'ACF segnala possibili correlazioni tra errori a distanza "
        "di uno o più mesi. La banda ACF ±1,96/√n è solo un riferimento approssimato. Il campione è piccolo: "
        "i grafici sono esplorativi e non dimostrano normalità né indipendenza; il Bias resta incluso negli errori."
    )
