"""Scorte, registro degli scenari e confronto degli articoli."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go

import modelli as md
from componenti_dashboard import (
    COLORE_DOMANDA,
    COLORI_SCORTE,
    NOMI_SCORTE,
    fmt,
    nome_articolo,
)
from genera_dati import ARTICOLI
from utilita_dashboard import variazioni_scenari_per_articolo


def mostra_scorte(
    st,
    *,
    date_future,
    metodo_scorte,
    sigma_errore,
    lead_time,
    riordino,
    livello,
    scorte,
    scorte_base,
    costo_unitario,
    tasso_mantenimento,
    esito,
):
    risultati = esito["risultati"]
    st.markdown(
        f"Scorte medie ricavate dalla previsione dei prossimi 12 mesi con **{md.METODI[metodo_scorte]}** "
        f"(errore tipico mensile σ = {fmt(sigma_errore)} cartoni), lead time di {lead_time} settimane, "
        f"riordino ogni {riordino} settimane e livello di servizio del {livello * 100:g}%."
    )
    colonne = st.columns(5)
    voci = [
        ("Cicliche", "cicliche"),
        ("Sicurezza", "sicurezza"),
        ("Anticipate", "anticipate"),
        ("Pipeline", "pipeline"),
        ("Totale a magazzino", "magazzino"),
    ]
    for col, (etichetta, chiave) in zip(colonne, voci):
        delta = scorte[chiave] - scorte_base[chiave]
        testo_delta = None if abs(delta) < 0.5 else f"{'+' if delta > 0 else '-'}{fmt(abs(delta))}"
        col.metric(etichetta, fmt(scorte[chiave]), delta=testo_delta, delta_color="off")
    descrizione_metodo_base = f"stesso metodo nei due scenari ({md.METODI[metodo_scorte]})"
    st.caption(
        "Le variazioni sono rispetto allo scenario base con dati originali e gli stessi parametri logistici correnti: "
        f"lead time {lead_time} settimane, riordino ogni {riordino} settimane, servizio {livello * 100:g}% e "
        f"{descrizione_metodo_base}. In modalità automatica il metodo è scelto sullo scenario corrente e viene "
        "applicato anche alla baseline, così il delta non è confuso dal cambio di algoritmo. "
        "Il totale a magazzino somma cicliche, sicurezza e anticipate; la pipeline è merce in viaggio."
    )

    variazione = (scorte["magazzino"] / scorte_base["magazzino"] - 1) * 100
    st.markdown(
        f"Il magazzino medio vale **{fmt(scorte['magazzino'])} cartoni**, pari a "
        f"**{fmt(scorte['giorni_copertura'])} giorni** di domanda prevista ({variazione:+.1f}% rispetto allo scenario base). "
        f"Con la pipeline il totale nel sistema sale a {fmt(scorte['sistema'])} cartoni."
    )
    if esito["caratteristiche"]["ampiezza_stagionale"] > 10 and metodo_scorte not in ("hw", "sn"):
        st.warning(
            "Il metodo scelto non prevede la stagionalità: le scorte anticipate risultano nulle e l'errore, "
            "molto alto, gonfia la scorta di sicurezza per tutto l'anno. Prova Holt-Winters."
        )

    nomi_colonne = ["Scenario base", "Scenario corrente"]
    fig_s = go.Figure()
    for chiave, etichetta in NOMI_SCORTE.items():
        fig_s.add_trace(
            go.Bar(
                x=nomi_colonne,
                y=[scorte_base[chiave], scorte[chiave]],
                name=etichetta,
                marker_color=COLORI_SCORTE[chiave],
                text=[fmt(scorte_base[chiave]), fmt(scorte[chiave])],
                textposition="inside",
            )
        )
    fig_s.update_layout(
        barmode="stack",
        height=400,
        margin=dict(l=10, r=10, t=30, b=10),
        yaxis_title="Cartoni",
        separators=",.",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    st.plotly_chart(fig_s)

    st.markdown("**Come nasce la scorta anticipata**")
    fig_p = go.Figure()
    fig_p.add_trace(
        go.Scatter(
            x=date_future,
            y=risultati[metodo_scorte]["futuro"],
            mode="lines+markers",
            name="Domanda prevista",
            line=dict(color=COLORE_DOMANDA, width=2),
            marker=dict(size=4),
        )
    )
    fig_p.add_trace(
        go.Scatter(
            x=date_future,
            y=scorte["produzione"],
            mode="lines",
            name="Produzione livellata",
            line=dict(color="#8A99AD", width=2, dash="dash"),
        )
    )
    fig_p.add_trace(
        go.Scatter(
            x=date_future,
            y=scorte["profilo"],
            mode="lines",
            name="Scorta anticipata accumulata",
            fill="tozeroy",
            line=dict(color=COLORI_SCORTE["anticipate"], width=2),
        )
    )
    fig_p.update_layout(
        height=360,
        margin=dict(l=10, r=10, t=30, b=10),
        hovermode="x unified",
        yaxis_title="Cartoni",
        separators=",.",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    fig_p.update_yaxes(tickformat=",.0f")
    fig_p.update_xaxes(tickformat="%m/%Y", hoverformat="%m/%Y")
    st.plotly_chart(fig_p)
    st.caption(
        "Si produce lungo il trend previsto, senza inseguire la stagionalità. Nei mesi a bassa domanda la produzione "
        f"supera le vendite e la differenza si accumula; nei picchi viene consumata. Picco accumulato: {fmt(scorte['picco_anticipate'])} cartoni."
    )

    valore = scorte["magazzino"] * costo_unitario
    e1, e2 = st.columns(2)
    e1.metric("Valore proxy delle scorte a magazzino", f"{fmt(valore)} €")
    e2.metric("Mantenimento annuo proxy", f"{fmt(valore * tasso_mantenimento / 100)} €")
    st.caption(
        "Valorizzazione economica di ordine di grandezza: il valore unitario non è un costo interno Ferrero. "
        "Coefficiente didattico e tasso di mantenimento sono ipotesi modificabili, non derivano da benchmark di altre imprese; fonti e limiti sono nel README.md. "
        "Questi parametri non modificano le quantità fisiche delle scorte."
    )

    with st.expander("Formule e ipotesi"):
        st.latex(r"\text{Cicliche} = \frac{D \cdot T}{2}")
        st.latex(r"\text{Sicurezza} = z \cdot \sigma_e \cdot \sqrt{L + T}")
        st.latex(r"\text{Pipeline} = D \cdot L")
        st.markdown(
            f"- D = domanda media **prevista** nei prossimi 12 mesi: {fmt(scorte['domanda_media'])} cartoni al mese.\n"
            f"- T = intervallo di riordino: {scorte['T_mesi']:.2f} mesi. L = lead time: {scorte['L_mesi']:.2f} mesi.\n"
            f"- z = {scorte['z']:.3f} per un livello di servizio del {livello * 100:g}%.\n"
            f"- σ_e = RMSE dell'errore di previsione sui mesi di test: {fmt(sigma_errore)} cartoni al mese. "
            "Si assume che gli errori di mesi diversi siano indipendenti.\n"
            "- La sicurezza copre L + T perché con revisione periodica il rischio dura dall'emissione dell'ordine "
            "fino all'arrivo dell'ordine successivo.\n"
            "- Anticipate = media del profilo di accumulo che si ottiene producendo lungo il trend previsto."
        )


def mostra_scenari(
    st,
    *,
    colonna,
    k_trend,
    k_stag,
    k_var,
    lead_time,
    riordino,
    livello,
    metodo_scorte,
    risultati,
    scorte,
):
    if "scenari" not in st.session_state:
        st.session_state["scenari"] = []
    scenari = st.session_state["scenari"]

    st.markdown(
        "Imposta uno scenario nella barra laterale e registralo. Per ciascun articolo, il suo primo scenario "
        "registrato diventa il riferimento delle variazioni percentuali; articoli diversi non vengono usati "
        "come base l'uno per l'altro."
    )
    nome_scenario = st.text_input("Nome dello scenario (facoltativo)")
    b1, b2 = st.columns(2)
    if b1.button("Registra lo scenario corrente"):
        etichetta = nome_scenario.strip() or f"S{len(scenari) + 1}"
        if etichetta in [s["Scenario"] for s in scenari]:
            etichetta = f"{etichetta} ({len(scenari) + 1})"
        scenari.append(
            {
                "Scenario": etichetta,
                "Articolo": nome_articolo(colonna, ARTICOLI),
                "Trend ×": k_trend,
                "Stagionalità ×": k_stag,
                "Variabilità ×": k_var,
                "Lead time (sett.)": lead_time,
                "Riordino (sett.)": riordino,
                "Livello di servizio": f"{livello * 100:g}%",
                "Metodo": md.METODI[metodo_scorte],
                "RMSE": risultati[metodo_scorte]["metriche"]["RMSE"],
                "MAPE %": risultati[metodo_scorte]["metriche"]["MAPE %"],
                "Domanda prevista": scorte["domanda_media"],
                "Cicliche": scorte["cicliche"],
                "Sicurezza": scorte["sicurezza"],
                "Anticipate": scorte["anticipate"],
                "Pipeline": scorte["pipeline"],
                "Totale magazzino": scorte["magazzino"],
                "Totale sistema": scorte["sistema"],
            }
        )
    if b2.button("Cancella gli scenari registrati"):
        scenari.clear()

    if not scenari:
        st.info(
            "Nessuno scenario registrato. Cambia gli slider e premi «Registra lo scenario corrente»."
        )
    else:
        df_scen = pd.DataFrame(scenari)
        colonne_scorte = ["Cicliche", "Sicurezza", "Anticipate", "Pipeline", "Totale magazzino"]
        mostra = df_scen.copy()
        mostra[["RMSE", "Domanda prevista", "Totale sistema"] + colonne_scorte] = mostra[
            ["RMSE", "Domanda prevista", "Totale sistema"] + colonne_scorte
        ].round(0)
        mostra["MAPE %"] = mostra["MAPE %"].round(1)
        st.dataframe(mostra, hide_index=True)

        articoli_scenari = list(dict.fromkeys(df_scen["Articolo"].tolist()))
        articolo_grafico = st.selectbox(
            "Articolo da confrontare nel grafico",
            articoli_scenari,
            help="Il grafico mostra solo scenari dello stesso articolo, per rendere più leggibile il confronto delle scorte.",
        )
        df_grafico = df_scen[df_scen["Articolo"] == articolo_grafico]
        # Titolo separato dal grafico: evita che il titolo nativo di Plotly
        # si sovrapponga alla legenda orizzontale quando sono registrati scenari.
        st.markdown(f"#### Composizione delle scorte — {articolo_grafico}")
        fig_c = go.Figure()
        for chiave, etichetta in NOMI_SCORTE.items():
            fig_c.add_trace(
                go.Bar(
                    x=df_grafico["Scenario"],
                    y=df_grafico[etichetta],
                    name=etichetta,
                    marker_color=COLORI_SCORTE[chiave],
                )
            )
        fig_c.update_layout(
            barmode="stack",
            height=400,
            margin=dict(l=10, r=10, t=45, b=10),
            yaxis_title="Cartoni",
            separators=",.",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        )
        st.plotly_chart(fig_c)
        st.caption(
            "Il grafico confronta quantità assolute in cartoni per l'articolo selezionato. "
            "La tabella sottostante riporta variazioni percentuali rispetto al primo scenario di ciascun articolo."
        )

        if len(df_scen) > 1:
            variazioni = variazioni_scenari_per_articolo(df_scen, colonne_scorte)
            variazioni[[c + " (%)" for c in colonne_scorte]] = variazioni[
                [c + " (%)" for c in colonne_scorte]
            ].round(1)
            st.markdown(
                "**Variazioni percentuali rispetto al primo scenario registrato per ciascun articolo**"
            )
            st.dataframe(variazioni, hide_index=True, width="stretch")
            st.caption(
                "Ogni articolo ha un riferimento autonomo. Se la componente di riferimento vale zero, "
                "la variazione percentuale è lasciata vuota perché non è matematicamente definita."
            )

        csv = df_scen.to_csv(index=False, sep=";", decimal=",").encode("utf-8-sig")
        st.download_button(
            "Scarica gli scenari (CSV per Excel)",
            data=csv,
            file_name="scenari_pw24.csv",
            mime="text/csv",
        )


def mostra_articoli(
    st, *, articoli, analisi, n_test, criterio, versione_dati, lead_time, riordino, livello
):
    st.markdown(
        "Confronto tra i quattro articoli sui **dati originali** (slider di domanda a 1), con lead time, riordino "
        "e livello di servizio impostati nella barra laterale."
    )
    righe = []
    matrice = {}
    errori_articoli = []
    for c in articoli:
        try:
            ab = analisi(c, 1.0, 1.0, 1.0, n_test, criterio, versione_dati)
            rb = ab["risultati"]
            mb = ab["metodo_selezionato"]
            sb = md.calcola_scorte(
                rb[mb]["futuro"], rb[mb]["metriche"]["RMSE"], lead_time, riordino, livello
            )
            matrice[nome_articolo(c, ARTICOLI)] = {
                md.METODI[k]: round(rb[k]["metriche"]["MAPE %"], 1) for k in rb
            }
            righe.append(
                {
                    "Articolo": nome_articolo(c, ARTICOLI),
                    "Andamento": ARTICOLI[c]["pattern"] if c in ARTICOLI else "",
                    "Metodo migliore": md.METODI[mb],
                    "RMSE": round(rb[mb]["metriche"]["RMSE"]),
                    "MAPE %": round(rb[mb]["metriche"]["MAPE %"], 1),
                    "MASE": round(rb[mb]["metriche"]["MASE"], 2),
                    "Bias": round(rb[mb]["metriche"]["Bias"]),
                    "Domanda prevista": round(sb["domanda_media"]),
                    "Cicliche": round(sb["cicliche"]),
                    "Sicurezza": round(sb["sicurezza"]),
                    "Anticipate": round(sb["anticipate"]),
                    "Pipeline": round(sb["pipeline"]),
                    "Totale magazzino": round(sb["magazzino"]),
                }
            )
        except (OSError, ValueError, KeyError, np.linalg.LinAlgError) as errore:
            errori_articoli.append(f"{nome_articolo(c, ARTICOLI)}: {errore}")
    if errori_articoli:
        st.warning(
            "Il riepilogo non è disponibile per tutti gli articoli: alcuni dati non soddisfano le ipotesi "
            "dei modelli o non consentono il calcolo delle scorte. " + " | ".join(errori_articoli)
        )
    if not righe:
        st.error("Nessun articolo può essere confrontato con i dati e le ipotesi correnti.")
        st.stop()
    df_art = pd.DataFrame(righe)
    st.dataframe(df_art, hide_index=True)

    st.markdown("**MAPE (%) di ogni metodo su ogni articolo**")
    st.dataframe(pd.DataFrame(matrice))

    fig_r = go.Figure()
    for chiave, etichetta in NOMI_SCORTE.items():
        fig_r.add_trace(
            go.Bar(
                x=df_art["Articolo"],
                y=df_art[etichetta],
                name=etichetta,
                marker_color=COLORI_SCORTE[chiave],
            )
        )
    fig_r.update_layout(
        barmode="stack",
        height=400,
        margin=dict(l=10, r=10, t=30, b=10),
        yaxis_title="Cartoni",
        separators=",.",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    st.plotly_chart(fig_r)
