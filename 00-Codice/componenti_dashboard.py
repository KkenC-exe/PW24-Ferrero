"""Componenti e formattatori condivisi dalla dashboard Streamlit.

Il modulo non importa Streamlit: il modulo UI viene passato alla funzione che
costruisce la configurazione delle colonne, così le utility restano testabili.
"""
from __future__ import annotations

from typing import Mapping

import pandas as pd


COLORE_DOMANDA = "#4C78A8"
COLORI_METODI = {"mm": "#9AA5B1", "ses": "#2A9D8F", "reg": "#E9A23B", "hw": "#D1495B", "sn": "#6A994E"}
COLORI_SCORTE = {"cicliche": "#3B6E8F", "sicurezza": "#B5546B", "anticipate": "#C99A2E", "pipeline": "#8E9AAF"}
NOMI_SCORTE = {"cicliche": "Cicliche", "sicurezza": "Sicurezza", "anticipate": "Anticipate", "pipeline": "Pipeline"}
NOMI_BREVI = {"mm": "Media mobile", "ses": "Esponenziale", "reg": "Regressione", "hw": "Holt-Winters", "sn": "Naive stagionale"}


def fmt(valore: float, decimali: int = 0) -> str:
    """Formatta un numero secondo le convenzioni italiane (12.345,6)."""
    testo = f"{valore:,.{decimali}f}"
    return testo.replace(",", "§").replace(".", ",").replace("§", ".")


def iso(data: object) -> str:
    """Converte una data in formato ISO anno-mese-giorno."""
    return pd.Timestamp(data).strftime("%Y-%m-%d")


def nome_articolo(colonna: str, articoli: Mapping[str, Mapping[str, object]]) -> str:
    """Restituisce il nome del prodotto senza sigle interne di classificazione."""
    specifica = articoli.get(colonna)
    if specifica is None:
        return colonna
    return str(specifica["nome"])


def configura_colonne_centrate(
    tabella: pd.DataFrame,
    streamlit_module,
    decimali: int = 2,
    formati: Mapping[str, str] | None = None,
    mostra_indice: bool = False,
) -> dict[str, object]:
    """Crea la column_config Streamlit per centrare i contenuti delle celle.

    Streamlit non applica gli stili CSS di pandas alle proprie tabelle. Le
    opzioni delle singole colonne vanno quindi impostate tramite column_config.
    """
    formati = formati or {}
    configurazione: dict[str, object] = {}
    for nome in tabella.columns:
        serie = tabella[nome]
        if pd.api.types.is_bool_dtype(serie) or not pd.api.types.is_numeric_dtype(serie):
            configurazione[nome] = streamlit_module.column_config.TextColumn(alignment="center")
        else:
            predefinito = "%d" if pd.api.types.is_integer_dtype(serie) else f"%.{decimali}f"
            configurazione[nome] = streamlit_module.column_config.NumberColumn(
                format=formati.get(nome, predefinito), alignment="center"
            )
    if mostra_indice:
        configurazione["_index"] = streamlit_module.column_config.Column(alignment="center")
    return configurazione
