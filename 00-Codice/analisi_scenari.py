"""Calcola e esporta in modo riproducibile i quattro scenari di scorta della relazione.

Uso dalla radice della repository Ferrero:
    python 00-Codice/analisi_scenari.py

Il risultato viene scritto in 01-Relazione/risultati_scenari_scorta.csv.
Le stime economiche sono proxy didattici derivati da costo unitario ipotizzato e non
sono costi interni o valori di magazzino reali di Ferrero.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import genera_dati as gd
import modelli as md
from utilita_dashboard import carica_csv_domanda

CARTELLA_CODICE = Path(__file__).resolve().parent
FILE_DATI = CARTELLA_CODICE / "dati" / "domanda_ferrero.csv"
FILE_OUTPUT = CARTELLA_CODICE.parent / "01-Relazione" / "risultati_scenari_scorta.csv"
ORIZZONTE_TEST = 12
ORIZZONTE_FUTURO = 12
TASSO_MANTENIMENTO_ANNUO_PROXY = 0.20

NOMI_ARTICOLI = {
    "Nutella": "Nutella",
    "Kinder_Bueno": "Kinder Bueno",
    "Ferrero_Rocher": "Ferrero Rocher",
    "Ovetti_Kinder": "Ovetti Kinder Sorpresa",
}

SCENARI = (
    {
        "scenario": "Base",
        "lead_time_settimane": 2,
        "riordino_settimane": 4,
        "livello_servizio_teorico": 0.95,
        "moltiplicatore_residuo": 1.0,
    },
    {
        "scenario": "Lead time 8 settimane",
        "lead_time_settimane": 8,
        "riordino_settimane": 4,
        "livello_servizio_teorico": 0.95,
        "moltiplicatore_residuo": 1.0,
    },
    {
        "scenario": "Residuo x1,5 + servizio 99%",
        "lead_time_settimane": 2,
        "riordino_settimane": 4,
        "livello_servizio_teorico": 0.99,
        "moltiplicatore_residuo": 1.5,
    },
    {
        "scenario": "Solo servizio 99%",
        "lead_time_settimane": 2,
        "riordino_settimane": 4,
        "livello_servizio_teorico": 0.99,
        "moltiplicatore_residuo": 1.0,
    },
)


def calcola_risultati() -> pd.DataFrame:
    """Restituisce una riga per articolo e scenario, ricalcolata dal codice applicativo."""
    if not FILE_DATI.exists():
        raise FileNotFoundError(f"Dataset non trovato: {FILE_DATI}")
    df = carica_csv_domanda(FILE_DATI, list(gd.ARTICOLI), min_mesi=36 + 6 + ORIZZONTE_TEST)

    righe: list[dict[str, object]] = []
    for chiave, specifica in gd.ARTICOLI.items():
        y_base = df[chiave].to_numpy(dtype=float)
        analisi_base = md.analizza_serie(
            y_base, 1.0, 1.0, 1.0, ORIZZONTE_TEST, criterio="RMSE"
        )
        risultati_base = analisi_base["risultati"]
        metodo_base = analisi_base["metodo_selezionato"]
        componenti = md.scomponi_serie(y_base)
        costo_unitario_proxy = float(specifica["costo_cartone"])

        for scenario in SCENARI:
            k_var = float(scenario["moltiplicatore_residuo"])
            if k_var == 1.0:
                y_scenario = y_base
                risultati = risultati_base
            else:
                y_scenario = md.costruisci_scenario(componenti, k_trend=1.0, k_stag=1.0, k_var=k_var)
                risultati = md.esegui_previsioni(y_scenario, ORIZZONTE_TEST, ORIZZONTE_FUTURO)

            # Si mantiene il metodo scelto sul solo periodo pre-test dello scenario base:
            # il confronto isola le leve logistiche/di domanda senza cambiare algoritmo.
            metriche = risultati[metodo_base]["metriche"]
            previsione = risultati[metodo_base]["futuro"]
            scorte = md.calcola_scorte(
                previsione=previsione,
                sigma_errore=metriche["RMSE"],
                lead_time_sett=int(scenario["lead_time_settimane"]),
                riordino_sett=int(scenario["riordino_settimane"]),
                livello_servizio=float(scenario["livello_servizio_teorico"]),
            )
            valore_magazzino = float(scorte["magazzino"] * costo_unitario_proxy)
            valore_pipeline = float(scorte["pipeline"] * costo_unitario_proxy)
            valore_sistema = float(scorte["sistema"] * costo_unitario_proxy)

            righe.append({
                "scenario": str(scenario["scenario"]),
                "articolo": NOMI_ARTICOLI[chiave],
                "metodo_fissato": md.METODI[metodo_base],
                "rmse_test_cartoni_mese": float(metriche["RMSE"]),
                "mae_test_cartoni_mese": float(metriche["MAE"]),
                "mape_test_percento": float(metriche["MAPE %"]),
                "mase_test_stagionale": float(metriche["MASE"]),
                "bias_test_cartoni_mese": float(metriche["Bias"]),
                "domanda_media_prevista_cartoni_mese": float(scorte["domanda_media"]),
                "lead_time_settimane": int(scenario["lead_time_settimane"]),
                "riordino_settimane": int(scenario["riordino_settimane"]),
                "livello_servizio_teorico": float(scenario["livello_servizio_teorico"]),
                "moltiplicatore_residuo": k_var,
                "scorta_ciclica_cartoni": float(scorte["cicliche"]),
                "scorta_sicurezza_cartoni": float(scorte["sicurezza"]),
                "scorta_anticipata_cartoni": float(scorte["anticipate"]),
                "magazzino_cartoni": float(scorte["magazzino"]),
                "pipeline_cartoni": float(scorte["pipeline"]),
                "sistema_cartoni": float(scorte["sistema"]),
                "costo_unitario_proxy_euro_cartone": costo_unitario_proxy,
                "valore_magazzino_proxy_euro": valore_magazzino,
                "valore_pipeline_proxy_euro": valore_pipeline,
                "valore_sistema_proxy_euro": valore_sistema,
                "tasso_mantenimento_annuo_proxy": TASSO_MANTENIMENTO_ANNUO_PROXY,
                "costo_mantenimento_annuo_proxy_euro": float(
                    valore_magazzino * TASSO_MANTENIMENTO_ANNUO_PROXY
                ),
            })

    risultati_df = pd.DataFrame(righe)
    colonne_numeriche = risultati_df.select_dtypes(include=["number"]).columns
    if not np.isfinite(risultati_df[colonne_numeriche].to_numpy(dtype=float)).all():
        raise ValueError("L'analisi ha prodotto valori mancanti o non finiti.")
    if (risultati_df[[
        "scorta_ciclica_cartoni", "scorta_sicurezza_cartoni", "scorta_anticipata_cartoni",
        "magazzino_cartoni", "pipeline_cartoni", "sistema_cartoni",
        "valore_magazzino_proxy_euro", "valore_pipeline_proxy_euro", "valore_sistema_proxy_euro",
    ]] < 0).any().any():
        raise ValueError("L'analisi ha prodotto una quantità o un valore economico negativo.")
    if not np.allclose(
        risultati_df["sistema_cartoni"],
        risultati_df["magazzino_cartoni"] + risultati_df["pipeline_cartoni"],
        rtol=1e-10,
        atol=1e-8,
    ):
        raise ValueError("Incoerenza: il sistema deve essere magazzino più pipeline.")
    return risultati_df


def salva_risultati(percorso: str | Path = FILE_OUTPUT) -> Path:
    """Esporta il CSV in formato adatto a Excel in ambiente italiano."""
    destinazione = Path(percorso)
    destinazione.parent.mkdir(parents=True, exist_ok=True)
    risultati = calcola_risultati()
    risultati.to_csv(destinazione, index=False, sep=";", decimal=",", encoding="utf-8-sig")
    return destinazione


if __name__ == "__main__":
    output = salva_risultati()
    print(f"Analisi scenari completata: {output}")
