"""Test della riproducibilità e delle identità numeriche dell'analisi what-if."""
import numpy as np
import pandas as pd

import analisi_scenari as analisi


def test_analisi_contiene_quattro_articoli_e_quattro_scenari():
    df = analisi.calcola_risultati()
    assert len(df) == 16
    assert df["articolo"].nunique() == 4
    assert df["scenario"].nunique() == 4
    assert (df.groupby(["articolo", "scenario"]).size() == 1).all()


def test_metriche_quantita_e_valori_economici_sono_finiti():
    df = analisi.calcola_risultati()
    numeriche = df.select_dtypes(include=["number"])
    assert np.isfinite(numeriche.to_numpy(dtype=float)).all()
    non_negative = [
        "rmse_test_cartoni_mese", "mae_test_cartoni_mese", "scorta_ciclica_cartoni",
        "scorta_sicurezza_cartoni", "scorta_anticipata_cartoni", "magazzino_cartoni",
        "pipeline_cartoni", "sistema_cartoni", "mase_test_stagionale", "valore_magazzino_proxy_euro",
        "valore_pipeline_proxy_euro", "valore_sistema_proxy_euro",
        "costo_mantenimento_annuo_proxy_euro",
    ]
    assert (df[non_negative] >= 0).all().all()


def test_totale_sistema_e_valore_sistema_sono_magazzino_piu_pipeline():
    df = analisi.calcola_risultati()
    assert np.allclose(
        df["sistema_cartoni"], df["magazzino_cartoni"] + df["pipeline_cartoni"], atol=1e-8
    )
    assert np.allclose(
        df["valore_sistema_proxy_euro"],
        df["valore_magazzino_proxy_euro"] + df["valore_pipeline_proxy_euro"],
        atol=1e-7,
    )


def test_aumentando_lead_time_pipeline_quadruplica_a_parita_di_previsione():
    df = analisi.calcola_risultati()
    base = df[df["scenario"] == "Base"].set_index("articolo")
    lungo = df[df["scenario"] == "Lead time 8 settimane"].set_index("articolo")
    assert np.allclose(lungo["pipeline_cartoni"].to_numpy(), 4 * base["pipeline_cartoni"].to_numpy())
    assert np.allclose(lungo["valore_pipeline_proxy_euro"].to_numpy(), 4 * base["valore_pipeline_proxy_euro"].to_numpy())


def test_esportazione_csv_italiano_ha_intestazioni_e_16_righe(tmp_path):
    output = tmp_path / "scenari.csv"
    restituito = analisi.salva_risultati(output)
    assert restituito == output
    lette = pd.read_csv(output, sep=";", decimal=",", encoding="utf-8-sig")
    assert len(lette) == 16
    assert {
        "scenario", "articolo", "magazzino_cartoni", "mase_test_stagionale",
        "costo_mantenimento_annuo_proxy_euro",
    }.issubset(lette.columns)
    assert np.isfinite(lette.select_dtypes(include=["number"]).to_numpy(dtype=float)).all()


def test_analisi_scenari_legge_dataset_con_separatore_tab(tmp_path, monkeypatch):
    """L'analisi usa lo stesso loader robusto della dashboard, anche per CSV TAB."""
    import genera_dati

    percorso = tmp_path / "domanda_tab.csv"
    genera_dati.genera_dataset().to_csv(percorso, index=False, sep="\t")
    monkeypatch.setattr(analisi, "FILE_DATI", percorso)
    risultati = analisi.calcola_risultati()
    assert len(risultati) == 16
    assert risultati["mase_test_stagionale"].notna().all()
    assert (risultati["mase_test_stagionale"] >= 0).all()


def test_analisi_scenari_rifiuta_dataset_non_conforme_prima_dei_calcoli(tmp_path, monkeypatch):
    """Un CSV non conforme viene fermato dal validatore condiviso."""
    percorso = tmp_path / "incompleto.csv"
    df = pd.DataFrame({"data": pd.date_range("2021-01-01", periods=60, freq="MS"), "Nutella": 100.0})
    df.to_csv(percorso, index=False)
    monkeypatch.setattr(analisi, "FILE_DATI", percorso)
    try:
        analisi.calcola_risultati()
    except ValueError as errore:
        assert "Colonne CSV non conformi" in str(errore)
    else:
        raise AssertionError("Il dataset non conforme doveva essere rifiutato.")
