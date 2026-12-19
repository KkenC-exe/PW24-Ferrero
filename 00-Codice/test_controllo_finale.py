"""Test di regressione per l'entry point della checklist finale."""

from __future__ import annotations

import importlib

import controllo_finale
import genera_dati as gd


def test_import_controllo_finale_non_esegue_la_checklist(capsys):
    """Importare il modulo espone main() senza stampare o eseguire controlli."""
    importlib.reload(controllo_finale)
    cattura = capsys.readouterr()
    assert cattura.out == ""
    assert callable(controllo_finale.main)


def test_main_usa_il_validatore_csv_condiviso(monkeypatch, capsys):
    """L'esecuzione esplicita della checklist carica i dati tramite la funzione comune."""
    chiamate = []
    originale = controllo_finale.carica_csv_domanda

    def tracciata(percorso, articoli, min_mesi=42):
        chiamate.append((percorso, tuple(articoli), min_mesi))
        return originale(percorso, articoli, min_mesi=min_mesi)

    monkeypatch.setattr(controllo_finale, "carica_csv_domanda", tracciata)
    assert controllo_finale.main()
    capsys.readouterr()
    # Il file distribuito e la copia temporanea con TAB passano dallo stesso lettore.
    letture_dataset = [c for c in chiamate if c[0] == gd.FILE_CSV]
    assert letture_dataset == [(gd.FILE_CSV, tuple(gd.ARTICOLI), 54)]
    assert any(file != gd.FILE_CSV and nomi == tuple(gd.ARTICOLI) for file, nomi, _ in chiamate)


def test_risultati_della_checklist_usano_i_nomi_completi_degli_articoli(capsys):
    """La checklist non usa sigle A-D che potrebbero confondersi con gli scenari."""
    assert controllo_finale.main()
    output = capsys.readouterr().out
    assert "A Nutella" not in output
    assert "B Kinder Bueno" not in output
    assert "C Ferrero Rocher" not in output
    assert "D Ovetti Kinder" not in output
    assert "Pasqua mobile, Ovetti Kinder Sorpresa" in output


def test_confronto_csv_rileva_un_valore_modificato(tmp_path):
    import pandas as pd

    atteso = pd.DataFrame({"articolo": ["Nutella"], "magazzino_cartoni": [8027.87]})
    file = tmp_path / "scorte.csv"
    atteso.to_csv(file, sep=";", decimal=",", index=False)
    assert controllo_finale.csv_coerente(file, atteso)
    modificato = atteso.assign(magazzino_cartoni=8028.87)
    modificato.to_csv(file, sep=";", decimal=",", index=False)
    assert not controllo_finale.csv_coerente(file, atteso)


def test_selezione_non_dipende_dal_numero_di_vittorie():
    esito = {
        "metodo_selezionato": "sn",
        "validazione_selezione": {
            "riepilogo": {
                "sn": {"RMSE medio": 964.6, "Vittorie RMSE": 1},
                "hw": {"RMSE medio": 1100.0, "Vittorie RMSE": 8},
            }
        },
    }
    assert controllo_finale.selezione_corretta(esito)
    esito["metodo_selezionato"] = "hw"
    assert not controllo_finale.selezione_corretta(esito)
