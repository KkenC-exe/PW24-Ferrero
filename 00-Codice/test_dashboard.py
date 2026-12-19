"""Test delle funzioni pure che supportano la presentazione degli scenari."""
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from genera_dati import ARTICOLI, genera_dataset
from utilita_dashboard import (
    autocorrelazione_campionaria,
    carica_csv_domanda,
    impronta_file,
    valida_dataset_domanda,
    variazioni_scenari_per_articolo,
)
from componenti_dashboard import fmt, iso, nome_articolo
from sezioni_dashboard import SEZIONI_DASHBOARD, renderizza_sezione


class TestValidazioneDatasetDomanda(unittest.TestCase):
    def setUp(self):
        self.df = genera_dataset()

    def test_dataset_generato_valido(self):
        validato = valida_dataset_domanda(self.df, list(ARTICOLI), min_mesi=42)
        self.assertEqual(len(validato), 60)
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(validato["data"]))

    def test_rifiuta_colonne_mancanti(self):
        with self.assertRaisesRegex(ValueError, "Colonne CSV non conformi"):
            valida_dataset_domanda(self.df.drop(columns=["Nutella"]), list(ARTICOLI))

    def test_normalizza_csv_con_colonne_nello_ordine_diverso(self):
        riordinato = self.df[["Kinder_Bueno", "data", "Ovetti_Kinder", "Nutella", "Ferrero_Rocher"]]
        validato = valida_dataset_domanda(riordinato, list(ARTICOLI))
        self.assertEqual(list(validato.columns), ["data", *list(ARTICOLI)])
        pd.testing.assert_series_equal(validato["Nutella"], self.df["Nutella"], check_dtype=False)

    def test_rifiuta_nomi_di_colonna_duplicati(self):
        duplicato = pd.concat([self.df, self.df[["Nutella"]]], axis=1)
        with self.assertRaisesRegex(ValueError, "nomi di colonna duplicati"):
            valida_dataset_domanda(duplicato, list(ARTICOLI))

    def test_rifiuta_mesi_mancanti_o_date_disordinate(self):
        troppo_corto = self.df.iloc[:40].copy()
        with self.assertRaisesRegex(ValueError, "almeno 42 mesi"):
            valida_dataset_domanda(troppo_corto, list(ARTICOLI))
        con_buco = self.df.drop(index=10).reset_index(drop=True)
        with self.assertRaisesRegex(ValueError, "mesi consecutivi"):
            valida_dataset_domanda(con_buco, list(ARTICOLI))
        disordinate = self.df.copy()
        disordinate.loc[[1, 2], "data"] = disordinate.loc[[2, 1], "data"].to_numpy()
        with self.assertRaisesRegex(ValueError, "ordinate cronologicamente"):
            valida_dataset_domanda(disordinate, list(ARTICOLI))

    def test_rifiuta_domanda_zero_per_modello_moltiplicativo(self):
        dati = self.df.copy()
        dati.loc[0, "Nutella"] = 0
        with self.assertRaisesRegex(ValueError, "strettamente positivi"):
            valida_dataset_domanda(dati, list(ARTICOLI))

    def test_rifiuta_valori_non_numerici(self):
        dati = self.df.copy()
        dati["Kinder_Bueno"] = dati["Kinder_Bueno"].astype(object)
        dati.loc[0, "Kinder_Bueno"] = "non-numero"
        with self.assertRaisesRegex(ValueError, "non numerici"):
            valida_dataset_domanda(dati, list(ARTICOLI))




class TestCaricamentoCSVRobusto(unittest.TestCase):
    def setUp(self):
        self.df = genera_dataset()
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.percorso = Path(self.temp.name) / "domanda.csv"

    def _scrivi(self, contenuto, encoding="utf-8"):
        self.percorso.write_text(contenuto, encoding=encoding)

    def test_carica_csv_standard(self):
        self.df.to_csv(self.percorso, index=False)
        ottenuto = carica_csv_domanda(self.percorso, list(ARTICOLI))
        self.assertEqual(len(ottenuto), len(self.df))
        self.assertEqual(list(ottenuto.columns), ["data", *list(ARTICOLI)])

    def test_carica_csv_con_bom_utf8(self):
        contenuto = self.df.to_csv(index=False)
        self._scrivi("\ufeff" + contenuto)
        ottenuto = carica_csv_domanda(self.percorso, list(ARTICOLI))
        self.assertEqual(len(ottenuto), len(self.df))

    def test_carica_csv_con_punto_e_virgola(self):
        self.df.to_csv(self.percorso, index=False, sep=";")
        ottenuto = carica_csv_domanda(self.percorso, list(ARTICOLI))
        self.assertEqual(len(ottenuto), len(self.df))

    def test_carica_csv_con_separatore_tab(self):
        self.df.to_csv(self.percorso, index=False, sep="\t")
        ottenuto = carica_csv_domanda(self.percorso, list(ARTICOLI))
        self.assertEqual(len(ottenuto), len(self.df))
        self.assertEqual(list(ottenuto.columns), ["data", *list(ARTICOLI)])

    def test_rifiuta_file_vuoto(self):
        self._scrivi("  \n")
        with self.assertRaisesRegex(ValueError, "vuoto"):
            carica_csv_domanda(self.percorso, list(ARTICOLI))

    def test_rifiuta_intestazione_con_colonne_duplicate(self):
        csv_standard = self.df.to_csv(index=False)
        righe = csv_standard.splitlines()
        righe[0] = "data,Nutella,Nutella,Ovetti_Kinder,Ferrero_Rocher"
        self._scrivi("\n".join(righe) + "\n")
        with self.assertRaisesRegex(ValueError, "duplicati"):
            carica_csv_domanda(self.percorso, list(ARTICOLI))

    def test_rifiuta_intestazione_con_colonna_vuota(self):
        csv_standard = self.df.to_csv(index=False)
        righe = csv_standard.splitlines()
        righe[0] = "data,Nutella,,Ovetti_Kinder,Ferrero_Rocher"
        self._scrivi("\n".join(righe) + "\n")
        with self.assertRaisesRegex(ValueError, "vuoti"):
            carica_csv_domanda(self.percorso, list(ARTICOLI))

    def test_rifiuta_colonne_mancanti(self):
        self.df.drop(columns=["Nutella"]).to_csv(self.percorso, index=False)
        with self.assertRaisesRegex(ValueError, "Colonne CSV non conformi"):
            carica_csv_domanda(self.percorso, list(ARTICOLI))

    def test_rifiuta_valori_non_numerici(self):
        dati = self.df.copy()
        dati["Nutella"] = dati["Nutella"].astype(object)
        dati.loc[0, "Nutella"] = "non-un-numero"
        dati.to_csv(self.percorso, index=False)
        with self.assertRaisesRegex(ValueError, "non numerici"):
            carica_csv_domanda(self.percorso, list(ARTICOLI))

    def test_rifiuta_file_non_utf8(self):
        self._scrivi("data,Nutella\n", encoding="latin-1")
        # I byte ASCII sono validi anche in UTF-8; si forza un byte non valido.
        self.percorso.write_bytes(b"data,Nutella\n\xff")
        with self.assertRaisesRegex(ValueError, "UTF-8"):
            carica_csv_domanda(self.percorso, list(ARTICOLI))

    def test_rifiuta_file_inesistente_con_messaggio_chiaro(self):
        with self.assertRaisesRegex(ValueError, "non trovato"):
            carica_csv_domanda(self.percorso, list(ARTICOLI))

    def test_rifiuta_riga_malformata(self):
        contenuto = self.df.to_csv(index=False)
        righe = contenuto.splitlines()
        righe[1] += ",campo_in_eccesso"
        self._scrivi("\n".join(righe) + "\n")
        with self.assertRaisesRegex(ValueError, "malformat"):
            carica_csv_domanda(self.percorso, list(ARTICOLI))

    def test_rifiuta_virgolette_non_chiuse(self):
        contenuto = self.df.to_csv(index=False)
        righe = contenuto.splitlines()
        righe[1] = '"2021-01-01,100,100,100,100'
        self._scrivi("\n".join(righe) + "\n")
        with self.assertRaises(ValueError):
            carica_csv_domanda(self.percorso, list(ARTICOLI))


class TestVariazioniScenariPerArticolo(unittest.TestCase):
    def setUp(self):
        self.dati = pd.DataFrame([
            {"Scenario": "N-base", "Articolo": "Nutella", "Cicliche": 100.0, "Anticipate": 0.0},
            {"Scenario": "N-alto", "Articolo": "Nutella", "Cicliche": 120.0, "Anticipate": 10.0},
            {"Scenario": "K-base", "Articolo": "Kinder", "Cicliche": 200.0, "Anticipate": 5.0},
            {"Scenario": "K-basso", "Articolo": "Kinder", "Cicliche": 150.0, "Anticipate": 0.0},
        ])

    def test_ogni_articolo_usa_il_proprio_primo_scenario(self):
        risultato = variazioni_scenari_per_articolo(self.dati, ["Cicliche"])
        self.assertEqual(risultato["Scenario di riferimento"].tolist(),
                         ["N-base", "N-base", "K-base", "K-base"])
        self.assertAlmostEqual(risultato.loc[1, "Cicliche (%)"], 20.0)
        self.assertAlmostEqual(risultato.loc[3, "Cicliche (%)"], -25.0)
        self.assertAlmostEqual(risultato.loc[0, "Cicliche (%)"], 0.0)
        self.assertAlmostEqual(risultato.loc[2, "Cicliche (%)"], 0.0)

    def test_riferimento_nullo_produce_variazione_non_definita(self):
        risultato = variazioni_scenari_per_articolo(self.dati, ["Anticipate"])
        self.assertTrue(pd.isna(risultato.loc[1, "Anticipate (%)"]))
        self.assertTrue(pd.notna(risultato.loc[3, "Anticipate (%)"]))

    def test_colonne_mancanti_generano_errore_esplicito(self):
        with self.assertRaises(ValueError):
            variazioni_scenari_per_articolo(self.dati, ["Pipeline"])


class TestAutocorrelazioneCampionaria(unittest.TestCase):
    def test_acf_usa_prodotti_incrociati_centrati(self):
        ritardi, acf = autocorrelazione_campionaria([1.0, -1.0, 1.0, -1.0], max_lag=2)
        self.assertEqual(ritardi.tolist(), [1, 2])
        self.assertAlmostEqual(acf[0], -0.75)
        self.assertAlmostEqual(acf[1], 0.50)

    def test_acf_di_errori_costanti_e_zero(self):
        ritardi, acf = autocorrelazione_campionaria([5.0, 5.0, 5.0], max_lag=2)
        self.assertEqual(ritardi.tolist(), [1, 2])
        self.assertTrue((acf == 0).all())

    def test_acf_rifiuta_input_non_finiti(self):
        with self.assertRaisesRegex(ValueError, "finiti"):
            autocorrelazione_campionaria([1.0, float("nan")])


if __name__ == "__main__":
    risultato = unittest.main(verbosity=2, exit=False)
    # unittest.TestProgram non espone exit code in modo diretto; il test runner
    # è utilizzato sia da terminale sia da IDE.
    import sys
    sys.exit(0 if risultato.result.wasSuccessful() else 1)


class TestComponentiDashboard(unittest.TestCase):
    def test_formattatori_usano_formato_italiano_e_iso(self):
        self.assertEqual(fmt(12345.6, 1), "12.345,6")
        self.assertEqual(iso("2025-03-01"), "2025-03-01")
        for colonna, specifica in ARTICOLI.items():
            self.assertEqual(nome_articolo(colonna, ARTICOLI), specifica["nome"])
        self.assertEqual(nome_articolo("non_presente", ARTICOLI), "non_presente")

    def test_dispatcher_esegue_soltanto_la_sezione_selezionata(self):
        chiamate = []
        renderer = {
            nome: (lambda etichetta=nome: chiamate.append(etichetta))
            for nome in SEZIONI_DASHBOARD
        }
        renderizza_sezione("Accuratezza", renderer)
        self.assertEqual(chiamate, ["Accuratezza"])

    def test_dispatcher_rifiuta_sezione_sconosciuta_o_renderer_assente(self):
        with self.assertRaisesRegex(ValueError, "non riconosciuta"):
            renderizza_sezione("Pagina inesistente", {})
        with self.assertRaisesRegex(ValueError, "non configurato"):
            renderizza_sezione("Accuratezza", {})


class TestImprontaFile(unittest.TestCase):
    def test_impronta_cambia_quando_cambia_il_contenuto(self):
        with tempfile.TemporaryDirectory() as cartella:
            percorso = Path(cartella) / "dati.csv"
            percorso.write_text("a,b\n1,2\n", encoding="utf-8")
            prima = impronta_file(percorso)
            percorso.write_text("a,b\n1,3\n", encoding="utf-8")
            seconda = impronta_file(percorso)
        self.assertNotEqual(prima[2], seconda[2])
        self.assertEqual(len(prima), 3)

    def test_impronta_segnala_file_inesistente(self):
        with tempfile.TemporaryDirectory() as cartella:
            with self.assertRaisesRegex(ValueError, "Impossibile calcolare l'impronta"):
                impronta_file(Path(cartella) / "assente.csv")
