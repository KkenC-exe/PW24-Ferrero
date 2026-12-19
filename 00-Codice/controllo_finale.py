"""Verifiche ripetibili sul pacchetto PW24 e riepilogo per la relazione.

Il collaudo grafico e i test di regressione si eseguono separatamente con pytest.
"""

import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import analisi_scenari as scenari
import genera_dati as gd
import modelli as md
from componenti_dashboard import fmt
from sezioni_dashboard import MAX_STAGIONALITA, SEZIONI_DASHBOARD, renderizza_sezione
from utilita_dashboard import (
    autocorrelazione_campionaria,
    carica_csv_domanda,
    impronta_file,
    valida_dataset_domanda,
    variazioni_scenari_per_articolo,
)

CARTELLA = Path(__file__).resolve().parent


def rifiuta(funzione, *argomenti):
    """Solo un errore di validazione conta come rifiuto atteso."""
    try:
        funzione(*argomenti)
    except ValueError:
        return True
    return False


def csv_coerente(percorso, atteso):
    """Verifica intestazioni, ordine, testi e valori numerici di tutte le righe."""
    try:
        letto = pd.read_csv(percorso, sep=";", decimal=",", encoding="utf-8-sig")
        pd.testing.assert_frame_equal(letto, atteso, rtol=1e-10, atol=1e-9, check_exact=False)
    except (OSError, ValueError, AssertionError):
        return False
    return True


def controlli_dati(df):
    articoli = list(gd.ARTICOLI)
    atteso = valida_dataset_domanda(gd.genera_dataset(), articoli)
    yield "60 mesi e quattro articoli", len(df) == 60 and len(articoli) == 4
    yield "Date e domanda riproducibili dal generatore", df.equals(atteso)
    yield (
        "Costi unitari positivi e finiti",
        all(0 < spec["costo_cartone"] < np.inf for spec in gd.ARTICOLI.values()),
    )
    yield "Rifiuto di un mese mancante", rifiuta(valida_dataset_domanda, df.drop(index=5), articoli)
    non_valido = df.copy()
    non_valido.loc[0, articoli[0]] = 0
    yield "Rifiuto di domanda nulla", rifiuta(valida_dataset_domanda, non_valido, articoli)
    with TemporaryDirectory() as cartella:
        copia = Path(cartella) / "prova.csv"
        df.to_csv(copia, sep="\t", index=False)
        yield "Lettura di un CSV con tabulazioni", carica_csv_domanda(copia, articoli).equals(df)
        prima = impronta_file(copia)
        copia.write_bytes(copia.read_bytes().replace(b"data", b"Data", 1))
        yield "Hash sensibile a modifiche a parità di dimensione", prima[2] != impronta_file(copia)[2]


def selezione_corretta(esito):
    riepilogo = esito["validazione_selezione"]["riepilogo"]
    return esito["metodo_selezionato"] == min(riepilogo, key=lambda k: riepilogo[k]["RMSE medio"])


def controlli_previsioni(serie, analisi):
    componenti = [md.scomponi_serie(y) for y in serie.values()]
    yield (
        "Stagionalità massima ammessa dal cursore",
        all(np.min(1 + MAX_STAGIONALITA * (c["indici"] - 1)) > 0.05 for c in componenti),
    )
    yield (
        "Trend a volume medio invariato",
        all(
            np.isclose(md.costruisci_scenario(c, k_trend=1.5).mean(), md.costruisci_scenario(c).mean())
            for c in componenti
        ),
    )
    yield (
        "Residuo nullo lascia solo trend e stagione",
        all(
            np.allclose(md.costruisci_scenario(c, k_var=0), c["trend"] * c["stagionale"])
            for c in componenti
        ),
    )
    yield (
        "Cinque metodi e dodici previsioni future finite",
        all(
            len(a["risultati"]) == 5
            and all(
                len(r["futuro"]) == 12 and np.isfinite(r["futuro"]).all()
                for r in a["risultati"].values()
            )
            for a in analisi.values()
        ),
    )
    yield (
        "Dodici origini distinte da 36 a 47 mesi",
        all(
            list(a["validazione_selezione"]["origini"]) == list(range(36, 48)) for a in analisi.values()
        ),
    )
    yield (
        "Selezione secondo RMSE aggregato",
        all(selezione_corretta(esito) for esito in analisi.values()),
    )
    y = serie["Ovetti_Kinder"].copy()
    y[-12:] *= 1.1
    prova = md.analizza_serie(y, 1, 1, 1, 12)
    yield (
        "Modificare il test degli Ovetti lascia invariata la selezione",
        (
            prova["validazione_selezione"]["riepilogo"]
            == analisi["Ovetti_Kinder"]["validazione_selezione"]["riepilogo"]
        ),
    )
    yield (
        "MASE con denominatore calcolato sul solo training",
        all(
            np.isclose(
                r["metriche"]["MASE"],
                r["metriche"]["MAE"] / np.mean(np.abs(serie[k][12:-12] - serie[k][:-24])),
            )
            for k, a in analisi.items()
            for r in a["risultati"].values()
        ),
    )


def controlli_scorte(tabella):
    base = tabella[tabella["scenario"] == "Base"].set_index("articolo")
    lungo = tabella[tabella["scenario"] == "Lead time 8 settimane"].set_index("articolo")
    servizio = tabella[tabella["scenario"] == "Solo servizio 99%"].set_index("articolo")
    yield (
        "Quattro configurazioni distinte per articolo",
        len(tabella) == 16 and (tabella.groupby("articolo")["scenario"].nunique().tolist() == [4] * 4),
    )
    yield (
        "Metodo fissato per articolo",
        tabella.groupby("articolo")["metodo_fissato"].nunique().eq(1).all(),
    )
    yield (
        "Pipeline quadruplicata da due a otto settimane",
        np.allclose(lungo["pipeline_cartoni"], 4 * base["pipeline_cartoni"]),
    )
    yield (
        "Servizio al 99% aumenta la sicurezza",
        (servizio["scorta_sicurezza_cartoni"] > base["scorta_sicurezza_cartoni"]).all(),
    )
    yield (
        "Sistema uguale a magazzino più pipeline",
        np.allclose(
            tabella["sistema_cartoni"], tabella["magazzino_cartoni"] + tabella["pipeline_cartoni"]
        ),
    )
    yield "Rifiuto di servizio inferiore al 50%", rifiuta(md.calcola_scorte, np.ones(12), 10, 2, 4, 0.49)
    yield "CSV distribuito allineato al ricalcolo completo", csv_coerente(scenari.FILE_OUTPUT, tabella)


def controlli_interfaccia():
    visite = []
    azioni = {nome: lambda n=nome: visite.append(n) for nome in SEZIONI_DASHBOARD}
    for nome in SEZIONI_DASHBOARD:
        renderizza_sezione(nome, azioni)
    yield (
        "Sei sezioni distinte, una chiamata per scelta",
        len(azioni) == 6 and tuple(visite) == SEZIONI_DASHBOARD,
    )
    yield "Rifiuto di una vista assente", rifiuta(renderizza_sezione, "Scorte", {})
    esempio = pd.DataFrame(
        {"Articolo": ["A", "B", "A"], "Scenario": ["a", "b", "c"], "Scorta": [100, 40, 120]}
    )
    confronto = variazioni_scenari_per_articolo(esempio, ["Scorta"])
    yield (
        "Confronto rispetto alla base del singolo articolo",
        np.allclose(confronto["Scorta (%)"], [0, 0, 20]),
    )
    _, acf = autocorrelazione_campionaria([1, -1, 1, -1], 2)
    yield "Autocorrelazione su sequenza nota", np.allclose(acf, [-0.75, 0.5])
    yield "Formattazione italiana", fmt(12345.6, 1) == "12.345,6"


def main() -> bool:
    df = carica_csv_domanda(gd.FILE_CSV, list(gd.ARTICOLI), min_mesi=54)
    serie = {k: df[k].to_numpy(dtype=float) for k in gd.ARTICOLI}
    analisi_base = {k: md.analizza_serie(y, 1, 1, 1, 12) for k, y in serie.items()}
    verifiche = [
        *controlli_dati(df),
        *controlli_previsioni(serie, analisi_base),
        *controlli_scorte(scenari.calcola_risultati()),
        *controlli_interfaccia(),
    ]
    for numero, (voce, ok) in enumerate(verifiche, 1):
        print(f"[{'OK' if ok else 'DA FARE':<7}] Passo {numero}: {voce}")
    superati = sum(bool(ok) for _, ok in verifiche)
    print(f"Passi completati: {superati}/{len(verifiche)}")
    verifica_repository()
    stampa_risultati(df, analisi_base)
    return superati == len(verifiche)


def verifica_repository():
    """Il controllo documentale è separato dagli esiti del software."""
    percorso_relazione = CARTELLA.parent / "01-Relazione" / "PW24_Rapporto_Ferrero.docx"
    # La relazione con i dati dello studente viene consegnata separatamente.
    if not percorso_relazione.is_file():
        return
    repository_url_presente = False
    paragrafo_repository = ""
    try:
        with zipfile.ZipFile(percorso_relazione) as archivio:
            xml_documento = ET.fromstring(archivio.read("word/document.xml"))
        ns_word = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
        for paragrafo in xml_documento.findall(".//w:p", ns_word):
            testo_paragrafo = "".join(t.text or "" for t in paragrafo.findall(".//w:t", ns_word))
            if re.search(r"\bRepository(?:\s+GitHub)?\s*:", testo_paragrafo, flags=re.IGNORECASE):
                paragrafo_repository = testo_paragrafo
                break
        repository_url_presente = bool(
            re.search(
                r"https?://(?:www\.)?github\.com/[^/\s]+/[^/\s]+",
                paragrafo_repository,
                flags=re.IGNORECASE,
            )
            and not re.search(
                r"\[(?:inserire|da compilare|placeholder)", paragrafo_repository, flags=re.IGNORECASE
            )
        )
    except (OSError, KeyError, zipfile.BadZipFile, ET.ParseError):
        repository_url_presente = False

    if repository_url_presente:
        print("[OK     ] Il paragrafo Repository della relazione contiene un URL GitHub.")
        print(
            "          Nota: verificare manualmente che il repository sia pubblico/accessibile e completo."
        )
    else:
        print("[DA FARE] Inserire nella relazione il collegamento reale alla repository GitHub.")
        print("          Verificare il collegamento prima della consegna.")


def stampa_risultati(df, analisi_base):
    print("RISULTATI PER IL RAPPORTO (selezione pre-test, test finale indipendente)")
    print("=" * 78)
    righe, scorte_righe = [], []
    BREVI = {
        "mm": "Media mobile",
        "ses": "Esponenziale",
        "reg": "Regressione",
        "hw": "Holt-Winters",
        "sn": "Naive stagionale",
    }
    for colonna, spec in gd.ARTICOLI.items():
        analisi = analisi_base[colonna]
        migliore = analisi["metodo_selezionato"]
        validazione = analisi["validazione_selezione"]
        metriche = analisi["risultati"][migliore]["metriche"]
        riepilogo = validazione["riepilogo"][migliore]
        righe.append(
            {
                "Articolo": spec["nome"],
                "Metodo selezionato": BREVI[migliore],
                "Origini vinte / 12": riepilogo["Vittorie RMSE"],
                "RMSE aggregato pre-test": round(riepilogo["RMSE medio"], 1),
                "RMSE test": round(metriche["RMSE"], 1),
                "MAPE test %": round(metriche["MAPE %"], 2),
                "MASE test": round(metriche["MASE"], 2),
            }
        )
        s = md.calcola_scorte(analisi["risultati"][migliore]["futuro"], metriche["RMSE"], 2, 4, 0.95)
        scorte_righe.append(
            {
                "Articolo": spec["nome"],
                "Metodo": BREVI[migliore],
                "Cicliche": fmt(s["cicliche"]),
                "Sicurezza": fmt(s["sicurezza"]),
                "Anticipate": fmt(s["anticipate"]),
                "Pipeline": fmt(s["pipeline"]),
                "Magazzino": fmt(s["magazzino"]),
                "Sistema": fmt(s["sistema"]),
            }
        )
    print("\nSelezione su 12 origini mensili pre-test e metriche sul test finale:")
    print(pd.DataFrame(righe).to_string(index=False))
    print("\nScorte di riferimento (LT 2 sett., riordino 4 sett., servizio teorico 95%):")
    print(pd.DataFrame(scorte_righe).to_string(index=False))

    print("\nPasqua mobile, Ovetti Kinder Sorpresa: mese con la domanda più alta tra marzo e aprile")
    d = df.set_index("data")["Ovetti_Kinder"]
    for anno in sorted(set(df["data"].dt.year)):
        if not {3, 4}.issubset(d[d.index.year == anno].index.month):
            continue
        mar, apr = d[f"{anno}-03-01"], d[f"{anno}-04-01"]
        print(
            f"  {anno}: marzo {fmt(mar):>7} | aprile {fmt(apr):>7} -> picco a {'marzo' if mar > apr else 'aprile'}"
        )

    print(
        "\nLa scelta riportata è calcolata prima del test finale. Le metriche finali non vengono usate per selezionare il metodo."
    )


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
