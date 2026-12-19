"""Funzioni pure di supporto alla presentazione degli scenari della dashboard."""
from __future__ import annotations

import csv
import hashlib
import io
import math
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd



def impronta_file(percorso: str | Path) -> tuple[int, int, str]:
    """Restituisce mtime, dimensione e SHA-256 per invalidare cache su file modificati.

    Il contenuto viene letto una sola volta. Se il file cambia durante la lettura,
    l'operazione fallisce esplicitamente invece di restituire una chiave incoerente.
    """
    file = Path(percorso)
    try:
        prima = file.stat()
        contenuto = file.read_bytes()
        dopo = file.stat()
    except OSError as errore:
        raise ValueError(f"Impossibile calcolare l'impronta di {file.name}: {errore}.") from errore
    if prima.st_mtime_ns != dopo.st_mtime_ns or prima.st_size != dopo.st_size or len(contenuto) != dopo.st_size:
        raise ValueError(f"Il file {file.name} è cambiato durante la lettura; riprovare.")
    return dopo.st_mtime_ns, dopo.st_size, hashlib.sha256(contenuto).hexdigest()


def autocorrelazione_campionaria(errori: Sequence[float], max_lag: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Calcola l'ACF campionaria con prodotti incrociati centrati.

    Per ogni ritardo k restituisce sum((e[t]-media)(e[t-k]-media)) /
    sum((e[t]-media)^2). La funzione è descrittiva e non esegue test inferenziali.
    """
    valori = np.asarray(errori, dtype=float)
    if valori.ndim != 1 or valori.size < 2 or not np.isfinite(valori).all():
        raise ValueError("Gli errori ACF devono essere un array monodimensionale con almeno due valori finiti.")
    if (not isinstance(max_lag, (int, np.integer)) or isinstance(max_lag, (bool, np.bool_))
            or max_lag < 1):
        raise ValueError("max_lag deve essere un intero positivo.")
    ritardi = np.arange(1, min(int(max_lag), valori.size - 1) + 1, dtype=int)
    centrati = valori - float(np.mean(valori))
    denominatore = float(np.dot(centrati, centrati))
    if not np.isfinite(denominatore) or denominatore <= 0:
        return ritardi, np.zeros(ritardi.size, dtype=float)
    valori_acf = np.asarray([
        float(np.dot(centrati[k:], centrati[:-k]) / denominatore)
        for k in ritardi
    ], dtype=float)
    if not np.isfinite(valori_acf).all():
        raise ValueError("L'ACF non è rappresentabile numericamente per questi errori.")
    return ritardi, valori_acf


def valida_dataset_domanda(
    df: pd.DataFrame,
    articoli: Sequence[str],
    min_mesi: int = 42,
) -> pd.DataFrame:
    """Valida struttura e dominio del CSV prima di avviare i modelli.

    Il progetto usa una scomposizione moltiplicativa, che richiede valori di
    domanda strettamente positivi. La funzione non modifica il file su disco;
    restituisce una copia con date e valori numerici normalizzati.
    """
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("Il CSV della domanda è vuoto o non è una tabella valida.")
    if df.columns.has_duplicates:
        duplicati = df.columns[df.columns.duplicated()].tolist()
        raise ValueError(f"Il CSV contiene nomi di colonna duplicati: {duplicati}.")
    attese = ["data", *list(articoli)]
    mancanti = [c for c in attese if c not in df.columns]
    extra = [c for c in df.columns if c not in attese]
    if mancanti or extra:
        raise ValueError(
            f"Colonne CSV non conformi. Attese: {attese}; mancanti: {mancanti}; non previste: {extra}."
        )
    if len(df) < min_mesi:
        raise ValueError(f"Servono almeno {min_mesi} mesi di domanda; nel CSV ne risultano {len(df)}.")

    # I dati sono identificati per nome di colonna, non per posizione: un CSV
    # riordinato resta valido e viene normalizzato all'ordine canonico atteso.
    risultato = df.loc[:, attese].copy()
    date = pd.to_datetime(risultato["data"], errors="coerce")
    if date.isna().any():
        raise ValueError("La colonna 'data' contiene date mancanti o non interpretabili.")
    date_idx = pd.DatetimeIndex(date)
    if date_idx.has_duplicates or not date_idx.is_monotonic_increasing:
        raise ValueError("Le date devono essere uniche e ordinate cronologicamente.")
    inizi_mese = date_idx.to_period("M").to_timestamp()
    if not date_idx.equals(inizi_mese):
        raise ValueError("Ogni data deve corrispondere al primo giorno del mese.")
    attese_date = pd.date_range(start=date_idx[0], periods=len(date_idx), freq="MS")
    if not date_idx.equals(attese_date):
        raise ValueError("La serie deve contenere mesi consecutivi, senza buchi temporali.")
    risultato["data"] = date_idx

    for colonna in articoli:
        try:
            valori = pd.to_numeric(risultato[colonna], errors="raise").to_numpy(dtype=float)
        except (TypeError, ValueError) as errore:
            raise ValueError(f"La colonna '{colonna}' contiene valori non numerici.") from errore
        if not np.isfinite(valori).all():
            raise ValueError(f"La colonna '{colonna}' contiene valori mancanti o non finiti.")
        if np.any(valori <= 0):
            raise ValueError(
                f"La colonna '{colonna}' contiene domanda nulla o negativa. "
                "Il modello moltiplicativo di questo progetto richiede valori strettamente positivi."
            )
        risultato[colonna] = valori
    return risultato


def carica_csv_domanda(
    percorso: str | Path,
    articoli: Sequence[str],
    min_mesi: int = 42,
) -> pd.DataFrame:
    """Legge e valida un CSV della domanda, convertendo gli errori in messaggi chiari.

    Supporta UTF-8 con o senza BOM e i separatori comuni (, ; tab e |).
    Il contenuto letto una sola volta viene usato sia per controllare
    l'intestazione sia per il parsing, evitando letture incoerenti del file.
    """
    percorso = Path(percorso)
    try:
        contenuto = percorso.read_text(encoding="utf-8-sig")
    except FileNotFoundError as errore:
        raise ValueError(f"File CSV della domanda non trovato: {percorso.name}.") from errore
    except UnicodeDecodeError as errore:
        raise ValueError(
            f"Il file {percorso.name} non è codificato in UTF-8. "
            "Salvalo come CSV UTF-8 e riprova."
        ) from errore
    except OSError as errore:
        raise ValueError(f"Impossibile leggere il file CSV {percorso.name}: {errore}.") from errore

    if not contenuto.strip():
        raise ValueError(f"Il file CSV {percorso.name} è vuoto.")

    # Sniffer è utile per esportazioni da Excel; in caso di intestazioni
    # ambigue, si usa la virgola standard senza tentare inferenze aggressive.
    try:
        dialetto = csv.Sniffer().sniff(contenuto[:8192], delimiters=",;\t|")
        separatore = dialetto.delimiter
    except csv.Error:
        separatore = ","

    try:
        lettore = csv.reader(io.StringIO(contenuto), delimiter=separatore, strict=True)
        intestazione = next(lettore, None)
    except csv.Error as errore:
        raise ValueError(f"Intestazione CSV malformata nel file {percorso.name}: {errore}.") from errore

    if not intestazione or not any(nome.strip() for nome in intestazione):
        raise ValueError(f"Il file CSV {percorso.name} non contiene un'intestazione valida.")
    intestazione = [nome.strip() for nome in intestazione]
    vuote = [i + 1 for i, nome in enumerate(intestazione) if not nome]
    if vuote:
        raise ValueError(f"Il CSV contiene nomi di colonna vuoti nelle posizioni: {vuote}.")
    duplicati = sorted({nome for nome in intestazione if intestazione.count(nome) > 1})
    if duplicati:
        raise ValueError(f"Il CSV contiene nomi di colonna duplicati: {duplicati}.")

    # pandas può interpretare una riga con campi in eccesso usando il primo
    # campo come indice implicito; il controllo esplicito evita che un CSV
    # strutturalmente rotto prosegua fino alla validazione delle date.
    try:
        for numero_riga, campi in enumerate(
            csv.reader(io.StringIO(contenuto), delimiter=separatore, strict=True), start=1
        ):
            if not campi or (len(campi) == 1 and not campi[0].strip()):
                continue
            if len(campi) != len(intestazione):
                raise ValueError(
                    f"Riga {numero_riga} del CSV malformata: attesi "
                    f"{len(intestazione)} campi, trovati {len(campi)}."
                )
    except csv.Error as errore:
        raise ValueError(f"Il file CSV {percorso.name} è malformato: {errore}.") from errore

    try:
        dati = pd.read_csv(
            io.StringIO(contenuto),
            sep=separatore,
            encoding="utf-8",
            on_bad_lines="error",
        )
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError, csv.Error) as errore:
        raise ValueError(f"Il file CSV {percorso.name} è malformato o non leggibile: {errore}.") from errore
    except (ValueError, OSError) as errore:
        raise ValueError(f"Impossibile interpretare il file CSV {percorso.name}: {errore}.") from errore

    # Allinea i nomi ai controlli di intestazione già eseguiti, senza alterare
    # i valori del dataset.
    dati.columns = intestazione
    return valida_dataset_domanda(dati, list(articoli), min_mesi=min_mesi)

def variazioni_scenari_per_articolo(
    scenari: pd.DataFrame,
    colonne: Sequence[str],
    colonna_scenario: str = "Scenario",
    colonna_articolo: str = "Articolo",
) -> pd.DataFrame:
    """Calcola variazioni percentuali rispetto al primo scenario di ciascun articolo.

    Un confronto percentuale tra articoli diversi non è una base appropriata per
    interpretare l'effetto di uno scenario. Per questo ogni articolo usa come
    riferimento il proprio primo scenario registrato. Se il valore di riferimento
    è nullo o non finito, la variazione è lasciata non definita (NaN).

    L'ordine delle righe è quello originale del DataFrame.
    """
    colonne = list(colonne)
    richieste = [colonna_scenario, colonna_articolo, *colonne]
    mancanti = [c for c in richieste if c not in scenari.columns]
    if mancanti:
        raise ValueError(f"Colonne mancanti per il confronto degli scenari: {mancanti}")

    output = []
    riferimenti: dict[object, pd.Series] = {}
    for _, riga in scenari.iterrows():
        articolo = riga[colonna_articolo]
        if articolo not in riferimenti:
            riferimenti[articolo] = riga
        riferimento = riferimenti[articolo]
        risultato = {
            colonna_scenario: riga[colonna_scenario],
            colonna_articolo: articolo,
            "Scenario di riferimento": riferimento[colonna_scenario],
        }
        for colonna in colonne:
            base = riferimento[colonna]
            corrente = riga[colonna]
            if pd.notna(base) and pd.notna(corrente) and math.isfinite(float(base)) \
                    and math.isfinite(float(corrente)) and float(base) > 0:
                risultato[f"{colonna} (%)"] = (float(corrente) / float(base) - 1) * 100
            else:
                risultato[f"{colonna} (%)"] = float("nan")
        output.append(risultato)

    nomi_output = [colonna_scenario, colonna_articolo, "Scenario di riferimento"]
    nomi_output.extend(f"{colonna} (%)" for colonna in colonne)
    return pd.DataFrame(output, columns=nomi_output)
