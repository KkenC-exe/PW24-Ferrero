"""
genera_dati.py
==============
Genera la serie storica SINTETICA della domanda mensile di 4 articoli Ferrero
e la salva in dati/domanda_ferrero.csv.

Tutti i parametri sono IPOTESI del modello: vanno dichiarati e motivati nel
rapporto e, dove possibile, calibrati con fonti pubbliche (Google Trends per
la forma della stagionalità natalizia/pasquale, report di settore dolciario).

Modello moltiplicativo:
    domanda = livello x trend x indice stagionale x effetto Pasqua x promozioni x rumore

Uso:
    python genera_dati.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from dateutil.easter import easter

SEED = 42
INIZIO = "2021-01-01"
N_MESI = 60  # 5 anni: 5 cicli stagionali completi

CARTELLA_DATI = Path(__file__).resolve().parent / "dati"
FILE_CSV = CARTELLA_DATI / "domanda_ferrero.csv"

UNITA = "cartoni di spedizione"
PERIMETRO = (
    "un centro distributivo regionale (ipotesi): domanda mensile "
    "della grande distribuzione e dei grossisti"
)

# Indici stagionali mensili (gennaio ... dicembre). Vengono normalizzati
# in modo che la loro media sia 1: la stagionalità non cambia il livello annuo.
# Ferrero Rocher: picco fortissimo a novembre-dicembre (Natale)
INDICI_ROCHER = [0.55, 0.50, 0.55, 0.60, 0.65, 0.70, 0.65, 0.60, 0.85, 1.20, 1.80, 2.40]
# Ovetti Kinder: base con rialzo primaverile e minimo estivo; a questa si somma l'effetto Pasqua (data mobile)
INDICI_OVETTI = [0.70, 0.75, 1.00, 1.15, 0.85, 0.65, 0.55, 0.50, 0.60, 0.70, 0.75, 0.80]

# ---------------------------------------------------------------------------
# Stime economiche indicative (non sono costi interni Ferrero)
#
# Formula concettuale:
#   prezzo pubblico di riferimento netto IVA x quota ipotetica attribuita al
#   produttore x fattore economico didattico.
# Tutti i coefficienti sono assunzioni esplicite di scenario, non margini o
# costi industriali osservati. Il fattore 0,55 NON deriva da un benchmark di
# un'altra impresa: serve soltanto a produrre valori illustrativi modificabili.
# Le quantità in cartoni restano i risultati fisici principali del progetto.
# Dettagli, fonti e limiti: README.md, sezione 7.
FATTORE_IVA_10 = 1.10
QUOTA_DA_SCAFFALE = 0.70
QUOTA_DA_INGROSSO = 0.85
FATTORE_ECONOMICO_DIDATTICO = 0.55

ARTICOLI = {
    "Nutella": dict(
        sigla="A",
        nome="Nutella",
        pattern="Quasi stazionario (+1,5% annuo) + rumore",
        livello=14000,
        # 12 vasetti da 750 g; prezzo al dettaglio rilevato a 6,49 € IVA inclusa.
        # Proxy: prezzo netto IVA x 12 x quota produttore x fattore economico didattico.
        costo_cartone=round(6.49 / FATTORE_IVA_10 * 12 * QUOTA_DA_SCAFFALE * FATTORE_ECONOMICO_DIDATTICO, 1),
        crescita_annua=0.015,
        indici=None,
        effetto_pasqua=0.0,
        cv=0.035,
        promo={"2022-05": 1.08, "2023-10": 1.10, "2024-06": 1.08},
        ipotesi=(
            "Prodotto maturo a domanda molto stabile; crescita annua lieve (1,5%); "
            "rumore contenuto (3,5%) e poche promozioni da volantino GDO."
        ),
    ),
    "Kinder_Bueno": dict(
        sigla="B",
        nome="Kinder Bueno",
        pattern="Trend crescente",
        livello=8500,
        # Confezione/cartone da 30 T2 da 43 g; prezzo 27,01 € IVA inclusa (10%).
        costo_cartone=round(27.01 / FATTORE_IVA_10 * QUOTA_DA_INGROSSO * FATTORE_ECONOMICO_DIDATTICO, 1),
        crescita_annua=0.06,
        indici=None,
        effetto_pasqua=0.0,
        cv=0.05,
        promo={"2021-11": 1.12, "2023-03": 1.10, "2024-09": 1.12},
        ipotesi=(
            "Crescita del 6% annuo (ipotesi: espansione del marchio Kinder e nuovi formati); "
            "rumore del 5%."
        ),
    ),
    "Ferrero_Rocher": dict(
        sigla="C",
        nome="Ferrero Rocher",
        pattern="Forte stagionalità (Natale)",
        livello=6000,
        # Cartone da 5 confezioni T16 da 200 g; prezzo pubblicato 36,30 €.
        # L'IVA non è indicata chiaramente nella scheda consultata: nel modello
        # si assume inclusa e si divide per 1,10; se fosse esclusa, la stima
        # sarebbe circa 17,0 € anziché 15,4 €. Vedi README.md, sezione “Limiti e interpretazione”.
        costo_cartone=round(36.30 / FATTORE_IVA_10 * QUOTA_DA_INGROSSO * FATTORE_ECONOMICO_DIDATTICO, 1),
        crescita_annua=0.02,
        indici=INDICI_ROCHER,
        effetto_pasqua=0.0,
        cv=0.06,
        promo={"2022-11": 1.15, "2023-11": 1.15, "2024-11": 1.12},
        ipotesi=(
            "Picco fortissimo a novembre-dicembre (Natale), minimo estivo; "
            "promozioni concentrate nel periodo pre-natalizio; rumore del 6%."
        ),
    ),
    "Ovetti_Kinder": dict(
        sigla="D",
        nome="Ovetti Kinder (Pasqua)",
        pattern="Forte stagionalità (Pasqua mobile) + trend",
        livello=3500,
        # Cartone da 48 ovetti; prezzo all'ingrosso pubblicato 69,09 € IVA esclusa.
        costo_cartone=round(69.09 * QUOTA_DA_INGROSSO * FATTORE_ECONOMICO_DIDATTICO, 1),
        crescita_annua=0.05,
        indici=INDICI_OVETTI,
        effetto_pasqua=0.55,
        cv=0.07,
        promo={"2022-03": 1.10, "2024-03": 1.12},
        ipotesi=(
            "Rialzo primaverile di base e picco nelle 3 settimane precedenti Pasqua (data mobile: marzo o aprile); "
            "minimo estivo; crescita di fondo del 5%; rumore del 7%."
        ),
    ),
}


# La generazione è sintetica: livelli, trend, stagionalità e promozioni sono ipotesi di scenario, non dati aziendali reali.
def quota_pasqua(mesi, giorni=21):
    """Per ogni mese, quota (0-1) delle `giorni` giornate prima di Pasqua che cade in quel mese."""
    quote = []
    for m in mesi:
        pasqua = pd.Timestamp(easter(m.year))
        finestra = pd.date_range(pasqua - pd.Timedelta(days=giorni), periods=giorni)
        quote.append(np.mean([(g.year == m.year and g.month == m.month) for g in finestra]))
    return np.array(quote)


def genera_serie(spec, mesi, rng):
    """Costruisce la serie di un articolo secondo il modello moltiplicativo."""
    n = len(mesi)
    t = np.arange(n)

    trend = (1 + spec["crescita_annua"]) ** (t / 12)

    indici = np.ones(12) if spec["indici"] is None else np.array(spec["indici"], dtype=float)
    indici = indici / indici.mean()
    stagionale = indici[mesi.month.values - 1]

    pasqua = 1 + spec["effetto_pasqua"] * quota_pasqua(mesi)

    promo = np.ones(n)
    etichette = mesi.strftime("%Y-%m")
    for mese, fattore in spec["promo"].items():
        promo[etichette == mese] = fattore

    rumore = np.clip(1 + rng.normal(0, spec["cv"], n), 0.5, None)

    return spec["livello"] * trend * stagionale * pasqua * promo * rumore


def genera_dataset(seed=SEED):
    """Restituisce il DataFrame con la colonna 'data' e una colonna per articolo."""
    rng = np.random.default_rng(seed)
    mesi = pd.date_range(start=INIZIO, periods=N_MESI, freq="MS")
    df = pd.DataFrame({"data": mesi})
    for colonna, spec in ARTICOLI.items():
        df[colonna] = np.rint(genera_serie(spec, mesi, rng)).astype(int)
    return df


def salva_csv(percorso=FILE_CSV):
    """Genera il dataset, crea se necessario la cartella di destinazione e salva il CSV senza indice numerico aggiuntivo. Restituisce anche il DataFrame appena creato."""
    df = genera_dataset()
    Path(percorso).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(percorso, index=False)
    return df


if __name__ == "__main__":
    dati = salva_csv()
    print(f"File salvato in: {FILE_CSV}")
    print(f"Unità: {UNITA} | Perimetro: {PERIMETRO}\n")
    nomi_mesi = ["gen", "feb", "mar", "apr", "mag", "giu", "lug", "ago", "set", "ott", "nov", "dic"]
    for colonna, spec in ARTICOLI.items():
        medie_mese = dati.groupby(dati["data"].dt.month)[colonna].mean()
        print(
            f"{spec['nome']:<24} media {dati[colonna].mean():>8.0f} | "
            f"picco {nomi_mesi[medie_mese.idxmax() - 1]} | minimo {nomi_mesi[medie_mese.idxmin() - 1]}"
        )
    print()
    print(dati.head(12).to_string(index=False))
