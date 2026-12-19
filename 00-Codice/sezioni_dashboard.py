"""Registro e dispatcher delle sezioni principali della dashboard."""
from __future__ import annotations

from collections.abc import Callable, Mapping

MAX_STAGIONALITA = 2.0

SEZIONI_DASHBOARD = (
    "Previsioni",
    "Accuratezza",
    "Scorte",
    "Scenari",
    "Articoli",
    "Metodo e limiti",
)


def renderizza_sezione(sezione: str, renderer: Mapping[str, Callable[[], object]]) -> object:
    """Esegue il renderer della sezione selezionata, rifiutando chiavi non note."""
    if sezione not in SEZIONI_DASHBOARD:
        raise ValueError(f"Sezione dashboard non riconosciuta: {sezione!r}.")
    funzione = renderer.get(sezione)
    if funzione is None or not callable(funzione):
        raise ValueError(f"Renderer non configurato per la sezione {sezione!r}.")
    return funzione()
