"""Leave-one-match-out folds with a same-provider val match (design §2).

Fold i tests the i-th match of list_game_ids(). Val = the next match of the same provider
(cyclic); WCSF has a single match, so its fold validates on IDSSE J03WMX.
"""

from __future__ import annotations

from src.common.load import list_game_ids
from src.common.splits import leave_one_match_out

PROVIDERS = ("idsse", "metrica", "wcsf_groningen")
PROVIDER_LABEL = {"idsse": "IDSSE", "metrica": "Metrica", "wcsf_groningen": "WCSF"}
FALLBACK_VAL = "idsse_DFL-MAT-J03WMX"


def provider(game_id: str) -> str:
    for p in PROVIDERS:
        if game_id.startswith(p + "_"):
            return p
    raise ValueError(f"unknown provider for {game_id}")


def val_for(test_id: str, game_ids: list[str]) -> str:
    same = [g for g in game_ids if provider(g) == provider(test_id)]
    if len(same) > 1:
        return same[(same.index(test_id) + 1) % len(same)]
    return FALLBACK_VAL


def lomo_folds() -> list[dict]:
    """[{fold, test, val, train, provider}] for the 11 matches, in list_game_ids() order."""
    ids = list_game_ids()
    out = []
    for i, g in enumerate(ids):
        v = val_for(g, ids)
        fold = next(f for t, f in leave_one_match_out(ids, val_game=v) if t == g)
        assert fold["val"] == [v] and fold["test"] == [g] and len(fold["train"]) == len(ids) - 2
        out.append({"fold": i, "test": g, "val": v, "train": fold["train"], "provider": provider(g)})
    return out
