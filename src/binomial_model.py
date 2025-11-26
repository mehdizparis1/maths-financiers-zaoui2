
---

## 3️⃣ Code Python : `src/binomial_model.py`

```python
from __future__ import annotations
from dataclasses import dataclass
from typing import Literal, Dict, List, Tuple
import math
import numpy as np


OptionType = Literal["call", "put"]


@dataclass
class OnePeriodResult:
    option_price: float
    delta: float
    B: float
    q_risk_neutral: float
    S_up: float
    S_down: float
    payoff_up: float
    payoff_down: float


def check_no_arbitrage(S0: float, u: float, d: float, r: float) -> Dict[str, object]:
    """
    Vérifie la condition de non-arbitrage dans un modèle binomial à 1 période.

    Hypothèses:
    - S0 > 0
    - 0 < d < 1+r < u  (condition de non-arbitrage classique)

    Paramètres
    ----------
    S0 : float
        Prix initial de l'actif sous-jacent.
    u : float
        Facteur de hausse (par ex. 1.2 pour +20%).
    d : float
        Facteur de baisse (par ex. 0.9 pour -10%).
    r : float
        Taux sans risque par période (simple, pas en facteur).

    Retour
    ------
    dict
        {
          "no_arbitrage": bool,
          "message": str
        }
    """
    rf = 1 + r
    if S0 <= 0:
        return {
            "no_arbitrage": False,
            "message": "S0 doit être strictement positif."
        }
    if not (0 < d < u):
        return {
            "no_arbitrage": False,
            "message": "On attend généralement 0 < d < u. Arbitrage possible si d >= u."
        }

    # condition classique de non-arbitrage: d < 1+r < u
    if d < rf < u:
        return {
            "no_arbitrage": True,
            "message": f"Condition de non-arbitrage vérifiée: d={d:.4f} < 1+r={rf:.4f} < u={u:.4f}."
        }
    else:
        msg = (
            f"Condition de non-arbitrage violée: d={d:.4f}, 1+r={rf:.4f}, u={u:.4f}. "
            "Il existe a priori une opportunité d'arbitrage sur l'actif risqué et l'actif sans risque."
        )
        return {
            "no_arbitrage": False,
            "message": msg
        }


def payoff_option(S: float, K: float, option_type: OptionType) -> float:
    """Payoff d'une option européenne (call ou put) à maturité."""
    if option_type == "call":
        return max(S - K, 0.0)
    elif option_type == "put":
        return max(K - S, 0.0)
    else:
        raise ValueError("option_type doit être 'call' ou 'put'.")


def price_binomial_one_period(
    S0: float,
    K: float,
    u: float,
    d: float,
    r: float,
    option_type: OptionType = "call",
) -> OnePeriodResult:
    """
    Modèle binomial à 1 période.

    - On suppose que l'actif peut aller à:
        S_up   = S0 * u
        S_down = S0 * d
    - Taux sans risque (simple) par période : r
      facteur sans risque: 1 + r

    Probabilité risque neutre:
        q = ( (1+r) - d ) / (u - d)

    Prix de l'option:
        C0 = (1 / (1+r)) * ( q * payoff_up + (1-q) * payoff_down )

    Portefeuille de réplication (Δ, B) solution de:
        Δ * S0 * u   + B * (1+r) = payoff_up
        Δ * S0 * d   + B * (1+r) = payoff_down

    Retourne un objet OnePeriodResult détaillant tous ces éléments.
    """
    rf = 1 + r

    # états futurs
    S_up = S0 * u
    S_down = S0 * d

    payoff_up = payoff_option(S_up, K, option_type)
    payoff_down = payoff_option(S_down, K, option_type)

    # probabilité risque neutre
    if u == d:
        raise ValueError("u et d ne peuvent pas être égaux dans ce cadre.")
    q = (rf - d) / (u - d)

    # prix par espérance risque neutre
    option_price = (q * payoff_up + (1 - q) * payoff_down) / rf

    # portefeuille de réplication
    # On résout le système:
    #   Δ * S0 * u   + B * rf = payoff_up
    #   Δ * S0 * d   + B * rf = payoff_down
    #
    # Soustraction:
    #   Δ * S0 * (u - d) = payoff_up - payoff_down
    delta = (payoff_up - payoff_down) / (S0 * (u - d))

    # Puis on remplace pour trouver B:
    B = (payoff_up - delta * S0 * u) / rf

    return OnePeriodResult(
        option_price=option_price,
        delta=delta,
        B=B,
        q_risk_neutral=q,
        S_up=S_up,
        S_down=S_down,
        payoff_up=payoff_up,
        payoff_down=payoff_down,
    )


def price_binomial_n_periods(
    S0: float,
    K: float,
    u: float,
    d: float,
    r: float,
    N: int,
    option_type: OptionType = "call",
    american: bool = False,
) -> Dict[str, object]:
    """
    Modèle binomial à N périodes (arbre recombinateur).

    Hypothèses:
    - pas de dividende
    - même u, d, r à chaque période
    - option européenne ou américaine (si american=True)

    Méthode:
    - construction des prix de l'actif à maturité
    - calcul des payoffs de l'option à maturité
    - rétropropagation (backward induction) avec probabilité risque neutre q

    Retour
    ------
    dict avec les clés:
      - "price": prix de l'option à t=0
      - "tree": matrice (N+1 x N+1) des valeurs de l'option (optionnelle)
      - "q": probabilité risque neutre
    """
    if N <= 0:
        raise ValueError("N doit être un entier >= 1.")

    rf = 1 + r
    if u == d:
        raise ValueError("u et d ne peuvent pas être égaux.")
    q = (rf - d) / (u - d)

    # prix de l'actif à maturité: S0 * u^j * d^(N-j), j=0..N
    stock_prices_T = np.array([S0 * (u ** j) * (d ** (N - j)) for j in range(N + 1)])

    # payoffs à maturité
    option_values = np.array(
        [payoff_option(S, K, option_type) for S in stock_prices_T],
        dtype=float,
    )

    # On remonte l'arbre
    # À l'étape k, on a k+1 noeuds
    tree: List[np.ndarray] = [option_values.copy()]

    for step in range(N - 1, -1, -1):
        # valeurs au temps step, de j=0..step
        next_values = np.zeros(step + 1)
        for j in range(step + 1):
            continuation = (q * option_values[j + 1] + (1 - q) * option_values[j]) / rf

            if american:
                # valeur intrinsèque si exercice immédiat au temps 'step'
                S_t = S0 * (u ** j) * (d ** (step - j))
                intrinsic = payoff_option(S_t, K, option_type)
                next_values[j] = max(continuation, intrinsic)
            else:
                next_values[j] = continuation

        option_values = next_values
        tree.append(option_values.copy())

    price0 = option_values[0]

    # on retourne l'arbre dans le bon ordre (t=0 en haut)
    tree_reversed = list(reversed(tree))

    return {
        "price": float(price0),
        "tree": tree_reversed,
        "q": float(q),
        "N": N,
    }
