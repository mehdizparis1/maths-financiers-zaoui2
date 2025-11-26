# maths-financiers-zaoui2
# Maths financières – Modèle binomial & arbitrage

Ce dépôt contient une implémentation pédagogique du **modèle binomial** pour la valorisation
d'options européennes (call / put), avec :

- modèle **à une période** (1-step),
- modèle **à N périodes** (multi-step, arbre recombinant),
- calcul de la **probabilité risque neutre**,
- construction du **portefeuille de réplication** (Δ, B),
- vérification des **conditions de non-arbitrage**,
- détection simple de situations d'arbitrage si les prix de marché sont incohérents.

Le code est écrit en **Python 3**, sans dépendances lourdes (juste `numpy` pour le multi-périodes).

---

## Contenu

- `src/binomial_model.py`  
  Implémentation des fonctions principales :

  - `check_no_arbitrage(S0, u, d, r)`  
  - `price_binomial_one_period(...)`  
  - `price_binomial_n_periods(...)`  

- `notebooks/01_binomial_intro.ipynb`  
  Notebook d'exemples numériques avec quelques cas inspirés d'exercices de cours.

---

## Installation

```bash
git clone https://github.com/TON_PSEUDO/maths-financieres-binomial-options.git
cd maths-financieres-binomial-options
python -m venv venv
source venv/bin/activate  # sous Windows: venv\Scripts\activate
pip install -r requirements.txt
