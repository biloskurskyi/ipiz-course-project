# Portfolio optimization: evolutionary vs gradient method

Course project, "Engineering of Applied Intelligent Applications" (NU "Zaporizhzhia Polytechnic", 2026).
Finds long-only portfolio weights with the maximum Sharpe ratio for 15 US stocks and ETFs
using differential evolution and SLSQP (SciPy), trains on 2019–2023 and checks on 2024–2025.

```
uv sync
uv run streamlit run app.py        # user interface
uv run python experiments.py       # all experiments -> results/ (about 4 minutes)
uv run python diagrams.py          # UML and functional scheme -> results/
```

Prices are downloaded from Yahoo Finance on the first run and cached in `data/prices.csv`.
