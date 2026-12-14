# Tick-gen-backtester
A complete, production-grade synthetic Limit Order Book (LOB) tick generator and multi-timeframe intraday scalping backtesting engine

## Interactive Dashboard

Codespaces / Linux:
```bash
streamlit run dashboard.py
```

Windows:
```bat
launch_dashboard.bat
```

## Streamlit Community Cloud Deployment

1. Push this repository to GitHub.
2. Go to [share.streamlit.io](https://share.streamlit.io) and create a new app from this repo.
3. Set the main file to `dashboard.py`.
4. Streamlit Cloud reads `requirements.txt` and `packages.txt` (`build-essential`, `gcc`) to compile `lob_engine.pyx` automatically.
5. The dashboard performs an automatic `setup.py build_ext --inplace` check on first boot.
