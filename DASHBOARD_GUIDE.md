# Dashboard guide

Research only. No real account inputs or operational lending decisions.

Run with Python 3.13 (the locally tested runtime) in a clean virtual environment:

```bash
python -m pip install -r requirements.txt
python -m unittest -v test_dashboard
python -m streamlit run streamlit_app.py
```

Seven pages cover the frozen evaluation, selected aggregate evidence, cost scenarios and illustrative scorecard bins. Synthetic bin combinations are not validated financial histories. They do not represent real clients. Only the scorecard is reconstructed from frozen exact points, its intercept-derived base, and archived reason mapping; XGBoost is compared through aggregate archived results. No model binaries or training data are required at runtime.

The release candidate has no live data connectors, identification fields, file-upload widgets, or external model API. It compares only the three frozen historical cost scenarios. Source records and original classifier artifacts remain outside the package. The modelling source is provided separately for inspection; a clean-room training reproduction has not been verified.
