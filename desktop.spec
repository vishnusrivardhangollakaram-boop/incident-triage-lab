import sys
from pathlib import Path

root = Path(SPECPATH)
name = "Incident Triage Lab"
analysis = Analysis(
    [str(root / "desktop_app.py")],
    pathex=[str(root)],
    datas=[(str(root / "incident_models.joblib"), "."), (str(root / "evaluation.json"), ".")],
    hiddenimports=["portable_xgb", "sklearn.linear_model._logistic", "sklearn.preprocessing._encoders",
                   "sklearn.compose._column_transformer", "sklearn.pipeline",
                   "sklearn.ensemble._forest", "sklearn.utils._typedefs",
                   "sklearn.utils._heap", "sklearn.utils._sorting", "sklearn.utils._vector_sentinel"],
    excludes=["streamlit", "altair", "xgboost", "IPython", "matplotlib", "pytest", "torch"],
)
pyz = PYZ(analysis.pure)
if sys.platform == "darwin":
    executable = EXE(pyz, analysis.scripts, [], exclude_binaries=True, name=name, console=False)
    collection = COLLECT(executable, analysis.binaries, analysis.datas, name=name)
    app = BUNDLE(collection, name=f"{name}.app", bundle_identifier="org.incidenttriagelab.desktop",
                 version="1.0.0", info_plist={"NSHighResolutionCapable": True})
else:
    executable = EXE(pyz, analysis.scripts, analysis.binaries, analysis.datas, [],
                     name="Incident-Triage-Lab", console=False)
