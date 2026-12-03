"""Point d'entrée : python main.py {check|train|test|app}"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TRAIN_STEPS = ["scripts/phase1_inspection.py", "scripts/phase2_4_eda_rul.py", "scripts/phase3_preprocessing.py", "scripts/phase5_random_forest.py",
               "scripts/phase6_lstm.py", "scripts/phase7_comparison.py", "scripts/phase7b_induction_anomaly.py", "scripts/train_induction_rf.py",
               "scripts/phase12_xai_cache.py"]


def check() -> int:
    sys.path.insert(0, str(ROOT))
    from src.services import inference as I
    ok = True
    for f in ("train_FD001.txt", "induction_OTG_motor.csv"):
        p = ROOT / "data/raw" / f; print(("✅" if p.exists() else "❌"), p); ok &= p.exists()
    for name, present in I.models_status().items():
        print(("✅" if present else "❌"), name); ok &= present
    print("\nTout est prêt : `python main.py app`" if ok else "\nÉléments manquants : lancez `python main.py train`")
    return 0 if ok else 1


def main() -> int:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    if cmd == "check": return check()
    if cmd == "train":
        for s in TRAIN_STEPS:
            print(f"\n=== {s}"); r = subprocess.run([sys.executable, s], cwd=ROOT)
            if r.returncode: print(f"Échec : {s}"); return r.returncode
        from src.services import inference as I; I.build_prediction_cache(force=True); return 0
    if cmd == "test": return subprocess.run([sys.executable, "-m", "pytest", "tests", "-q"], cwd=ROOT).returncode
    if cmd == "app": return subprocess.run([sys.executable, "-m", "streamlit", "run", "app/Home.py"], cwd=ROOT).returncode
    print(__doc__); return 2


if __name__ == "__main__":
    sys.exit(main())
