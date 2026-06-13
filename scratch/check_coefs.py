import joblib
from pathlib import Path

# Load model and preprocessor
ROOT = Path("d:/HCI_PROJECT_ANTI")
ridge_path = ROOT / "models" / "ridge_model.pkl"
preprocessor_path = ROOT / "models" / "preprocessor.pkl"

if ridge_path.exists():
    model = joblib.load(ridge_path)
    print("Ridge Coefs:", model.coef_)
    print("Ridge Intercept:", model.intercept_)
    
    # Load feature names
    names_path = ROOT / "features" / "feature_names.txt"
    if names_path.exists():
        with open(names_path, "r") as f:
            names = [line.strip() for line in f]
        for name, coef in zip(names, model.coef_):
            print(f"  {name}: {coef}")
else:
    print("Model not found")
