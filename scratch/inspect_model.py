import joblib
import numpy as np
import pandas as pd
from pathlib import Path

# Load preprocessor
preprocessor_path = Path("models") / "preprocessor.pkl"
if preprocessor_path.exists():
    preprocessor = joblib.load(preprocessor_path)
    scaler = preprocessor.named_steps['scaler']
    imputer = preprocessor.named_steps['imputer']
    
    print("Scaler Mean:", scaler.mean_)
    print("Scaler Scale:", scaler.scale_)
    
    # Let's see what happens with all zeros
    zero_input = pd.DataFrame([[0]*12], columns=[
        'first_fixation_ms_log', 'first_pass_ms_log', 'fixation_count', 
        'regression_count', 'skip_flag', 'word_length', 'syllable_count', 
        'word_length_sq', 'char_per_syllable', 'is_long_word', 
        'word_position', 'is_sentence_initial'
    ])
    
    X_scaled = preprocessor.transform(zero_input)
    print("Scaled All-Zeros:", X_scaled)
    
    # Load model to see what it predicts for zeros
    ridge_path = Path("models") / "ridge_model.pkl"
    if ridge_path.exists():
        ridge = joblib.load(ridge_path)
        pred_log = ridge.predict(X_scaled)
        print("Predicted Log (Zeros):", pred_log)
        print("Predicted MS (Zeros):", np.expm1(pred_log))
else:
    print("Preprocessor not found.")
