from prediction import predict
from model import prepare_model
from utils import show_prediction_scatter, show_feature_importance, show_error_distribution
import os

# Główny skrypt uruchamiający trening modelu oraz przykładową predykcję

RETRAIN = True
data_path = "data/train.csv"
model_path = "model/xgboost_model.pkl"
title = "XGBoost"

# Trening lub wczytanie istniejącego modelu
if os.path.exists(model_path) and not RETRAIN:
    print(f"Model file already exists at: {model_path}")
else:
    # Trenuj model i pokaż wyniki
    model = prepare_model(data_path=data_path, title=title)
    model.save_model(model_path)
    show_prediction_scatter(model.y_test, model.y_pred, title)
    show_feature_importance(model.pipeline)
    show_error_distribution(model.y_test, model.y_pred)
    print(f"Model saved to: {model_path}")

# Przykładowa predykcja na pojedynczym rekordzie
predict(model_path=model_path, data_path=data_path, sample_index=1)
