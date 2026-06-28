from utils import Timer
from . import RealEstatePriceModel


def prepare_model(data_path: str, title: str) -> RealEstatePriceModel:
    """
    Przeprowadza pełny trening modelu predykcji cen nieruchomości przy użyciu klasy RealEstatePriceModel.

    - Wczytuje i czyści dane z pliku .csv
    - Przygotowuje cechy do trenowania (kolumna SalePrice, bez Id)
    - Buduje pipeline z modelem XGBoost
    - Trenuje model i mierzy czas
    - Oblicza metryki RMSE i R²
    - Zwraca gotowy model
    """
    model = RealEstatePriceModel(data_path)
    model.load_and_clean()
    model.prepare_features(attribute_to_predict="SalePrice", attributes_to_drop="Id")
    model.build_pipeline()

    timer = Timer().start()
    model.train()
    timer.stop().log(f"{title} (training time)")

    model.evaluate()
    print(f"RMSE: {model.rmse}\nR²: {model.r2}")

    return model
