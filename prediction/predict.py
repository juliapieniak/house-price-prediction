from prediction.property_price_predictor import PropertyPricePredictor


def predict(model_path: str, data_path: str, sample_index: int):
    """
    Wykonuje predykcję ceny dla pojedynczego rekordu przy użyciu klasy PropertyPricePredictor.

    - Ładuje zapisany model i dane wejściowe,
    - Wybiera próbkę na podstawie indeksu,
    - Przetwarza dane wejściowe i wykonuje predykcję,
    - Porównuje wynik z rzeczywistą wartością kolumny 'SalePrice'.
    """
    predictor = PropertyPricePredictor(model_path=model_path, data_path=data_path)

    predictor.load_model()
    predictor.load_data()

    sample_full = predictor.choose_sample(index=sample_index)
    sample = predictor.prepare_sample_for_prediction(sample_full)
    real_price = sample_full['SalePrice'].values[0]
    predictor.predict_price(sample, real_price)
