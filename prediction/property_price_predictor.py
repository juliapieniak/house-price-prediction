import joblib
import pandas as pd


class PropertyPricePredictor:
    """
    Klasa do ładowania modelu, wczytywania danych,
    wybierania próbki i wykonania predykcji ceny nieruchomości.
    """

    def __init__(self, model_path: str, data_path: str):
        """
        Inicjalizacja ścieżek do modelu (.pkl) i danych (.csv)
        """
        self.model_path = model_path
        self.data_path = data_path
        self.model = None
        self.df = None

    def load_model(self):
        """
        Wczytuje wytrenowany model z pliku .pkl
        """
        self.model = joblib.load(self.model_path)

    def load_data(self):
        """
        Wczytuje i czyści dane
        """
        self.df = pd.read_csv(self.data_path)

    def choose_sample(self, index: int) -> pd.DataFrame:
        """
        Wybiera rekord o podanym indeksie
        """
        sample_full = self.df.iloc[[index]]
        pd.set_option('display.max_columns', None)
        pd.set_option('display.width', None)
        print("\n▶️ Sample:")
        print(sample_full)
        return sample_full

    def prepare_sample_for_prediction(self, sample_full: pd.DataFrame) -> pd.DataFrame:
        """
        Usuwa kolumny 'SalePrice' i 'Id' z próbki
        """
        sample_copy = sample_full.copy()
        return sample_copy.drop(['SalePrice', 'Id'], axis=1)

    def predict_price(self, sample: pd.DataFrame, real_price: float):
        """
        Predykcja ceny i porównanie z rzeczywistą wartością
        """
        prediction = self.model.predict(sample)
        print(f"\n🎯 Real price: ${real_price:,.2f}")
        print(f"🤖 Predicted price: ${prediction[0]:,.2f}")
