from typing import Optional, Union, List
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
from xgboost import XGBRegressor
import numpy as np
import pandas as pd
import joblib


class RealEstatePriceModel:
    """
    Klasa do trenowania modelu predykcji cen nieruchomości na podstawie danych z pliku CSV.
    Obsługuje czyszczenie danych, przygotowanie cech, budowę pipeline’u, trening, ewaluację i zapis modelu.
    """

    def __init__(self, data_path: str):
        self.data_path = data_path

        self.attribute_to_predict = None

        self.df = None
        self.df_clean = None
        self.X = None
        self.y = None

        self.pipeline = None
        self.X_test = None
        self.y_test = None
        self.y_pred = None

        self.rmse = None
        self.r2 = None

    def load_and_clean(self):
        """
        Wczytuje dane z pliku i wykonuje wstępne czyszczenie (usuwanie kolumn z brakami, uzupełnianie wartości).
        """
        self.df = pd.read_csv(self.data_path)
        self.df_clean = self.__clean()

    def __clean(self) -> pd.DataFrame:
        """
        Czyści dane: usuwa kolumny z dużą liczbą braków oraz uzupełnia brakujące wartości.
        Wartości liczbowe uzupełnia średnią, a kategoryczne – najczęściej występującą wartością.
        """
        df = self.df
        threshold = int(len(df) * 0.3)
        df_clean = df.dropna(thresh=threshold, axis=1).copy()

        for col in df_clean.select_dtypes(include='number').columns:
            df_clean.loc[:, col] = df_clean[col].fillna(df_clean[col].mean())

        for col in df_clean.select_dtypes(include='object').columns:
            df_clean.loc[:, col] = df_clean[col].fillna(df_clean[col].mode()[0])

        return df_clean

    def prepare_features(self, attribute_to_predict: str, attributes_to_drop: Optional[Union[str, List[str]]] = None):
        """
        Przygotowuje dane wejściowe do treningu.

        :param attribute_to_predict: – kolumna, którą model ma przewidywać (np. 'SalePrice')
        :param attributes_to_drop: – kolumny, które należy pominąć przy treningu (np. 'Id'); opcjonalnie
        """
        self.attribute_to_predict = attribute_to_predict
        self.y = self.df_clean[self.attribute_to_predict]

        if attributes_to_drop is None:
            attributes_to_drop = []
        elif isinstance(attributes_to_drop, str):
            attributes_to_drop = [attributes_to_drop]

        drop_columns = [self.attribute_to_predict] + attributes_to_drop
        self.X = self.df_clean.drop(columns=drop_columns, axis=1)

    def build_pipeline(self):
        """
        Tworzy pipeline z kodowaniem cech kategorycznych i modelem XGBoost.
        Wykorzystuje OneHotEncoder i ColumnTransformer.
        """
        categorical = self.X.select_dtypes(include=['object']).columns.tolist()
        numerical = self.X.select_dtypes(exclude=['object']).columns.tolist()

        preprocessor = ColumnTransformer([
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical),
            ('num', 'passthrough', numerical)
        ])

        self.pipeline = Pipeline(steps=[
            ('preprocessing', preprocessor),
            ('model', XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42))
        ])

    def train(self):
        """
        Dzieli dane na zbiór treningowy i testowy, a następnie trenuje model.
        """
        X_train, self.X_test, y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=0.2, random_state=42
        )
        self.pipeline.fit(X_train, y_train)

    def evaluate(self):
        """
        Wykonuje predykcję na danych testowych i oblicza metryki RMSE i R².
        """
        self.y_pred = self.pipeline.predict(self.X_test)
        self.rmse = np.sqrt(mean_squared_error(self.y_test, self.y_pred))
        self.r2 = r2_score(self.y_test, self.y_pred)

    def save_model(self, path: str):
        """
        Zapisuje wytrenowany model do pliku `.pkl` w podanej lokalizacji.
        """
        joblib.dump(self.pipeline, path)
