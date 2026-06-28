from typing import Union
import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from xgboost import plot_importance
from sklearn.pipeline import Pipeline


matplotlib.use('TkAgg')


def show_prediction_scatter(y_test: Union[pd.Series, np.ndarray], y_pred: Union[pd.Series, np.ndarray], title: str) -> None:
    """
    Wyświetla wykres punktowy porównujący wartości rzeczywiste z przewidywanymi.

    Umożliwia wizualną ocenę jakości predykcji – im bliżej czerwonej linii (y = x),
    tym lepsze dopasowanie modelu do danych.
    """
    plt.figure(figsize=(8, 8))
    plt.scatter(y_test, y_pred, alpha=0.5)
    plt.xlabel("Real price")
    plt.ylabel("Predicted price")
    plt.title(f"Prediction vs Real ({title})")
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
    plt.grid()

    ax = plt.gca()
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x, _: f'{int(x):,}'))
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda y, _: f'{int(y):,}'))

    plt.show()


def show_feature_importance(pipeline: Pipeline, max_features: int = 10) -> None:
    """
    Wyświetla wykres najważniejszych cech wg XGBoost.

    :param pipeline: Pipeline zawierający preprocessing i wytrenowany model XGBRegressor
    :param max_features: maksymalna liczba cech do pokazania (domyślnie 10)
    """
    def get_feature_names(pipeline: Pipeline) -> np.ndarray:
        preprocessor = pipeline.named_steps['preprocessing']
        ohe = preprocessor.named_transformers_['cat']
        cat_features = preprocessor.transformers_[0][2]
        num_features = preprocessor.transformers_[1][2]

        cat_names = ohe.get_feature_names_out(cat_features)
        return np.concatenate([cat_names, num_features])

    model = pipeline.named_steps['model']
    feature_names = get_feature_names(pipeline)

    ax = plot_importance(model, max_num_features=max_features, importance_type='gain')
    ax.set_yticklabels([feature_names[i] for i in model.feature_importances_.argsort()[::-1][:max_features]])
    plt.title("Top Features by XGBoost Importance")
    plt.tight_layout()
    plt.show()


def show_error_distribution(y_test: Union[np.ndarray, pd.Series], y_pred: Union[np.ndarray, pd.Series]) -> None:
    """
    Wyświetla histogram błędów predykcji (rzeczywista - przewidywana).

    Histogram pozwala ocenić, czy błędy są symetryczne względem zera
    i czy nie występują duże odchylenia, co świadczy o stabilności modelu.
    """
    errors = y_test - y_pred

    plt.figure(figsize=(8, 5))
    plt.hist(errors, bins=50, edgecolor="black")
    plt.xlabel("Prediction error (actual - predicted)")
    plt.title("Distribution of Prediction Errors")
    plt.grid(True)
    plt.tight_layout()
    plt.show()
