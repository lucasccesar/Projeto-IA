import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from src.data.dataset_final import FEATURE_COLUMNS, TARGET_COLUMN
from src.evaluation.avaliacao_teste import BASELINE, avaliar_no_teste


def _conjunto(n, semente):
    rng = np.random.default_rng(semente)
    df = pd.DataFrame(rng.normal(size=(n, len(FEATURE_COLUMNS))), columns=list(FEATURE_COLUMNS))
    df[TARGET_COLUMN] = (20 + 5 * df["mediaKills_hist"] + rng.normal(size=n)).round()
    return df


def test_avalia_baseline_e_modelo_nas_partidas_do_teste():
    treino, teste = _conjunto(300, 0), _conjunto(120, 1)
    resultado = avaliar_no_teste(
        LinearRegression(), treino, teste, "modelo", {"k": 3, "criterio": "x"}
    )

    assert list(resultado.columns) == [
        "conjunto", "modelo", "k", "criterio", "partidas", "MAE", "RMSE", "R2"
    ]
    assert list(resultado["modelo"]) == [BASELINE, "modelo"]
    assert (resultado["conjunto"] == "teste").all()
    assert (resultado["partidas"] == 120).all()
    assert str(resultado["k"].dtype) == "Int64"
    assert pd.isna(resultado.loc[0, "k"]) and resultado.loc[1, "k"] == 3

    mae_baseline = (teste[TARGET_COLUMN] - teste["mediaKills_hist"]).abs().mean()
    assert np.isclose(resultado.loc[0, "MAE"], mae_baseline)


def test_modelo_e_treinado_so_no_treino():
    treino, teste = _conjunto(300, 0), _conjunto(120, 1)
    modelo = LinearRegression()
    resultado = avaliar_no_teste(modelo, treino, teste, "modelo", {})

    esperado = LinearRegression().fit(treino[list(FEATURE_COLUMNS)], treino[TARGET_COLUMN])
    np.testing.assert_allclose(modelo.coef_, esperado.coef_)
    previsao = esperado.predict(teste[list(FEATURE_COLUMNS)])
    assert np.isclose(resultado.loc[1, "MAE"], np.abs(teste[TARGET_COLUMN] - previsao).mean())
