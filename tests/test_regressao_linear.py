import numpy as np
import pandas as pd
import pytest

from src.data.dataset_final import FEATURE_COLUMNS, TARGET_COLUMN
from src.models.regressao_linear import (
    avaliar_modelos,
    coeficientes,
    criar_modelo,
    resumo_validacao,
    tabela_coeficientes,
)


def _conjunto(n, semente, deslocamento=0.0):
    rng = np.random.default_rng(semente)
    df = pd.DataFrame(rng.normal(size=(n, len(FEATURE_COLUMNS))), columns=list(FEATURE_COLUMNS))
    df += deslocamento
    ruido = rng.normal(scale=0.1, size=n)
    df[TARGET_COLUMN] = 20 + 3 * df["mediaKills_hist"] - 2 * df["nivelAnterior"] + ruido
    return df


def test_padronizacao_usa_apenas_o_treino():
    treino = _conjunto(200, 0)
    modelo = criar_modelo().fit(treino[list(FEATURE_COLUMNS)], treino[TARGET_COLUMN])
    escala = modelo[0]
    np.testing.assert_allclose(escala.mean_, treino[list(FEATURE_COLUMNS)].mean().to_numpy())
    validacao = _conjunto(200, 1, deslocamento=5)
    modelo.predict(validacao[list(FEATURE_COLUMNS)])
    np.testing.assert_allclose(escala.mean_, treino[list(FEATURE_COLUMNS)].mean().to_numpy())


def test_recupera_relacao_linear_conhecida():
    coef = coeficientes(_conjunto(2000, 0)).set_index("feature")["coeficiente"]
    assert coef.index[0] == "mediaKills_hist"
    assert np.isclose(coef["mediaKills_hist"], 3, atol=0.2)
    assert np.isclose(coef["nivelAnterior"], -2, atol=0.2)


def test_avalia_linear_e_cada_alfa_e_resume_os_dois_modelos():
    avaliacao = avaliar_modelos(_conjunto(300, 0), _conjunto(100, 1), alfas=[1, 1000])
    assert avaliacao["modelo"].tolist() == ["regressao_linear", "ridge", "ridge"]
    assert avaliacao["alfa"].tolist() == [0, 1, 1000]
    resumo = resumo_validacao(avaliacao, partidas=100)
    assert resumo["modelo"].tolist() == ["regressao_linear", "ridge"]
    assert resumo.loc[1, "alfa"] == 1
    assert (resumo["partidas"] == 100).all()


def test_tabela_de_coeficientes_reune_linear_correlacao_e_ridge():
    treino = _conjunto(500, 0)
    tabela = tabela_coeficientes(treino, alfa_ridge=1)
    assert list(tabela.columns) == [
        "feature", "coeficiente", "correlacao_com_kills", "coeficiente_ridge",
    ]
    assert set(tabela["feature"]) == set(FEATURE_COLUMNS)
    principal = tabela.iloc[0]
    assert principal["feature"] == "mediaKills_hist"
    assert principal["correlacao_com_kills"] > 0.5
    assert np.isclose(principal["coeficiente_ridge"], principal["coeficiente"], atol=0.05)


def _resumo(mae_linear, mae_ridge):
    return pd.DataFrame([
        {"conjunto": "validacao", "modelo": "regressao_linear", "alfa": 0.0,
         "partidas": 100, "MAE": mae_linear, "RMSE": 1.0, "R2": 0.1},
        {"conjunto": "validacao", "modelo": "ridge", "alfa": 10.0,
         "partidas": 100, "MAE": mae_ridge, "RMSE": 1.0, "R2": 0.1},
    ])


def test_configuracao_selecionada_le_o_resumo_e_prefere_a_linear_no_empate():
    from src.models.regressao_linear import configuracao_selecionada

    assert configuracao_selecionada(_resumo(5.0, 5.0)) == ("regressao_linear", 0.0)
    assert configuracao_selecionada(_resumo(5.0, 4.9)) == ("ridge", 10.0)
    with pytest.raises(ValueError):
        configuracao_selecionada(_resumo(5.0, 5.0).iloc[0:0])


def test_avaliacao_no_teste_usa_o_modelo_do_resumo_e_a_baseline():
    from src.models.regressao_linear import avaliar_teste

    treino, teste = _conjunto(200, 0), _conjunto(80, 1)
    linear = avaliar_teste(treino, teste, _resumo(5.0, 5.0))
    assert list(linear["modelo"]) == ["baseline_media", "regressao_linear"]
    assert linear.loc[1, "alfa"] == 0.0
    assert (linear["partidas"] == 80).all()

    ridge = avaliar_teste(treino, teste, _resumo(5.0, 4.9))
    assert ridge.loc[1, "modelo"] == "ridge"
    assert ridge.loc[1, "alfa"] == 10.0
    assert ridge.loc[1, "MAE"] != linear.loc[1, "MAE"]
