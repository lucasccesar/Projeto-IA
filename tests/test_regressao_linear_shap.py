import numpy as np
import pandas as pd

from src.data.dataset_final import FEATURE_COLUMNS, TARGET_COLUMN
from src.evaluation.explicabilidade import TOLERANCIA, sortear_amostras
from src.models.regressao_linear import criar_modelo
from src.models.regressao_linear_shap import analisar_regressao_linear


def test_analise_linear_padroniza_as_mesmas_amostras_com_o_treino_completo():
    rng = np.random.default_rng(9)
    treino = pd.DataFrame(rng.normal(30, 10, (650, 25)), columns=FEATURE_COLUMNS)
    validacao = pd.DataFrame(rng.normal(45, 5, (600, 25)), columns=FEATURE_COLUMNS)
    for conjunto in (treino, validacao):
        conjunto[TARGET_COLUMN] = 3 * conjunto["mediaKills_20"] - conjunto["nivelAnterior"]

    analise = analisar_regressao_linear(treino, validacao)

    amostras = sortear_amostras(treino, validacao)
    modelo = criar_modelo().fit(treino[list(FEATURE_COLUMNS)], treino[TARGET_COLUMN])
    explicadas = modelo[0].transform(amostras.explicadas)
    referencia = modelo[0].transform(amostras.referencia)
    np.testing.assert_array_equal(analise.valores["posicao_validacao"], amostras.posicoes)
    np.testing.assert_allclose(analise.explicacao.data, explicadas)
    np.testing.assert_allclose(analise.valores["previsao"], modelo.predict(amostras.explicadas))
    np.testing.assert_allclose(
        analise.valores["valor_base"], modelo.predict(amostras.referencia).mean()
    )
    # O masker trata valores quase iguais como invariantes, com np.isclose.
    esperado = modelo[-1].coef_ * (explicadas - referencia.mean(axis=0))
    np.testing.assert_allclose(analise.explicacao.values, esperado, rtol=1e-6, atol=TOLERANCIA)
    np.testing.assert_allclose(
        analise.explicacao.base_values + analise.explicacao.values.sum(axis=1),
        analise.valores["previsao"],
        rtol=0,
        atol=TOLERANCIA,
    )
