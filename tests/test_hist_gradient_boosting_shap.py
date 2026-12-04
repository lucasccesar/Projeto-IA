import numpy as np
import pandas as pd

from src.data.dataset_final import FEATURE_COLUMNS, TARGET_COLUMN
from src.evaluation.resultados import salvar_tabela
from src.models.hist_gradient_boosting_pso import ARQUIVO_RESUMO, resumo_validacao
from src.models.hist_gradient_boosting_shap import treinar_modelo


def _conjunto(n, semente):
    rng = np.random.default_rng(semente)
    df = pd.DataFrame(rng.normal(size=(n, len(FEATURE_COLUMNS))), columns=list(FEATURE_COLUMNS))
    df[TARGET_COLUMN] = (20 + 5 * df["mediaKills_hist"] + rng.normal(size=n)).round()
    return df


def test_treina_com_a_configuracao_gravada_pelo_pso(tmp_path, monkeypatch):
    configuracao = {
        "loss": "absolute_error",
        "learning_rate": 0.047094,
        "max_iter": 12,
        "max_leaf_nodes": 9,
        "min_samples_leaf": 29,
        "l2_regularization": 1.579019,
    }
    metricas = {"MAE": 5.3, "RMSE": 6.9, "R2": 0.15}
    salvar_tabela(resumo_validacao(configuracao, metricas, 100), ARQUIVO_RESUMO, tmp_path)
    monkeypatch.setattr("src.models.hist_gradient_boosting_shap.PASTA_METRICAS", tmp_path)
    treino = _conjunto(300, 0)

    modelo = treinar_modelo(treino)

    assert {nome: getattr(modelo, nome) for nome in configuracao} == configuracao
    assert modelo.n_iter_ == 12
    assert list(modelo.feature_names_in_) == list(FEATURE_COLUMNS)
