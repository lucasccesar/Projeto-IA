import numpy as np
import pandas as pd
import pytest

from src.data.dataset_final import FEATURE_COLUMNS
from src.models.arvore_decisao import criar_modelo
from src.models.arvore_decisao_shap import comparar_importancias, selecionar_configuracao


@pytest.mark.parametrize("vencedora", ["grade original", "grade ampliada", "algoritmo genético"])
def test_seleciona_menor_mae_e_preserva_hiperparametros(tmp_path, vencedora):
    original = {"max_depth": "None", "min_samples_leaf": 50}
    ampliada = {
        "criterion": "poisson", "max_depth": 8, "min_samples_leaf": 1000,
        "min_samples_split": 2, "max_features": 0.67,
    }
    ag = {
        "criterion": "poisson", "max_depth": 20, "min_samples_leaf": 952,
        "min_samples_split": 508, "max_features": 0.800545,
    }
    pd.DataFrame([{
        **original, "conjunto": "validacao", "MAE": 1 if vencedora == "grade original" else 5,
    }]).to_csv(tmp_path / "arvore_decisao_kills.csv", index=False)
    pd.DataFrame([
        {**ampliada, "max_depth": 7, "MAE_validacao": 8},
        {**ampliada, "MAE_validacao": 1 if vencedora == "grade ampliada" else 4},
    ]).to_csv(tmp_path / "arvore_decisao_grade_ampliada.csv", index=False)
    pd.DataFrame([
        {**ag, "conjunto": "validacao", "MAE": 1 if vencedora == "algoritmo genético" else 3},
        {**ag, "max_depth": 42, "conjunto": "teste", "MAE": 0},
    ]).to_csv(tmp_path / "arvore_decisao_ag_kills.csv", index=False)

    origem, mae, configuracao = selecionar_configuracao(tmp_path)

    assert (origem, mae) == (vencedora, 1)
    assert configuracao == {
        "grade original": {**original, "max_depth": None},
        "grade ampliada": ampliada,
        "algoritmo genético": ag,
    }[vencedora]


def test_comparacao_usa_importancia_da_arvore_explicada_por_nome():
    rng = np.random.default_rng(42)
    entradas = pd.DataFrame(rng.normal(size=(100, len(FEATURE_COLUMNS))), columns=FEATURE_COLUMNS)
    arvore = criar_modelo(max_depth=1).fit(entradas, entradas["mediaKills_20"] > 0)
    features = pd.DataFrame({"feature": list(reversed(FEATURE_COLUMNS)), "importancia": 0.0})
    features.loc[features["feature"] == "mediaKills_20", "importancia"] = 1.0
    features.loc[features["feature"] == "nivelAnterior", "importancia"] = 2.0

    comparacao = comparar_importancias(features, arvore).set_index("feature")

    assert comparacao.loc["mediaKills_20", "importancia_arvore"] == 1
    assert comparacao.loc["mediaKills_20", "posicao_arvore"] == 1
    assert comparacao.loc["mediaKills_20", "posicao_shap"] == 2
    assert set(comparacao.drop(index="mediaKills_20")["posicao_arvore"]) == {2}
