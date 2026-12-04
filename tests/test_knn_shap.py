import pandas as pd

from src.models.knn_shap import selecionar_configuracao


def test_seleciona_menor_mae_de_validacao_nos_csvs(tmp_path):
    grid = {"conjunto": "validacao", "k": 300, "distancia": "manhattan", "MAE": 5.4}
    pso = {"conjunto": "validacao", "k": 413, "distancia": "manhattan", "MAE": 5.3}
    pd.DataFrame([grid]).to_csv(tmp_path / "knn_kills.csv", index=False)
    pd.DataFrame([{**pso, "conjunto": "teste", "MAE": 1}, pso]).to_csv(
        tmp_path / "knn_pso_kills.csv", index=False
    )
    assert selecionar_configuracao(tmp_path) == ("PSO", 5.3, 413, "manhattan")

    pd.DataFrame([{**grid, "MAE": 5.2}]).to_csv(tmp_path / "knn_kills.csv", index=False)
    assert selecionar_configuracao(tmp_path) == ("busca em grade", 5.2, 300, "manhattan")
