import pandas as pd
import pytest

from src.preprocessing.separacao_dados import (
    dividir_por_tempo,
    resumo_separacao,
    verificar_ordem_temporal,
)


def _dados(n=100):
    return pd.DataFrame({
        "idPlayer": [i % 5 for i in range(n)],
        "dtCreatedAt": pd.date_range("2020-01-01", periods=n, freq="D"),
        "qtKill": range(n),
    }).sample(frac=1, random_state=0)  # embaralhado, para testar a ordenação


def test_proporcoes_e_total():
    treino, validacao, teste = dividir_por_tempo(_dados())
    assert len(treino) + len(validacao) + len(teste) == 100
    assert len(treino) == 70
    assert len(validacao) == 15
    assert len(teste) == 15


def test_ordem_temporal_sem_sobreposicao():
    treino, validacao, teste = dividir_por_tempo(_dados())
    verificar_ordem_temporal(treino, validacao, teste)
    assert treino["dtCreatedAt"].max() < validacao["dtCreatedAt"].min()
    assert validacao["dtCreatedAt"].max() < teste["dtCreatedAt"].min()


def test_nenhuma_linha_repetida_ou_perdida():
    dados = _dados()
    treino, validacao, teste = dividir_por_tempo(dados)
    todas = pd.concat([treino, validacao, teste])
    assert len(todas) == len(dados)
    assert not todas.duplicated().any()


def test_mesma_data_fica_no_mesmo_conjunto():
    dados = pd.DataFrame({
        "idPlayer": range(10),
        "dtCreatedAt": pd.to_datetime(["2020-01-01"] * 5 + ["2020-01-02"] * 5),
    })
    treino, validacao, teste = dividir_por_tempo(dados, 0.5, 0.2)
    for conjunto in (treino, validacao, teste):
        assert conjunto["dtCreatedAt"].nunique() <= 1


def test_proporcoes_invalidas():
    with pytest.raises(ValueError):
        dividir_por_tempo(_dados(), 0.8, 0.3)


def test_verificacao_falha_quando_os_conjuntos_se_sobrepoem():
    treino, validacao, teste = dividir_por_tempo(_dados())
    with pytest.raises(ValueError, match="Treino invade"):
        verificar_ordem_temporal(validacao, treino, teste)
    with pytest.raises(ValueError, match="Validação invade"):
        verificar_ordem_temporal(treino, teste, validacao)


def test_resumo_mostra_linhas_proporcao_periodo_e_jogadores():
    treino, validacao, teste = dividir_por_tempo(_dados())
    resumo = resumo_separacao(treino, validacao, teste)

    assert list(resumo.index) == ["Treino", "Validação", "Teste"]
    assert resumo["Linhas"].tolist() == [70, 15, 15]
    assert resumo["Porcentagem (%)"].tolist() == [70.0, 15.0, 15.0]
    assert resumo.loc["Treino", "Primeira data"] == pd.Timestamp("2020-01-01")
    assert resumo.loc["Teste", "Última data"] == pd.Timestamp("2020-04-09")
    assert resumo["Jogadores"].tolist() == [5, 5, 5]
