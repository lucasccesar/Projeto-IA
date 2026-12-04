import numpy as np
import pandas as pd
import pytest

from src.data.dataset_final import FEATURE_COLUMNS, TARGET_COLUMN, separar_entradas_alvo
from src.evaluation.metricas import calcular_metricas
from src.models.knn import DISTANCIAS, criar_modelo
from src.models.knn_pso import (
    ARQUIVO_GRAFICO,
    AvaliadorKNN,
    buscar_hiperparametros_pso,
    decodificar_posicao,
    limites_posicao,
    salvar_grafico_convergencia,
)

K_MINIMO, K_MAXIMO = 1, 40


def _conjunto(n, semente):
    rng = np.random.default_rng(semente)
    df = pd.DataFrame(
        rng.normal(size=(n, len(FEATURE_COLUMNS))),
        columns=list(FEATURE_COLUMNS),
    )
    df[TARGET_COLUMN] = 20 + 5 * df["mediaKills_hist"] + rng.normal(scale=0.5, size=n)
    return df


def _buscar(treino, validacao, semente=42):
    return buscar_hiperparametros_pso(
        treino,
        validacao,
        tamanho_enxame=4,
        num_iteracoes=5,
        semente=semente,
        k_minimo=K_MINIMO,
        k_maximo=K_MAXIMO,
    )


def test_pso_retorna_configuracoes_validas_e_historico_de_convergencia():
    busca, historico = _buscar(_conjunto(250, 0), _conjunto(80, 1))

    assert not busca.empty
    assert busca["k"].between(K_MINIMO, K_MAXIMO).all()
    assert set(busca["distancia"]).issubset(set(DISTANCIAS))
    assert not busca.duplicated(["k", "distancia"]).any()
    assert busca["MAE_validacao"].is_monotonic_increasing
    assert list(historico["iteracao"]) == list(range(6))
    assert historico["melhor_MAE_validacao"].is_monotonic_decreasing
    assert historico["configuracoes_avaliadas"].is_monotonic_increasing
    assert historico["melhor_MAE_validacao"].iloc[-1] == busca["MAE_validacao"].iloc[0]


def test_pso_e_reprodutivel_com_a_mesma_semente():
    treino, validacao = _conjunto(250, 0), _conjunto(80, 1)

    busca_a, historico_a = _buscar(treino, validacao)
    busca_b, historico_b = _buscar(treino, validacao)

    pd.testing.assert_frame_equal(busca_a, busca_b)
    pd.testing.assert_frame_equal(historico_a, historico_b)


def test_avaliador_equivale_a_treinar_um_knn_por_configuracao():
    treino, validacao = _conjunto(250, 0), _conjunto(80, 1)
    avaliador = AvaliadorKNN(treino, validacao, k_maximo=K_MAXIMO)
    X_treino, y_treino = separar_entradas_alvo(treino)
    X_validacao, y_validacao = separar_entradas_alvo(validacao)

    for k, distancia in [(1, "euclidean"), (7, "manhattan"), (K_MAXIMO, "manhattan")]:
        modelo = criar_modelo(k, distancia).fit(X_treino, y_treino)
        esperado = calcular_metricas(y_validacao, modelo.predict(X_validacao))
        obtido = avaliador.avaliar(k, distancia)
        assert np.isclose(obtido["MAE_validacao"], esperado["MAE"])
        assert np.isclose(obtido["RMSE_validacao"], esperado["RMSE"])
        assert np.isclose(obtido["R2_validacao"], esperado["R2"])


def test_cada_valor_ocupa_uma_faixa_de_largura_um():
    inferiores, superiores = limites_posicao(K_MINIMO, K_MAXIMO, len(DISTANCIAS))
    pontos = np.linspace(inferiores, superiores, 100_000, endpoint=False)
    decodificados = [decodificar_posicao(p, K_MINIMO, K_MAXIMO, DISTANCIAS) for p in pontos]

    contagem_k = pd.Series([k for k, _ in decodificados]).value_counts()
    contagem_distancia = pd.Series([d for _, d in decodificados]).value_counts()
    assert sorted(contagem_k.index) == list(range(K_MINIMO, K_MAXIMO + 1))
    assert set(contagem_distancia.index) == set(DISTANCIAS)
    # Proporções iguais, a menos de um ponto da discretização.
    assert contagem_k.max() - contagem_k.min() <= 1
    assert contagem_distancia.max() - contagem_distancia.min() <= 1


def test_k_maior_que_o_treino_e_rejeitado():
    with pytest.raises(ValueError, match="maior K"):
        buscar_hiperparametros_pso(
            _conjunto(30, 0), _conjunto(10, 1), tamanho_enxame=2, num_iteracoes=1, k_maximo=31
        )


def test_grafico_de_convergencia_e_gravado(tmp_path, monkeypatch):
    # A função grava em PASTA_FIGURAS; o teste troca a pasta por uma temporária.
    monkeypatch.setattr("src.models.knn_pso.PASTA_FIGURAS", tmp_path)
    _, historico = _buscar(_conjunto(250, 0), _conjunto(80, 1))
    salvar_grafico_convergencia(historico)
    caminho = tmp_path / ARQUIVO_GRAFICO
    assert caminho.is_file() and caminho.stat().st_size > 0
