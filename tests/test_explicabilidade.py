import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from src.data.dataset_final import FEATURE_COLUMNS, TARGET_COLUMN
from src.evaluation.explicabilidade import (
    COLUNA_POSICAO,
    COLUNA_PREVISAO,
    COLUNA_VALOR_BASE,
    GRUPOS,
    analisar_modelo,
    calcular_valores_shap,
    grupo_de_cada_feature,
    importancia_features,
    importancia_grupos,
    salvar_graficos,
    sortear_amostras,
    sortear_posicoes,
    verificar_valores_shap,
)


def _conjunto(n, semente):
    rng = np.random.default_rng(semente)
    df = pd.DataFrame(rng.normal(size=(n, len(FEATURE_COLUMNS))), columns=list(FEATURE_COLUMNS))
    ruido = rng.normal(size=n)
    df[TARGET_COLUMN] = 20 + 5 * df["mediaKills_hist"] - 2 * df["nivelAnterior"] + ruido
    return df


def test_cada_uma_das_25_features_esta_em_exatamente_um_grupo():
    grupo_de = grupo_de_cada_feature()
    assert len(FEATURE_COLUMNS) == 25
    assert sorted(grupo_de) == sorted(FEATURE_COLUMNS)
    assert sum(len(features) for features in GRUPOS.values()) == 25


def test_grupos_com_feature_repetida_ou_faltando_geram_erro():
    repetida = {**GRUPOS, "Extra": ("qtdAnteriores",)}
    faltando = {grupo: f for grupo, f in GRUPOS.items() if grupo != "Dano"}
    with pytest.raises(ValueError, match="Repetidas"):
        grupo_de_cada_feature(repetida)
    with pytest.raises(ValueError, match="sem grupo"):
        grupo_de_cada_feature(faltando)


def test_amostragem_e_reproduzivel_e_sem_repeticao():
    treino, validacao = _conjunto(1000, 0), _conjunto(800, 1)
    primeira = sortear_amostras(treino, validacao)
    segunda = sortear_amostras(treino, validacao)

    assert primeira.explicadas.shape == (500, 25)
    assert primeira.referencia.shape == (100, 25)
    assert len(np.unique(primeira.posicoes)) == 500
    assert np.array_equal(primeira.posicoes, segunda.posicoes)
    pd.testing.assert_frame_equal(primeira.referencia, segunda.referencia)
    # A posição aponta para a partida da validação que foi explicada.
    pd.testing.assert_frame_equal(
        primeira.explicadas,
        validacao.iloc[primeira.posicoes][list(FEATURE_COLUMNS)].reset_index(drop=True),
    )
    assert not np.array_equal(primeira.posicoes, sortear_posicoes(800, 500, semente=7))


def test_amostra_maior_que_o_conjunto_gera_erro():
    with pytest.raises(ValueError):
        sortear_posicoes(10, 11)


def test_importancia_por_feature_e_por_grupo():
    features = ["mediaKills_5", "mediaKills_hist", "nivelAnterior"]
    grupos = {"Kills": ("mediaKills_5", "mediaKills_hist"), "Nível": ("nivelAnterior",)}
    valores = pd.DataFrame({
        "mediaKills_5": [1.0, -1.0],
        "mediaKills_hist": [-1.0, 3.0],
        "nivelAnterior": [0.5, -0.5],
    })
    entradas = pd.DataFrame({
        "mediaKills_5": [10.0, 2.0], "mediaKills_hist": [1.0, 9.0], "nivelAnterior": [3.0, 1.0],
    })

    por_feature = importancia_features(valores, entradas[features], grupos).set_index("feature")
    assert por_feature.loc["mediaKills_hist", "importancia"] == pytest.approx(2.0)
    assert por_feature.loc["mediaKills_5", "importancia"] == pytest.approx(1.0)
    assert por_feature["percentual"].sum() == pytest.approx(100)
    assert por_feature.loc["mediaKills_5", "correlacao"] == pytest.approx(1.0)
    assert por_feature.index[0] == "mediaKills_hist"  # ordenada da maior para a menor

    # Linha 1: 1 + (-1) = 0; linha 2: -1 + 3 = 2. Média do módulo = 1, não 1 + 2.
    por_grupo = importancia_grupos(valores, grupos).set_index("grupo")
    assert por_grupo.loc["Kills", "importancia"] == pytest.approx(1.0)
    assert por_grupo.loc["Nível", "importancia"] == pytest.approx(0.5)
    assert por_grupo.loc["Kills", "percentual"] == pytest.approx(100 * 1 / 1.5)
    assert por_grupo.loc["Kills", "features"] == 2


def test_verificacao_aceita_valores_corretos_e_rejeita_errados():
    valores = np.array([[1.0, -0.5], [0.0, 2.0]])
    referencia = np.array([4.0, 6.0])  # média 5
    base = np.array([5.0, 5.0])
    previsoes = np.array([5.5, 7.0])

    erros = verificar_valores_shap(valores, base, previsoes, referencia)
    assert erros["erro_soma"] == pytest.approx(0)
    with pytest.raises(ValueError, match="soma|previsão"):
        verificar_valores_shap(valores, base, previsoes + 0.01, referencia)
    with pytest.raises(ValueError, match="valor base"):
        verificar_valores_shap(valores, base + 0.01, previsoes + 0.01, referencia)


def test_shap_usa_toda_a_referencia_e_e_reproduzivel():
    treino, validacao = _conjunto(300, 0), _conjunto(200, 1)
    amostras = sortear_amostras(treino, validacao, n_explicadas=5, n_referencia=100)
    modelo = LinearRegression().fit(treino[list(FEATURE_COLUMNS)], treino[TARGET_COLUMN])

    explicacao = calcular_valores_shap(modelo.predict, amostras)
    repetida = calcular_valores_shap(modelo.predict, amostras)
    assert np.array_equal(explicacao.values, repetida.values)

    # Com a referência inteira, o valor base é a média das previsões nas 100 partidas.
    assert explicacao.base_values == pytest.approx(modelo.predict(amostras.referencia).mean())
    # No modelo linear, o valor SHAP exato é coef · (x − média da referência).
    esperado = modelo.coef_ * (amostras.explicadas - amostras.referencia.mean()).to_numpy()
    np.testing.assert_allclose(explicacao.values, esperado, atol=1e-8)


def test_analise_completa_gera_tabelas_e_graficos(tmp_path):
    treino, validacao = _conjunto(600, 0), _conjunto(600, 1)
    modelo = LinearRegression().fit(treino[list(FEATURE_COLUMNS)], treino[TARGET_COLUMN])
    analise = analisar_modelo(modelo.predict, treino, validacao)

    assert len(analise.valores) == 500
    assert list(analise.valores.columns) == [
        COLUNA_POSICAO, *FEATURE_COLUMNS, COLUNA_VALOR_BASE, COLUNA_PREVISAO
    ]
    assert len(analise.features) == 25
    assert analise.grupos["grupo"].iloc[0] == "Kills"  # mediaKills_hist domina o alvo

    caminhos = salvar_graficos(analise, tmp_path, "modelo_teste")
    assert len(caminhos) == 5
    assert all(caminho.stat().st_size > 0 for caminho in caminhos)
