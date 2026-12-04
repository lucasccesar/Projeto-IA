import numpy as np
import pandas as pd
import pytest

from src.data.dataset_final import FEATURE_COLUMNS, TARGET_COLUMN
from src.evaluation.resultados import salvar_tabela
from src.models.arvore_decisao_ag import (
    LIMITES,
    MINIMO_GERACOES,
    MINIMO_INDIVIDUOS,
    MODELO,
    PARAMETROS,
    AvaliadorArvore,
    buscar_grade,
    buscar_hiperparametros,
    cruzar,
    grafico_convergencia,
    historico_por_geracao,
    inicializar_populacao,
    linha_comparacao,
    mutar,
    otimizar_ag,
    resumo_validacao,
    selecionar_por_torneio,
    vetor_para_configuracao,
)


def _conjunto(n, semente):
    rng = np.random.default_rng(semente)
    df = pd.DataFrame(rng.normal(size=(n, len(FEATURE_COLUMNS))), columns=list(FEATURE_COLUMNS))
    df[TARGET_COLUMN] = (20 + 5 * df["mediaKills_hist"] + rng.normal(size=n)).round().clip(0)
    return df


def _esfera(populacao):
    """Soma dos quadrados: mínimo 0 na origem."""
    return (populacao**2).sum(axis=1)


LIMITES_ESFERA = np.array([[-5.0, 5.0]] * 5)

# Limites pequenos para os testes com o modelo rodarem rápido.
LIMITES_RAPIDOS = {
    **LIMITES, "max_depth": (2, 6), "min_samples_leaf": (1, 30), "min_samples_split": (2, 30)
}


def test_vetor_vira_configuracao_com_inteiros_arredondados_e_criterion_mapeado():
    configuracao = vetor_para_configuracao(np.array([0.2, 6.4, 49.6, 101.5, 0.71234567]))
    assert list(configuracao) == list(PARAMETROS)
    assert configuracao["criterion"] == "squared_error"
    assert configuracao["max_depth"] == 6
    assert configuracao["min_samples_leaf"] == 50
    assert isinstance(configuracao["min_samples_split"], int)
    assert configuracao["max_features"] == 0.712346  # 6 casas, como nos CSVs
    assert vetor_para_configuracao(np.array([0.5, 6, 50, 2, 1.0]))["criterion"] == "poisson"


def test_vetor_fora_dos_limites_e_trazido_para_a_borda():
    configuracao = vetor_para_configuracao(np.array([-3.0, 100, 0, 99_999, 5.0]))
    assert configuracao["criterion"] == "squared_error"
    assert configuracao["max_depth"] == LIMITES["max_depth"][1]
    assert configuracao["min_samples_leaf"] == LIMITES["min_samples_leaf"][0]
    assert configuracao["min_samples_split"] == LIMITES["min_samples_split"][1]
    assert configuracao["max_features"] == LIMITES["max_features"][1]


def test_populacao_inicial_aleatoria_dentro_dos_limites_e_reproduzivel():
    limites = np.array(list(LIMITES.values()), dtype=float)
    populacao = inicializar_populacao(50, limites, np.random.default_rng(42))
    assert populacao.shape == (50, len(PARAMETROS))
    assert ((populacao >= limites[:, 0]) & (populacao <= limites[:, 1])).all()
    assert len(np.unique(populacao[:, 1])) == 50  # sorteada, não fixa

    mesma_semente = inicializar_populacao(50, limites, np.random.default_rng(42))
    outra_semente = inicializar_populacao(50, limites, np.random.default_rng(7))
    assert np.array_equal(populacao, mesma_semente)
    assert not np.array_equal(populacao, outra_semente)


def test_populacao_ou_geracoes_abaixo_do_minimo_geram_erro():
    with pytest.raises(ValueError, match="indivíduos"):
        otimizar_ag(_esfera, LIMITES_ESFERA, n_individuos=MINIMO_INDIVIDUOS - 1)
    with pytest.raises(ValueError, match="gerações"):
        otimizar_ag(_esfera, LIMITES_ESFERA, n_geracoes=MINIMO_GERACOES - 1)


def test_torneio_com_toda_a_populacao_escolhe_o_melhor():
    populacao = np.arange(12.0).reshape(6, 2)
    valores = np.array([5.0, 3.0, 9.0, 1.0, 7.0, 2.0])
    escolhido = selecionar_por_torneio(populacao, valores, 6, np.random.default_rng(0))
    assert np.array_equal(escolhido, populacao[3])


def test_cruzamento_uniforme_troca_genes_entre_os_pais():
    pai, mae = np.zeros(5), np.ones(5)
    filho1, filho2 = cruzar(pai, mae, taxa=1.0, rng=np.random.default_rng(1))
    assert np.array_equal(filho1 + filho2, np.ones(5))  # cada gene veio de um dos pais
    sem_cruzamento = cruzar(pai, mae, taxa=0.0, rng=np.random.default_rng(1))
    assert np.array_equal(sem_cruzamento[0], pai) and np.array_equal(sem_cruzamento[1], mae)


def test_mutacao_respeita_os_limites():
    limites = np.array(list(LIMITES.values()), dtype=float)
    rng = np.random.default_rng(3)
    for _ in range(200):
        mutado = mutar(limites[:, 1].copy(), limites, taxa=1.0, sigma=0.5, rng=rng)
        assert ((mutado >= limites[:, 0]) & (mutado <= limites[:, 1])).all()


def test_melhor_nunca_piora_e_termina_melhor_que_a_populacao_inicial():
    resultado = otimizar_ag(_esfera, LIMITES_ESFERA, n_geracoes=30)
    melhores = [registro["fitness"].min() for registro in resultado.geracoes]
    assert len(resultado.geracoes) == 31  # população inicial + 30 gerações
    assert all(depois <= antes for antes, depois in zip(melhores, melhores[1:]))
    assert melhores[-1] < melhores[0]
    assert resultado.fitness == min(melhores)


def test_fitness_de_todos_os_individuos_e_registrado_em_cada_geracao():
    resultado = otimizar_ag(_esfera, LIMITES_ESFERA)
    assert [registro["geracao"] for registro in resultado.geracoes] == list(range(11))
    for registro in resultado.geracoes:
        assert registro["populacao"].shape == (10, 5)
        np.testing.assert_allclose(registro["fitness"], _esfera(registro["populacao"]))


def test_ag_e_reproduzivel_com_a_mesma_semente():
    primeiro = otimizar_ag(_esfera, LIMITES_ESFERA, semente=42)
    segundo = otimizar_ag(_esfera, LIMITES_ESFERA, semente=42)
    assert np.array_equal(primeiro.melhor, segundo.melhor)
    assert primeiro.fitness == segundo.fitness


def test_individuos_ficam_dentro_dos_limites():
    avaliados = []

    def fitness(populacao):
        avaliados.append(populacao.copy())
        return _esfera(populacao - 4.9)  # mínimo perto da borda, para a mutação passar dela

    otimizar_ag(fitness, LIMITES_ESFERA, n_geracoes=20)
    todos = np.vstack(avaliados)
    assert ((todos >= -5.0) & (todos <= 5.0)).all()


def test_avaliador_nao_treina_duas_vezes_a_mesma_configuracao():
    avaliador = AvaliadorArvore(_conjunto(300, 0), _conjunto(100, 1), LIMITES_RAPIDOS)
    individuo = np.array([0.2, 4.2, 10.0, 5.0, 1.0])
    quase_igual = np.array([0.3, 3.8, 10.4, 4.6, 1.0])  # arredonda para a mesma configuração
    maes = avaliador(np.vstack([individuo, quase_igual]))
    assert maes[0] == maes[1]
    assert len(avaliador.metricas) == 1
    assert [r["novo_treino"] for r in avaliador.registros] == [True, False]


def test_historico_acumula_avaliacoes_treinos_e_melhor_mae():
    populacoes = pd.DataFrame({
        "geracao": [0, 0, 1, 1],
        "MAE": [5.5, 5.2, 5.2, 5.4],
        "novo_treino": [True, True, False, True],
        **{nome: [1, 2, 2, 3] for nome in PARAMETROS},
    })
    historico = historico_por_geracao(populacoes)
    assert list(historico["avaliacoes"]) == [2, 4]
    assert list(historico["treinos"]) == [2, 3]
    assert list(historico["MAE_medio"]) == pytest.approx([5.35, 5.3])
    assert list(historico["MAE_melhor"]) == pytest.approx([5.2, 5.2])


def test_busca_com_o_modelo_gera_historico_populacoes_e_resumo():
    treino, validacao = _conjunto(300, 0), _conjunto(100, 1)
    configuracao, metricas, historico, populacoes = buscar_hiperparametros(
        treino, validacao, LIMITES_RAPIDOS
    )

    assert list(historico["geracao"]) == list(range(11))
    assert len(populacoes) == 10 * 11  # fitness de todos os indivíduos em cada geração
    assert historico["MAE_melhor"].is_monotonic_decreasing
    assert (historico["MAE_medio"] >= historico["MAE_melhor_geracao"] - 1e-12).all()
    assert historico["treinos"].iloc[-1] == len(populacoes.drop_duplicates(list(PARAMETROS)))
    assert historico["MAE_melhor"].iloc[-1] == pytest.approx(metricas["MAE"])

    resumo = resumo_validacao(configuracao, metricas, len(validacao))
    assert list(resumo.columns) == [
        "conjunto", "modelo", *PARAMETROS, "partidas", "MAE", "RMSE", "R2"
    ]
    assert resumo.loc[0, "modelo"] == MODELO


def test_configuracao_salva_e_lida_do_csv_e_a_mesma(tmp_path):
    configuracao = vetor_para_configuracao(np.array([0.9, 7.3, 120.2, 40.0, 0.4567891]))
    metricas = {"MAE": 5.39, "RMSE": 6.96, "R2": 0.15}
    salvar_tabela(resumo_validacao(configuracao, metricas, 100), "resumo.csv", tmp_path)
    lida = pd.read_csv(tmp_path / "resumo.csv").iloc[0]
    assert {nome: lida[nome] for nome in PARAMETROS} == configuracao


def test_grade_gera_uma_linha_por_combinacao_ordenada_pelo_mae():
    grade = {
        "criterion": ["squared_error", "poisson"],
        "max_depth": [2, 4],
        "min_samples_leaf": [5],
        "min_samples_split": [2],
        "max_features": [1.0],
    }
    busca = buscar_grade(_conjunto(300, 0), _conjunto(100, 1), grade)
    assert len(busca) == 4
    assert busca["MAE_validacao"].is_monotonic_increasing
    assert set(PARAMETROS) <= set(busca.columns)
    assert {"profundidade_real", "folhas", "MAE_treino", "diferenca_MAE"} <= set(busca.columns)


def test_comparacao_completa_os_hiperparametros_da_grade_original():
    linha = linha_comparacao(
        "grade_original", {"max_depth": None, "min_samples_leaf": 50},
        {"MAE": 5.39, "RMSE": 6.96, "R2": 0.15}, 40, 40, 12.5,
    )
    assert linha["criterion"] == "squared_error"
    assert linha["max_depth"] == "None"
    assert linha["min_samples_split"] == 2
    assert linha["max_features"] == 1.0


def test_grafico_de_convergencia_e_gravado(tmp_path):
    historico = pd.DataFrame({
        "geracao": [0, 1, 2],
        "MAE_medio": [6.0, 5.6, 5.4],
        "MAE_melhor": [5.5, 5.4, 5.39],
    })
    caminho = tmp_path / "convergencia.png"
    grafico_convergencia(historico, caminho, 5.392, 5.393)
    assert caminho.is_file() and caminho.stat().st_size > 0


def test_avaliacao_no_teste_usa_a_configuracao_de_menor_mae_do_resumo():
    from src.models.arvore_decisao_ag import avaliar_teste, configuracao_do_resumo

    resumo = pd.DataFrame([
        {"conjunto": "validacao", "modelo": MODELO, "criterion": "squared_error",
         "max_depth": 2, "min_samples_leaf": 5, "min_samples_split": 2,
         "max_features": 1.0, "partidas": 100, "MAE": 3.0, "RMSE": 4.0, "R2": 0.1},
        {"conjunto": "validacao", "modelo": MODELO, "criterion": "poisson",
         "max_depth": 4, "min_samples_leaf": 10, "min_samples_split": 20,
         "max_features": 0.5, "partidas": 100, "MAE": 2.0, "RMSE": 3.0, "R2": 0.2},
    ])
    configuracao = configuracao_do_resumo(resumo)
    assert configuracao == {"criterion": "poisson", "max_depth": 4, "min_samples_leaf": 10,
                            "min_samples_split": 20, "max_features": 0.5}

    resultado = avaliar_teste(_conjunto(300, 0), _conjunto(100, 2), resumo)
    assert list(resultado["modelo"]) == ["baseline_media", MODELO]
    assert list(resultado.columns[2:7]) == list(PARAMETROS)
    assert resultado.loc[1, "criterion"] == "poisson"
    assert pd.isna(resultado.loc[0, "criterion"])

    with pytest.raises(ValueError):
        configuracao_do_resumo(resumo.iloc[0:0])
