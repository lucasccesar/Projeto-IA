"""Funções compartilhadas da análise SHAP, usadas por todos os modelos.

Todos os modelos são explicados nas mesmas partidas: 500 da validação, explicadas
em relação a uma referência (background) de 100 partidas do treino, as duas
sorteadas com a semente 42. Os valores são calculados com o `PermutationExplainer`,
que só precisa da função de previsão do modelo.

Como várias features são correlacionadas (por exemplo, `mediaKills_5`,
`mediaKills_20` e `mediaKills_hist`), a importância pode ficar dividida entre
elas. Por isso a importância também é calculada por grupo de features.
"""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.data.dataset_final import separar_entradas_alvo
from src.preprocessing.feature_historico import DESVIO_KILLS, FEATURE_COLUMNS, JANELAS

SEMENTE = 42
N_EXPLICADAS = 500
N_REFERENCIA = 100
N_PERMUTACOES = 10
# Diferença máxima aceita na verificação dos valores SHAP (em kills).
TOLERANCIA = 1e-6

# Colunas da tabela de valores SHAP, além de uma coluna por feature.
COLUNA_POSICAO = "posicao_validacao"
COLUNA_VALOR_BASE = "valor_base"
COLUNA_PREVISAO = "previsao"


def _janelas(nome: str) -> tuple[str, ...]:
    """Nomes da feature em cada janela do histórico (5, 20 e todo o histórico)."""
    return tuple(f"{nome}_{sufixo}" for sufixo in JANELAS)


GRUPOS = {
    "Experiência": ("qtdAnteriores",),
    "Nível": ("nivelAnterior",),
    "Kills": ("killsUltimaPartida", *_janelas("mediaKills"), DESVIO_KILLS),
    "Dano": _janelas("mediaDano"),
    "Headshots": _janelas("mediaHeadshots"),
    "Rounds": _janelas("mediaRounds"),
    "Vitórias": _janelas("taxaVitorias"),
    "Tiros por kill": _janelas("tirosPorKill"),
    "Kills por round": _janelas("killsPorRound"),
}


@dataclass
class AmostrasSHAP:
    """Partidas usadas na análise: as explicadas (validação) e a referência (treino).

    `posicoes` é a posição de cada partida explicada no conjunto de validação.
    """

    explicadas: pd.DataFrame
    referencia: pd.DataFrame
    posicoes: np.ndarray


@dataclass
class AnaliseSHAP:
    """Resultado da análise SHAP de um modelo nas partidas explicadas.

    `verificacao` tem as maiores diferenças encontradas por `verificar_valores_shap`.
    """

    explicacao: shap.Explanation
    valores: pd.DataFrame
    features: pd.DataFrame
    grupos: pd.DataFrame
    verificacao: dict[str, float]


def grupo_de_cada_feature(
    grupos: dict[str, tuple[str, ...]] = GRUPOS, features: tuple[str, ...] = FEATURE_COLUMNS
) -> dict[str, str]:
    """{feature: grupo}. Gera erro se uma feature faltar, repetir ou não existir."""
    contagem = pd.Series([f for nomes in grupos.values() for f in nomes]).value_counts()
    repetidas = sorted(contagem[contagem > 1].index)
    faltando = sorted(set(features) - set(contagem.index))
    desconhecidas = sorted(set(contagem.index) - set(features))
    if repetidas or faltando or desconhecidas:
        raise ValueError(
            "Cada feature deve estar em exatamente um grupo. "
            f"Repetidas: {repetidas}; sem grupo: {faltando}; desconhecidas: {desconhecidas}."
        )
    return {feature: grupo for grupo, features in grupos.items() for feature in features}


def sortear_posicoes(n_linhas: int, n_amostras: int, semente: int = SEMENTE) -> np.ndarray:
    """Posições sorteadas sem reposição, em ordem crescente."""
    if n_amostras > n_linhas:
        raise ValueError(f"Não há {n_amostras} linhas para sortear (só {n_linhas}).")
    rng = np.random.default_rng(semente)
    return np.sort(rng.choice(n_linhas, size=n_amostras, replace=False))


def sortear_amostras(
    treino: pd.DataFrame,
    validacao: pd.DataFrame,
    n_explicadas: int = N_EXPLICADAS,
    n_referencia: int = N_REFERENCIA,
    semente: int = SEMENTE,
) -> AmostrasSHAP:
    """Sorteia as partidas explicadas na validação e a referência no treino.

    Depende só do tamanho dos conjuntos e da semente, então é igual para todos os modelos.
    """
    posicoes = sortear_posicoes(len(validacao), n_explicadas, semente)
    posicoes_referencia = sortear_posicoes(len(treino), n_referencia, semente)
    explicadas, _ = separar_entradas_alvo(validacao.iloc[posicoes])
    referencia, _ = separar_entradas_alvo(treino.iloc[posicoes_referencia])
    return AmostrasSHAP(
        explicadas=explicadas.reset_index(drop=True),
        referencia=referencia.reset_index(drop=True),
        posicoes=posicoes,
    )


def calcular_valores_shap(
    prever: Callable[[pd.DataFrame], np.ndarray],
    amostras: AmostrasSHAP,
    n_permutacoes: int = N_PERMUTACOES,
    semente: int = SEMENTE,
    *,
    mostrar_progresso: bool = False,
) -> shap.Explanation:
    """Valores SHAP das partidas explicadas com o `PermutationExplainer`.

    Cada permutação é percorrida nos dois sentidos e custa 2·M + 1 avaliações
    (M = número de features); por isso `max_evals` é n_permutacoes · (2·M + 1).
    O masker recebe `max_samples` igual ao tamanho da referência, para usar todas
    as partidas dela, sem reamostrar.
    """
    referencia = amostras.referencia
    masker = shap.maskers.Independent(referencia, max_samples=len(referencia))
    if masker.data.shape[0] != len(referencia):
        raise ValueError("O masker reduziu a referência; todas as partidas devem ser usadas.")

    explainer = shap.PermutationExplainer(prever, masker, seed=semente)
    n_features = amostras.explicadas.shape[1]
    return explainer(
        amostras.explicadas, max_evals=n_permutacoes * (2 * n_features + 1),
        silent=not mostrar_progresso,
    )


def verificar_valores_shap(
    valores: np.ndarray,
    valores_base: np.ndarray,
    previsoes: np.ndarray,
    previsoes_referencia: np.ndarray,
    tolerancia: float = TOLERANCIA,
) -> dict[str, float]:
    """Confere as duas propriedades que os valores SHAP devem ter.

    1. O valor base é a média das previsões nas partidas de referência.
    2. Em cada partida, valor base + soma dos valores SHAP = previsão do modelo.

    Gera erro se alguma diferença passar da tolerância e retorna as maiores diferenças.
    """
    erro_base = float(np.max(np.abs(valores_base - np.mean(previsoes_referencia))))
    erro_soma = float(np.max(np.abs(valores_base + valores.sum(axis=1) - previsoes)))
    if erro_base > tolerancia:
        raise ValueError(f"O valor base difere da média das previsões da referência: {erro_base}")
    if erro_soma > tolerancia:
        raise ValueError(f"Valor base + valores SHAP difere da previsão: {erro_soma}")
    return {"erro_valor_base": erro_base, "erro_soma": erro_soma}


def tabela_valores(
    explicacao: shap.Explanation, posicoes: np.ndarray, previsoes: np.ndarray
) -> pd.DataFrame:
    """Uma linha por partida explicada: posição na validação, valores SHAP, base e previsão."""
    valores = pd.DataFrame(explicacao.values, columns=explicacao.feature_names)
    valores.insert(0, COLUNA_POSICAO, posicoes)
    valores[COLUNA_VALOR_BASE] = explicacao.base_values
    valores[COLUNA_PREVISAO] = previsoes
    return valores


def _percentual(importancia: pd.Series) -> pd.Series:
    return 100 * importancia / importancia.sum()


def importancia_features(
    valores: pd.DataFrame, entradas: pd.DataFrame, grupos: dict[str, tuple[str, ...]] = GRUPOS
) -> pd.DataFrame:
    """Importância de cada feature: média do |valor SHAP|, em kills e em % do total.

    `correlacao` é a correlação entre o valor da feature e o seu valor SHAP: positiva
    quando valores altos da feature aumentam a previsão e negativa quando diminuem.
    """
    features = list(entradas.columns)
    grupo_de = grupo_de_cada_feature(grupos, tuple(features))
    importancia = valores[features].abs().mean()
    correlacao = [
        np.corrcoef(entradas[f], valores[f])[0, 1] if entradas[f].std() and valores[f].std()
        else np.nan
        for f in features
    ]
    tabela = pd.DataFrame({
        "feature": features,
        "grupo": [grupo_de[f] for f in features],
        "importancia": importancia.to_numpy(),
        "percentual": _percentual(importancia).to_numpy(),
        "correlacao": correlacao,
    })
    return tabela.sort_values("importancia", ascending=False, kind="stable").reset_index(drop=True)


def importancia_grupos(
    valores: pd.DataFrame, grupos: dict[str, tuple[str, ...]] = GRUPOS
) -> pd.DataFrame:
    """Importância de cada grupo: média do |soma dos valores SHAP do grupo|.

    Os valores SHAP são somados dentro do grupo antes do módulo: efeitos opostos de
    features do mesmo grupo se cancelam, como acontece na previsão.
    """
    por_grupo = pd.DataFrame({
        grupo: valores[list(features)].sum(axis=1) for grupo, features in grupos.items()
    })
    importancia = por_grupo.abs().mean()
    tabela = pd.DataFrame({
        "grupo": importancia.index,
        "features": [len(grupos[grupo]) for grupo in importancia.index],
        "importancia": importancia.to_numpy(),
        "percentual": _percentual(importancia).to_numpy(),
    })
    return tabela.sort_values("importancia", ascending=False, kind="stable").reset_index(drop=True)


def analisar_modelo(
    prever: Callable[[pd.DataFrame], np.ndarray],
    treino: pd.DataFrame,
    validacao: pd.DataFrame,
) -> AnaliseSHAP:
    """Executa a análise completa de um modelo já treinado no treino.

    Sorteia as amostras, calcula e verifica os valores SHAP e as importâncias.
    """
    return analisar_amostras(prever, sortear_amostras(treino, validacao))


def analisar_amostras(
    prever: Callable[[pd.DataFrame], np.ndarray],
    amostras: AmostrasSHAP,
    *,
    semente: int = SEMENTE,
    mostrar_progresso: bool = False,
) -> AnaliseSHAP:
    """Explica amostras prontas para o modelo, inclusive se já foram padronizadas."""
    explicacao = calcular_valores_shap(
        prever, amostras, semente=semente, mostrar_progresso=mostrar_progresso
    )
    previsoes = np.asarray(prever(amostras.explicadas), dtype=float)
    verificacao = verificar_valores_shap(
        explicacao.values, explicacao.base_values, previsoes, prever(amostras.referencia)
    )
    valores = tabela_valores(explicacao, amostras.posicoes, previsoes)
    return AnaliseSHAP(
        explicacao=explicacao,
        valores=valores,
        features=importancia_features(valores, amostras.explicadas),
        grupos=importancia_grupos(valores),
        verificacao=verificacao,
    )


def _salvar(fig: plt.Figure, caminho: str | Path) -> None:
    fig.savefig(caminho, dpi=120, bbox_inches="tight")
    plt.close(fig)


def grafico_beeswarm(explicacao: shap.Explanation, caminho: str | Path) -> None:
    """Valor SHAP de cada partida em cada feature, colorido pelo valor da feature."""
    shap.plots.beeswarm(explicacao, max_display=len(explicacao.feature_names), show=False)
    _salvar(plt.gcf(), caminho)


def grafico_grupos(grupos: pd.DataFrame, caminho: str | Path) -> None:
    """Barras com a importância de cada grupo, em kills e em % do total."""
    fig, eixo = plt.subplots(figsize=(8, 4.5))
    ordem = grupos.sort_values("importancia")
    barras = eixo.barh(ordem["grupo"], ordem["importancia"], color="#2563eb")
    eixo.bar_label(barras, labels=[f"{p:.1f}%" for p in ordem["percentual"]], padding=3)
    eixo.set_xlabel("Média do |valor SHAP| do grupo (kills)")
    eixo.set_title("Importância por grupo de features")
    eixo.margins(x=0.15)
    _salvar(fig, caminho)


def graficos_dependencia(
    explicacao: shap.Explanation, features: list[str], caminho: str | Path
) -> None:
    """Valor SHAP em função do valor da feature, um painel por feature.

    A cor é a feature que mais interage com a do painel, escolhida pelo shap.
    """
    fig, eixos = plt.subplots(1, len(features), figsize=(6 * len(features), 4.5))
    for eixo, feature in zip(np.atleast_1d(eixos), features):
        shap.plots.scatter(explicacao[:, feature], color=explicacao, ax=eixo, show=False)
    fig.tight_layout()
    _salvar(fig, caminho)


def grafico_partida(explicacao: shap.Explanation, indice: int, caminho: str | Path) -> None:
    """Explicação individual (waterfall): da média da referência até a previsão da partida."""
    shap.plots.waterfall(explicacao[indice], max_display=12, show=False)
    _salvar(plt.gcf(), caminho)


def salvar_graficos(
    analise: AnaliseSHAP, pasta: Path, prefixo: str, n_dependencia: int = 3
) -> list[Path]:
    """Grava os gráficos da análise com o prefixo do modelo e retorna os caminhos."""
    pasta.mkdir(parents=True, exist_ok=True)
    previsoes = analise.valores[COLUNA_PREVISAO]
    caminhos = {
        "beeswarm": pasta / f"{prefixo}_beeswarm.png",
        "grupos": pasta / f"{prefixo}_grupos.png",
        "dependencia": pasta / f"{prefixo}_dependencia.png",
        "menor": pasta / f"{prefixo}_partida_menor_previsao.png",
        "maior": pasta / f"{prefixo}_partida_maior_previsao.png",
    }
    grafico_beeswarm(analise.explicacao, caminhos["beeswarm"])
    grafico_grupos(analise.grupos, caminhos["grupos"])
    mais_importantes = list(analise.features["feature"].head(n_dependencia))
    graficos_dependencia(analise.explicacao, mais_importantes, caminhos["dependencia"])
    grafico_partida(analise.explicacao, int(previsoes.idxmin()), caminhos["menor"])
    grafico_partida(analise.explicacao, int(previsoes.idxmax()), caminhos["maior"])
    return list(caminhos.values())
