"""Busca de hiperparâmetros do KNN usando Particle Swarm Optimization (PSO).

Cada partícula tem duas coordenadas contínuas: uma escolhe o K, entre
`K_MINIMO` e `K_MAXIMO`, e a outra escolhe a distância. A posição é arredondada
para o inteiro mais próximo, e cada valor ocupa uma faixa de largura 1, então
todos têm a mesma chance de ser sorteados, inclusive os das bordas.

O espaço de K do PSO é separado de `VALORES_K` da grid search: a grade continua
a mesma, e o PSO pode avaliar qualquer K inteiro do intervalo.

A aptidão é o MAE na validação; o conjunto de teste não participa da busca.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

from src.data.dataset_final import carregar_dataset_final, separar_entradas_alvo
from src.evaluation.metricas import calcular_metricas
from src.evaluation.resultados import formatar_tabela, salvar_tabela
from src.models.knn import DISTANCIAS
from src.preprocessing.separacao_dados import dividir_por_tempo
from src.utils.caminhos import PASTA_FIGURAS, PASTA_METRICAS

MODELO = "knn_pso"
TAMANHO_ENXAME = 8
NUM_ITERACOES = 20
INERCIA = 0.7
COEF_COGNITIVO = 1.5
COEF_SOCIAL = 1.5
SEMENTE = 42

# Intervalo de K do PSO. Contém todos os K da grid search (3 a 300) e vai além de
# 300, porque o melhor K da grade ficou na borda.
K_MINIMO = 1
K_MAXIMO = 600

ARQUIVO_BUSCA = "knn_pso_busca.csv"
ARQUIVO_RESUMO = "knn_pso_kills.csv"
ARQUIVO_HISTORICO = "knn_pso_convergencia.csv"
ARQUIVO_GRAFICO = "knn_pso_convergencia.png"


def limites_posicao(
    k_minimo: int, k_maximo: int, n_distancias: int
) -> tuple[np.ndarray, np.ndarray]:
    """Limites contínuos de cada coordenada, com meia unidade a mais em cada borda.

    Assim o arredondamento dá a mesma faixa de largura 1 a todos os valores.
    """
    inferiores = np.array([k_minimo - 0.5, -0.5])
    superiores = np.array([k_maximo + 0.5, n_distancias - 0.5])
    return inferiores, superiores


def decodificar_posicao(
    posicao: np.ndarray, k_minimo: int, k_maximo: int, distancias: list[str]
) -> tuple[int, str]:
    """Converte as coordenadas contínuas em um K inteiro e em uma distância."""
    k = int(np.clip(np.floor(posicao[0] + 0.5), k_minimo, k_maximo))
    indice_distancia = int(np.clip(np.floor(posicao[1] + 0.5), 0, len(distancias) - 1))
    return k, distancias[indice_distancia]


class AvaliadorKNN:
    """Calcula o MAE na validação de um KNN com qualquer K até `k_maximo`.

    Para cada distância, os `k_maximo` vizinhos de cada partida da validação são
    buscados uma única vez, como na grid search de `knn.py`. Eles vêm ordenados do
    mais próximo para o mais distante, então a previsão com K vizinhos é a média das
    kills dos K primeiros. O resultado é o mesmo de treinar um KNN para cada K.
    """

    def __init__(
        self, treino: pd.DataFrame, validacao: pd.DataFrame, k_maximo: int
    ) -> None:
        X_treino, y_treino = separar_entradas_alvo(treino)
        X_validacao, self.y_validacao = separar_entradas_alvo(validacao)
        if k_maximo > len(X_treino):
            raise ValueError("O maior K não pode ser maior que a quantidade de partidas do treino.")

        escala = StandardScaler().fit(X_treino)
        self.X_treino = escala.transform(X_treino)
        self.X_validacao = escala.transform(X_validacao)
        self.kills_treino = y_treino.to_numpy(dtype=float)
        self.k_maximo = k_maximo
        self._somas: dict[str, np.ndarray] = {}

    def _somas_acumuladas(self, distancia: str) -> np.ndarray:
        """Soma das kills dos primeiros vizinhos de cada partida (coluna j: j + 1 vizinhos)."""
        if distancia not in self._somas:
            busca = NearestNeighbors(n_neighbors=self.k_maximo, metric=distancia, n_jobs=-1)
            vizinhos = busca.fit(self.X_treino).kneighbors(
                self.X_validacao, return_distance=False
            )
            self._somas[distancia] = np.cumsum(self.kills_treino[vizinhos], axis=1)
        return self._somas[distancia]

    def avaliar(self, k: int, distancia: str) -> dict:
        previsoes = self._somas_acumuladas(distancia)[:, k - 1] / k
        metricas = calcular_metricas(self.y_validacao, previsoes)
        return {
            "k": k,
            "distancia": distancia,
            "MAE_validacao": metricas["MAE"],
            "RMSE_validacao": metricas["RMSE"],
            "R2_validacao": metricas["R2"],
        }


def buscar_hiperparametros_pso(
    treino: pd.DataFrame,
    validacao: pd.DataFrame,
    tamanho_enxame: int = TAMANHO_ENXAME,
    num_iteracoes: int = NUM_ITERACOES,
    semente: int = SEMENTE,
    k_minimo: int = K_MINIMO,
    k_maximo: int = K_MAXIMO,
    distancias: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Executa o PSO e retorna as configurações avaliadas e o histórico de convergência.

    Configurações repetidas são armazenadas em cache, evitando avaliar o mesmo
    KNN mais de uma vez. O histórico registra o melhor MAE encontrado até cada
    iteração, inclusive a população inicial (iteração zero).

    Uma partícula que sai dos limites volta para a borda e tem a velocidade daquela
    coordenada zerada, para não ficar presa empurrando contra o limite.
    """
    distancias = DISTANCIAS if distancias is None else distancias
    if tamanho_enxame < 1 or num_iteracoes < 1:
        raise ValueError("O tamanho do enxame e o número de iterações devem ser positivos.")
    if not 1 <= k_minimo <= k_maximo:
        raise ValueError("Os limites de K devem satisfazer 1 ≤ k_minimo ≤ k_maximo.")

    avaliador = AvaliadorKNN(treino, validacao, k_maximo)
    rng = np.random.default_rng(semente)

    inferiores, superiores = limites_posicao(k_minimo, k_maximo, len(distancias))
    velocidade_maxima = superiores - inferiores
    posicoes = rng.uniform(inferiores, superiores, size=(tamanho_enxame, 2))
    velocidades = np.zeros_like(posicoes)

    cache: dict[tuple[int, str], dict] = {}
    historico = []
    melhor_global_posicao = None
    melhor_global_mae = float("inf")

    def avaliar(posicao: np.ndarray) -> dict:
        chave = decodificar_posicao(posicao, k_minimo, k_maximo, distancias)
        if chave not in cache:
            cache[chave] = avaliador.avaliar(*chave)
        return cache[chave]

    melhores_posicoes = posicoes.copy()
    melhores_maes = np.full(tamanho_enxame, float("inf"))

    for iteracao in range(num_iteracoes + 1):
        for indice, posicao in enumerate(posicoes):
            mae = avaliar(posicao)["MAE_validacao"]

            if mae < melhores_maes[indice]:
                melhores_maes[indice] = mae
                melhores_posicoes[indice] = posicao.copy()

            if mae < melhor_global_mae:
                melhor_global_mae = mae
                melhor_global_posicao = posicao.copy()

        k, distancia = decodificar_posicao(melhor_global_posicao, k_minimo, k_maximo, distancias)
        historico.append({
            "iteracao": iteracao,
            "melhor_MAE_validacao": melhor_global_mae,
            "k": k,
            "distancia": distancia,
            "configuracoes_avaliadas": len(cache),
        })

        if iteracao == num_iteracoes:
            break

        r1 = rng.random(posicoes.shape)
        r2 = rng.random(posicoes.shape)
        velocidades = (
            INERCIA * velocidades
            + COEF_COGNITIVO * r1 * (melhores_posicoes - posicoes)
            + COEF_SOCIAL * r2 * (melhor_global_posicao - posicoes)
        )
        velocidades = np.clip(velocidades, -velocidade_maxima, velocidade_maxima)
        posicoes = posicoes + velocidades

        fora = (posicoes < inferiores) | (posicoes > superiores)
        posicoes = np.clip(posicoes, inferiores, superiores)
        velocidades[fora] = 0.0

    busca = (
        pd.DataFrame(cache.values())
        .sort_values("MAE_validacao", kind="stable")
        .reset_index(drop=True)
    )
    return busca, pd.DataFrame(historico)


def resumo_validacao(busca: pd.DataFrame, partidas: int) -> pd.DataFrame:
    """Resume a melhor configuração encontrada pelo PSO."""
    melhor = busca.iloc[0]
    return pd.DataFrame([{
        "conjunto": "validacao",
        "modelo": MODELO,
        "k": int(melhor["k"]),
        "distancia": str(melhor["distancia"]),
        "partidas": partidas,
        "MAE": melhor["MAE_validacao"],
        "RMSE": melhor["RMSE_validacao"],
        "R2": melhor["R2_validacao"],
    }])


def salvar_grafico_convergencia(historico: pd.DataFrame) -> None:
    """Salva o gráfico do melhor MAE encontrado ao longo das iterações."""
    PASTA_FIGURAS.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(
        historico["iteracao"],
        historico["melhor_MAE_validacao"],
        marker="o",
    )
    ax.set_title("Convergência do PSO para o KNN")
    ax.set_xlabel("Iteração")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylabel("Melhor MAE na validação")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(PASTA_FIGURAS / ARQUIVO_GRAFICO, dpi=150)
    plt.close(fig)


def main() -> None:
    treino, validacao, _ = dividir_por_tempo(carregar_dataset_final())
    busca, historico = buscar_hiperparametros_pso(treino, validacao)
    resumo = resumo_validacao(busca, len(validacao))

    salvar_tabela(busca, ARQUIVO_BUSCA)
    salvar_tabela(resumo, ARQUIVO_RESUMO)
    salvar_tabela(historico, ARQUIVO_HISTORICO)
    salvar_grafico_convergencia(historico)

    total = (K_MAXIMO - K_MINIMO + 1) * len(DISTANCIAS)
    print("Configurações avaliadas pelo PSO:")
    print(formatar_tabela(busca.head(10)))
    print()
    print(formatar_tabela(resumo))
    print(f"Configurações únicas avaliadas: {len(busca)} de {total}")
    print(f"Resultados salvos em {PASTA_METRICAS}")
    print(f"Gráfico salvo em {PASTA_FIGURAS / ARQUIVO_GRAFICO}")


if __name__ == "__main__":
    main()
