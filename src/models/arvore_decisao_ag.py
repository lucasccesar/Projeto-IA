"""AG clássico para buscar os hiperparâmetros da Árvore de Decisão.

Cada indivíduo é um vetor com os 5 hiperparâmetros da árvore, todos representados
como números. O fitness é o MAE na validação, sem transformação, e o AG o minimiza.
Cada configuração é treinada só no treino; o conjunto de teste não participa da busca.

Para comparar, o módulo também executa nas mesmas partidas a grade original de
`arvore_decisao.py` e uma grade ampliada, que cobre os mesmos hiperparâmetros do AG.

O AG usa codificação real, seleção por torneio, cruzamento uniforme, mutação
gaussiana e elitismo:

    1. população inicial sorteada com distribuição uniforme dentro dos limites;
    2. a cada geração, o melhor indivíduo passa direto para a seguinte (elitismo);
    3. os demais nascem de dois pais escolhidos por torneio, com cruzamento uniforme
       e mutação gaussiana em cada gene, limitada ao intervalo do gene.

Com `--teste`, avalia no teste a configuração já encontrada pelo AG (não refaz a busca).
"""

import argparse
import time
from collections.abc import Callable
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from src.data.dataset_final import carregar_dataset_final, separar_entradas_alvo
from src.evaluation.avaliacao_teste import avaliar_no_teste
from src.evaluation.metricas import calcular_metricas, metricas_treino_validacao
from src.evaluation.resultados import CASAS_ARQUIVO, formatar_tabela, salvar_tabela
from src.models.arvore_decisao import (
    SEM_LIMITE,
    SEMENTE,
    buscar_hiperparametros as buscar_grade_original,
    criar_modelo,
    melhor_configuracao as melhor_configuracao_original,
)
from src.preprocessing.separacao_dados import dividir_por_tempo
from src.utils.caminhos import PASTA_FIGURAS, PASTA_METRICAS

MODELO = "arvore_decisao_ag"

ARQUIVO_HISTORICO = "arvore_decisao_ag_historico.csv"
ARQUIVO_POPULACOES = "arvore_decisao_ag_populacoes.csv"
ARQUIVO_RESUMO = "arvore_decisao_ag_kills.csv"
ARQUIVO_COMPARACAO = "arvore_decisao_ag_comparacao.csv"
ARQUIVO_GRADE_AMPLIADA = "arvore_decisao_grade_ampliada.csv"
ARQUIVO_FIGURA = "arvore_decisao_ag_convergencia.png"
ARQUIVO_TESTE = "arvore_decisao_ag_teste.csv"

# Parâmetros do AG.
N_INDIVIDUOS = 10
N_GERACOES = 10
MINIMO_INDIVIDUOS = 10
MINIMO_GERACOES = 10
TAMANHO_TORNEIO = 3
TAXA_CRUZAMENTO = 0.9
TAXA_MUTACAO = 0.2  # probabilidade de cada gene mutar: 1 / número de genes
SIGMA_MUTACAO = 0.1  # desvio da mutação, como fração da largura do intervalo do gene
N_ELITE = 1

# O criterion é categórico; no vetor, < 0,5 → squared_error e ≥ 0,5 → poisson.
# friedman_mse ficou de fora porque é igual ao squared_error (e está obsoleto no
# scikit-learn 1.9), e absolute_error porque cada treino fica lento demais.
CRITERIOS = ("squared_error", "poisson")
PARAMETROS = ("criterion", "max_depth", "min_samples_leaf", "min_samples_split", "max_features")
INTEIROS = ("max_depth", "min_samples_leaf", "min_samples_split")

# Limites de cada gene, na ordem de PARAMETROS. Contêm os valores da grade original
# (max_depth até 20 ou sem limite, min_samples_leaf até 1000).
LIMITES = {
    "criterion": (0.0, 1.0),
    "max_depth": (2, 30),
    "min_samples_leaf": (1, 2000),
    "min_samples_split": (2, 2000),
    "max_features": (0.1, 1.0),
}

# Grade ampliada: os mesmos hiperparâmetros do AG, com 3 valores para cada numérico
# (as quantidades de amostras em escala logarítmica) e os 2 critérios: 162 combinações.
GRADE_AMPLIADA = {
    "criterion": list(CRITERIOS),
    "max_depth": [4, 8, 16],
    "min_samples_leaf": [10, 100, 1000],
    "min_samples_split": [2, 100, 2000],
    "max_features": [0.33, 0.67, 1.0],
}


@dataclass
class ResultadoAG:
    """Resultado de uma execução do AG.

    `geracoes` tem uma entrada por geração (a 0 é a população inicial), com a
    população e o fitness de todos os indivíduos.
    """

    melhor: np.ndarray
    fitness: float
    geracoes: list[dict]


def _matriz_limites(limites: dict[str, tuple[float, float]]) -> np.ndarray:
    """Limites como matriz (genes × 2), na ordem de PARAMETROS."""
    if tuple(limites) != PARAMETROS:
        raise ValueError(f"Os limites devem seguir a ordem {PARAMETROS}.")
    return np.array(list(limites.values()), dtype=float)


def inicializar_populacao(
    n_individuos: int, limites: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """População inicial sorteada com distribuição uniforme dentro dos limites."""
    minimo, maximo = limites[:, 0], limites[:, 1]
    return minimo + rng.random((n_individuos, len(limites))) * (maximo - minimo)


def selecionar_por_torneio(
    populacao: np.ndarray, valores: np.ndarray, tamanho: int, rng: np.random.Generator
) -> np.ndarray:
    """Sorteia `tamanho` indivíduos sem reposição e retorna o de menor fitness."""
    competidores = rng.choice(len(populacao), size=tamanho, replace=False)
    return populacao[competidores[np.argmin(valores[competidores])]].copy()


def cruzar(
    pai: np.ndarray, mae: np.ndarray, taxa: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Cruzamento uniforme: cada gene do filho vem de um dos pais, com chance de 50%.

    Com probabilidade 1 − `taxa`, não há cruzamento e os filhos são cópias dos pais.
    """
    if rng.random() >= taxa:
        return pai.copy(), mae.copy()
    do_pai = rng.random(len(pai)) < 0.5
    return np.where(do_pai, pai, mae), np.where(do_pai, mae, pai)


def mutar(
    individuo: np.ndarray,
    limites: np.ndarray,
    taxa: float,
    sigma: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Mutação gaussiana: cada gene muta com probabilidade `taxa`.

    O desvio é `sigma` vezes a largura do intervalo do gene, e o resultado volta
    para dentro dos limites.
    """
    minimo, maximo = limites[:, 0], limites[:, 1]
    muta = rng.random(len(individuo)) < taxa
    ruido = rng.normal(0.0, sigma * (maximo - minimo))
    return np.clip(np.where(muta, individuo + ruido, individuo), minimo, maximo)


def otimizar_ag(
    fitness: Callable[[np.ndarray], np.ndarray],
    limites: np.ndarray,
    n_individuos: int = N_INDIVIDUOS,
    n_geracoes: int = N_GERACOES,
    tamanho_torneio: int = TAMANHO_TORNEIO,
    taxa_cruzamento: float = TAXA_CRUZAMENTO,
    taxa_mutacao: float = TAXA_MUTACAO,
    sigma_mutacao: float = SIGMA_MUTACAO,
    n_elite: int = N_ELITE,
    semente: int = SEMENTE,
) -> ResultadoAG:
    """Minimiza `fitness` com o AG clássico (torneio, cruzamento uniforme, mutação, elitismo).

    `fitness` recebe a população inteira (indivíduos × genes) e retorna um valor
    por indivíduo. Com elitismo, o melhor fitness de cada geração nunca piora.
    """
    if n_individuos < MINIMO_INDIVIDUOS:
        raise ValueError(
            f"A população deve ter pelo menos {MINIMO_INDIVIDUOS} indivíduos "
            f"(recebido: {n_individuos})."
        )
    if n_geracoes < MINIMO_GERACOES:
        raise ValueError(
            f"O AG deve executar pelo menos {MINIMO_GERACOES} gerações "
            f"(recebido: {n_geracoes})."
        )
    rng = np.random.default_rng(semente)

    populacao = inicializar_populacao(n_individuos, limites, rng)
    valores = np.asarray(fitness(populacao), dtype=float)
    geracoes = [{"geracao": 0, "populacao": populacao.copy(), "fitness": valores.copy()}]

    for geracao in range(1, n_geracoes + 1):
        elite = np.argsort(valores, kind="stable")[:n_elite]
        filhos = [populacao[i].copy() for i in elite]
        while len(filhos) < n_individuos:
            pai = selecionar_por_torneio(populacao, valores, tamanho_torneio, rng)
            mae = selecionar_por_torneio(populacao, valores, tamanho_torneio, rng)
            for filho in cruzar(pai, mae, taxa_cruzamento, rng):
                filhos.append(mutar(filho, limites, taxa_mutacao, sigma_mutacao, rng))
        populacao = np.array(filhos[:n_individuos])
        valores = np.asarray(fitness(populacao), dtype=float)
        geracoes.append({"geracao": geracao, "populacao": populacao.copy(),
                         "fitness": valores.copy()})

    melhor = min(
        ((registro["populacao"][i], registro["fitness"][i])
         for registro in geracoes for i in range(n_individuos)),
        key=lambda par: par[1],
    )
    return ResultadoAG(melhor=melhor[0].copy(), fitness=float(melhor[1]), geracoes=geracoes)


def vetor_para_configuracao(
    vetor: np.ndarray, limites: dict[str, tuple[float, float]] = LIMITES
) -> dict:
    """Converte os genes de um indivíduo nos hiperparâmetros da árvore.

    O vetor é limitado aos limites de cada gene; o criterion é escolhido por
    arredondamento (0 → squared_error, 1 → poisson), os inteiros são arredondados
    para o inteiro mais próximo e o max_features para as casas gravadas nos CSVs.
    Assim, a configuração gravada é exatamente a que foi treinada e avaliada.
    """
    matriz = _matriz_limites(limites)
    valores = np.clip(np.asarray(vetor, dtype=float), matriz[:, 0], matriz[:, 1])

    configuracao = {}
    for nome, valor in zip(PARAMETROS, valores):
        if nome == "criterion":
            configuracao[nome] = CRITERIOS[int(valor >= 0.5)]
        elif nome in INTEIROS:
            configuracao[nome] = int(round(valor))
        else:
            configuracao[nome] = round(float(valor), CASAS_ARQUIVO)
    return configuracao


def _chave(configuracao: dict) -> tuple:
    return tuple(configuracao[nome] for nome in PARAMETROS)


class AvaliadorArvore:
    """Fitness do AG: MAE na validação da árvore treinada só no treino.

    Guarda as métricas de cada configuração já treinada: indivíduos que viram a
    mesma configuração (depois do arredondamento), como o da elite, não treinam de
    novo. Registra o fitness de todos os indivíduos de todas as gerações.
    """

    def __init__(
        self,
        treino: pd.DataFrame,
        validacao: pd.DataFrame,
        limites: dict[str, tuple[float, float]] = LIMITES,
        mostrar_progresso: bool = False,
    ) -> None:
        self.X_treino, self.y_treino = separar_entradas_alvo(treino)
        self.X_val, self.y_val = separar_entradas_alvo(validacao)
        self.limites = limites
        self.mostrar_progresso = mostrar_progresso
        self.metricas: dict[tuple, dict[str, float]] = {}
        self.registros: list[dict] = []
        self.geracao = 0

    def metricas_da_configuracao(self, configuracao: dict) -> dict[str, float]:
        """MAE, RMSE e R² na validação, treinando a árvore só se ainda não foi treinada."""
        chave = _chave(configuracao)
        if chave not in self.metricas:
            modelo = criar_modelo(**configuracao).fit(self.X_treino, self.y_treino)
            self.metricas[chave] = calcular_metricas(self.y_val, modelo.predict(self.X_val))
        return self.metricas[chave]

    def __call__(self, populacao: np.ndarray) -> np.ndarray:
        """MAE na validação de cada indivíduo da população."""
        maes = []
        for individuo, vetor in enumerate(populacao):
            configuracao = vetor_para_configuracao(vetor, self.limites)
            novo = _chave(configuracao) not in self.metricas
            mae = self.metricas_da_configuracao(configuracao)["MAE"]
            maes.append(mae)
            self.registros.append({
                "geracao": self.geracao,
                "individuo": individuo,
                **configuracao,
                "MAE": mae,
                "novo_treino": novo,
            })
        if self.mostrar_progresso:
            print(
                f"Geração {self.geracao}: menor MAE {min(maes):.4f}, "
                f"{len(self.metricas)} treinos até agora"
            )
        self.geracao += 1
        return np.array(maes)


def historico_por_geracao(populacoes: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por geração: avaliações e treinos acumulados, MAE médio e melhores MAEs.

    `MAE_melhor` é o melhor MAE encontrado até aquela geração, e as colunas dos
    hiperparâmetros são as da configuração que o obteve.
    """
    linhas, melhor = [], None
    avaliacoes = treinos = 0
    for geracao, grupo in populacoes.groupby("geracao", sort=True):
        avaliacoes += len(grupo)
        treinos += int(grupo["novo_treino"].sum())
        melhor_geracao = grupo.loc[grupo["MAE"].idxmin()]
        if melhor is None or melhor_geracao["MAE"] < melhor["MAE"]:
            melhor = melhor_geracao
        linhas.append({
            "geracao": geracao,
            "avaliacoes": avaliacoes,
            "treinos": treinos,
            "MAE_medio": grupo["MAE"].mean(),
            "MAE_melhor_geracao": melhor_geracao["MAE"],
            "MAE_melhor": melhor["MAE"],
            **{nome: melhor[nome] for nome in PARAMETROS},
        })
    return pd.DataFrame(linhas)


def buscar_hiperparametros(
    treino: pd.DataFrame,
    validacao: pd.DataFrame,
    limites: dict[str, tuple[float, float]] = LIMITES,
    n_individuos: int = N_INDIVIDUOS,
    n_geracoes: int = N_GERACOES,
    mostrar_progresso: bool = False,
) -> tuple[dict, dict[str, float], pd.DataFrame, pd.DataFrame]:
    """Roda o AG e retorna a melhor configuração, suas métricas, o histórico e as populações.

    As populações têm uma linha por indivíduo de cada geração, com o fitness (MAE)
    e se a configuração precisou de um treino novo.
    """
    avaliador = AvaliadorArvore(treino, validacao, limites, mostrar_progresso)
    resultado = otimizar_ag(
        avaliador, _matriz_limites(limites), n_individuos=n_individuos, n_geracoes=n_geracoes
    )
    populacoes = pd.DataFrame(avaliador.registros)
    configuracao = vetor_para_configuracao(resultado.melhor, limites)
    return (
        configuracao,
        avaliador.metricas_da_configuracao(configuracao),
        historico_por_geracao(populacoes),
        populacoes,
    )


def buscar_grade(
    treino: pd.DataFrame, validacao: pd.DataFrame, grade: dict = GRADE_AMPLIADA
) -> pd.DataFrame:
    """Treina uma árvore para cada combinação da grade e avalia no treino e na validação.

    Retorna uma linha por combinação, da menor para a maior MAE na validação, no
    mesmo formato de `arvore_decisao_busca.csv`, com os hiperparâmetros a mais.
    """
    X_treino, y_treino = separar_entradas_alvo(treino)
    X_val, y_val = separar_entradas_alvo(validacao)

    resultados = []
    for valores in product(*grade.values()):
        configuracao = dict(zip(grade, valores))
        modelo = criar_modelo(**configuracao).fit(X_treino, y_treino)
        metricas = metricas_treino_validacao(modelo, X_treino, y_treino, X_val, y_val)
        resultados.append({
            **configuracao,
            "profundidade_real": modelo.get_depth(),
            "folhas": modelo.get_n_leaves(),
            **metricas,
            "diferenca_MAE": metricas["MAE_validacao"] - metricas["MAE_treino"],
        })
    return (
        pd.DataFrame(resultados)
        .sort_values("MAE_validacao", kind="stable")
        .reset_index(drop=True)
    )


def resumo_validacao(
    configuracao: dict, metricas: dict[str, float], partidas: int
) -> pd.DataFrame:
    """Uma linha com a configuração encontrada pelo AG, no formato dos demais modelos."""
    return pd.DataFrame([{
        "conjunto": "validacao",
        "modelo": MODELO,
        **configuracao,
        "partidas": partidas,
        **metricas,
    }])


def linha_comparacao(
    busca: str,
    configuracao: dict,
    metricas: dict[str, float],
    avaliacoes: int,
    treinos: int,
    segundos: float,
) -> dict:
    """Uma linha da comparação entre as buscas, com os 5 hiperparâmetros.

    Os hiperparâmetros que a busca não varia ficam com o padrão do scikit-learn
    (`max_features=1.0` equivale a usar todas as features).
    """
    completa = {"criterion": "squared_error", "min_samples_split": 2, "max_features": 1.0,
                **configuracao}
    if completa["max_depth"] is None:
        completa["max_depth"] = SEM_LIMITE
    return {
        "busca": busca,
        "avaliacoes": avaliacoes,
        "treinos": treinos,
        "tempo_segundos": segundos,
        **{nome: completa[nome] for nome in PARAMETROS},
        "MAE": metricas["MAE"],
        "RMSE": metricas["RMSE"],
        "R2": metricas["R2"],
    }


def _metricas_da_busca(linha: pd.Series) -> dict[str, float]:
    return {"MAE": linha["MAE_validacao"], "RMSE": linha["RMSE_validacao"],
            "R2": linha["R2_validacao"]}


def grafico_convergencia(
    historico: pd.DataFrame,
    caminho: str | Path,
    mae_grade_ampliada: float | None = None,
    mae_grade_original: float | None = None,
) -> None:
    """Grava o gráfico de convergência do AG.

    À esquerda, o melhor MAE até cada geração, comparado com o melhor das grades.
    À direita, o MAE médio da população junto com o melhor: quando as curvas se
    aproximam, a população se concentrou perto da melhor configuração.
    """
    fig = Figure(figsize=(12, 4.5))
    eixo_melhor, eixo_media = fig.subplots(1, 2)
    geracoes = historico["geracao"]

    eixo_melhor.plot(geracoes, historico["MAE_melhor"], marker="o", color="#2563eb",
                     label="Melhor até a geração (AG)")
    if mae_grade_ampliada is not None:
        eixo_melhor.axhline(mae_grade_ampliada, color="#16a34a", linestyle="--",
                            label=f"Grade ampliada ({mae_grade_ampliada:.3f})")
    if mae_grade_original is not None:
        eixo_melhor.axhline(mae_grade_original, color="#94a3b8", linestyle=":",
                            label=f"Grade original ({mae_grade_original:.3f})")
    eixo_melhor.set_title("Melhor MAE na validação")

    eixo_media.plot(geracoes, historico["MAE_medio"], marker="o", color="#d97706",
                    label="Média da população")
    eixo_media.plot(geracoes, historico["MAE_melhor"], marker="o", color="#2563eb",
                    label="Melhor até a geração")
    eixo_media.set_title("MAE médio da população na validação")

    for eixo in (eixo_melhor, eixo_media):
        eixo.set_xlabel("Geração (0 = população inicial)")
        eixo.set_ylabel("MAE (kills)")
        eixo.set_xticks(geracoes)
        eixo.grid(alpha=0.3)
        eixo.legend()
    fig.suptitle("Árvore de Decisão: convergência do AG")
    fig.tight_layout()
    fig.savefig(caminho, dpi=120)


def _cronometrar(funcao: Callable, *args, **kwargs) -> tuple:
    """Executa a função e retorna o resultado e o tempo em segundos."""
    inicio = time.perf_counter()
    resultado = funcao(*args, **kwargs)
    return resultado, time.perf_counter() - inicio


def configuracao_do_resumo(resumo: pd.DataFrame) -> dict:
    """Configuração de menor MAE no resumo de validação (`arvore_decisao_ag_kills.csv`)."""
    if resumo.empty:
        raise ValueError("O resumo de validação está vazio.")
    linha = resumo.nsmallest(1, "MAE").iloc[0]
    return {
        "criterion": str(linha["criterion"]),
        "max_depth": int(linha["max_depth"]),
        "min_samples_leaf": int(linha["min_samples_leaf"]),
        "min_samples_split": int(linha["min_samples_split"]),
        "max_features": float(linha["max_features"]),
    }


def avaliar_teste(
    treino: pd.DataFrame, teste: pd.DataFrame, resumo: pd.DataFrame
) -> pd.DataFrame:
    """Avalia no teste a configuração encontrada pelo AG, junto com a baseline."""
    configuracao = configuracao_do_resumo(resumo)
    return avaliar_no_teste(criar_modelo(**configuracao), treino, teste, MODELO, configuracao)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--teste",
        action="store_true",
        help="avalia no teste a configuração já encontrada pelo AG (não refaz a busca)",
    )
    args = parser.parse_args()

    # Lê o dataset final, gerado por `python -m src.data.dataset_final`.
    treino, validacao, teste = dividir_por_tempo(carregar_dataset_final())
    if args.teste:
        resultado = avaliar_teste(treino, teste, pd.read_csv(PASTA_METRICAS / ARQUIVO_RESUMO))
        salvar_tabela(resultado, ARQUIVO_TESTE)
        print(formatar_tabela(resultado))
        print(f"Resultados salvos em {PASTA_METRICAS}")
        return

    (configuracao, metricas, historico, populacoes), tempo_ag = _cronometrar(
        buscar_hiperparametros, treino, validacao, mostrar_progresso=True
    )
    grade_ampliada, tempo_ampliada = _cronometrar(buscar_grade, treino, validacao)
    grade_original, tempo_original = _cronometrar(buscar_grade_original, treino, validacao)

    melhor_ampliada = grade_ampliada.iloc[0]
    melhor_original = grade_original.iloc[0]
    comparacao = pd.DataFrame([
        linha_comparacao(
            "grade_original", melhor_configuracao_original(grade_original),
            _metricas_da_busca(melhor_original), len(grade_original), len(grade_original),
            tempo_original,
        ),
        linha_comparacao(
            "grade_ampliada", {nome: melhor_ampliada[nome] for nome in PARAMETROS},
            _metricas_da_busca(melhor_ampliada), len(grade_ampliada), len(grade_ampliada),
            tempo_ampliada,
        ),
        linha_comparacao(
            "ag", configuracao, metricas, int(historico["avaliacoes"].iloc[-1]),
            int(historico["treinos"].iloc[-1]), tempo_ag,
        ),
    ])
    resumo = resumo_validacao(configuracao, metricas, len(validacao))

    salvar_tabela(historico, ARQUIVO_HISTORICO)
    salvar_tabela(populacoes, ARQUIVO_POPULACOES)
    salvar_tabela(resumo, ARQUIVO_RESUMO)
    salvar_tabela(grade_ampliada, ARQUIVO_GRADE_AMPLIADA)
    salvar_tabela(comparacao, ARQUIVO_COMPARACAO)
    PASTA_FIGURAS.mkdir(parents=True, exist_ok=True)
    grafico_convergencia(
        historico, PASTA_FIGURAS / ARQUIVO_FIGURA,
        melhor_ampliada["MAE_validacao"], melhor_original["MAE_validacao"],
    )

    print()
    print(formatar_tabela(historico))
    print()
    print(formatar_tabela(comparacao))
    print(f"Resultados salvos em {PASTA_METRICAS} e {PASTA_FIGURAS}")


if __name__ == "__main__":
    main()
