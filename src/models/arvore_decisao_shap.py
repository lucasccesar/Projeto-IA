"""Análise SHAP da Árvore de Decisão com menor MAE na validação."""

import time
from pathlib import Path

import pandas as pd
from sklearn.tree import DecisionTreeRegressor

from src.data.dataset_final import carregar_dataset_final, separar_entradas_alvo
from src.evaluation.explicabilidade import analisar_modelo, salvar_graficos
from src.evaluation.resultados import formatar_tabela, salvar_tabela
from src.models.arvore_decisao import (
    ARQUIVO_RESUMO as ARQUIVO_GRADE_ORIGINAL,
    criar_modelo,
    melhor_configuracao,
)
from src.models.arvore_decisao_ag import (
    ARQUIVO_GRADE_AMPLIADA,
    ARQUIVO_RESUMO as ARQUIVO_AG,
)
from src.preprocessing.separacao_dados import dividir_por_tempo
from src.utils.caminhos import PASTA_FIGURAS, PASTA_METRICAS

MODELO = "arvore_decisao_shap"

ARQUIVO_VALORES = f"{MODELO}_valores.csv"
ARQUIVO_FEATURES = f"{MODELO}_features.csv"
ARQUIVO_GRUPOS = f"{MODELO}_grupos.csv"
ARQUIVO_COMPARACAO = f"{MODELO}_comparacao.csv"


def selecionar_configuracao(pasta: Path = PASTA_METRICAS) -> tuple[str, float, dict]:
    """Lê as três buscas e retorna a origem, o MAE e os parâmetros da vencedora."""
    buscas = (
        ("grade original", ARQUIVO_GRADE_ORIGINAL, "MAE"),
        ("grade ampliada", ARQUIVO_GRADE_AMPLIADA, "MAE_validacao"),
        ("algoritmo genético", ARQUIVO_AG, "MAE"),
    )
    candidatas = []
    for origem, arquivo, coluna_mae in buscas:
        tabela = pd.read_csv(pasta / arquivo, keep_default_na=False)
        if "conjunto" in tabela:
            tabela = tabela.loc[tabela["conjunto"] == "validacao"]
        melhor = tabela.nsmallest(1, coluna_mae)
        linha = melhor.iloc[0]
        configuracao = melhor_configuracao(melhor)
        if "criterion" in linha:
            configuracao.update(
                criterion=linha["criterion"],
                min_samples_split=int(linha["min_samples_split"]),
                max_features=float(linha["max_features"]),
            )
        candidatas.append((origem, float(linha[coluna_mae]), configuracao))

    return min(candidatas, key=lambda candidata: candidata[1])


def comparar_importancias(
    features: pd.DataFrame, arvore: DecisionTreeRegressor
) -> pd.DataFrame:
    """Compara a média do módulo SHAP com a redução de erro da árvore explicada."""
    importancia_arvore = pd.Series(
        arvore.feature_importances_, index=arvore.feature_names_in_
    )
    comparacao = features.rename(columns={"importancia": "importancia_shap"}).copy()
    comparacao["importancia_arvore"] = comparacao["feature"].map(importancia_arvore)
    for medida in ("shap", "arvore"):
        comparacao[f"posicao_{medida}"] = (
            comparacao[f"importancia_{medida}"].rank(method="min", ascending=False).astype(int)
        )
    return comparacao


def main() -> None:
    treino, validacao, _ = dividir_por_tempo(carregar_dataset_final())
    origem, mae, configuracao = selecionar_configuracao()
    print(f"Busca escolhida: {origem} (MAE na validação: {mae:.6f})")
    print(f"Hiperparâmetros: {configuracao}")

    inicio = time.perf_counter()
    X_treino, y_treino = separar_entradas_alvo(treino)
    arvore = criar_modelo(**configuracao).fit(X_treino, y_treino)
    analise = analisar_modelo(arvore.predict, treino, validacao)
    duracao_analise = time.perf_counter() - inicio

    comparacao = comparar_importancias(analise.features, arvore)
    salvar_tabela(analise.valores, ARQUIVO_VALORES)
    salvar_tabela(analise.features, ARQUIVO_FEATURES)
    salvar_tabela(analise.grupos, ARQUIVO_GRUPOS)
    salvar_tabela(comparacao, ARQUIVO_COMPARACAO)
    salvar_graficos(analise, PASTA_FIGURAS, MODELO)
    duracao_total = time.perf_counter() - inicio

    print(formatar_tabela(analise.grupos))
    print()
    print(formatar_tabela(comparacao))
    print(f"\nTreino e análise SHAP em {duracao_analise:.1f} s")
    print(f"Tempo com a gravação das tabelas e dos gráficos: {duracao_total:.1f} s")
    print(f"Maiores diferenças na verificação: {analise.verificacao}")
    print(f"Resultados salvos em {PASTA_METRICAS} e {PASTA_FIGURAS}")


if __name__ == "__main__":
    main()
