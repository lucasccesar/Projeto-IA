"""Avaliação final no conjunto de teste, no mesmo formato de `hist_gradient_boosting_teste.csv`.

O modelo é treinado só no treino, com a configuração já escolhida na validação,
e avaliado uma única vez no teste. A baseline (média histórica de kills do
jogador) é avaliada nas mesmas partidas, para comparação.
"""

import pandas as pd

from src.data.colunas import TARGET_COLUMN
from src.data.dataset_final import separar_entradas_alvo
from src.evaluation.metricas import calcular_metricas

BASELINE = "baseline_media"
COLUNA_BASELINE = "mediaKills_hist"


def avaliar_no_teste(
    modelo, treino: pd.DataFrame, teste: pd.DataFrame, nome_modelo: str, configuracao: dict
) -> pd.DataFrame:
    """Treina `modelo` no treino e retorna as métricas no teste da baseline e do modelo.

    `configuracao` são os hiperparâmetros escolhidos na validação, gravados como colunas.
    A linha da baseline fica com esses valores vazios.
    """
    X_treino, y_treino = separar_entradas_alvo(treino)
    X_teste, y_teste = separar_entradas_alvo(teste)
    modelo.fit(X_treino, y_treino)

    linhas = [
        {
            "conjunto": "teste",
            "modelo": BASELINE,
            **{nome: None for nome in configuracao},
            "partidas": len(teste),
            **calcular_metricas(teste[TARGET_COLUMN], teste[COLUNA_BASELINE]),
        },
        {
            "conjunto": "teste",
            "modelo": nome_modelo,
            **configuracao,
            "partidas": len(teste),
            **calcular_metricas(y_teste, modelo.predict(X_teste)),
        },
    ]
    # O tipo Int64 aceita o valor vazio da baseline sem transformar os inteiros em float.
    inteiros = {
        nome: "Int64" for nome, valor in configuracao.items()
        if isinstance(valor, int) and not isinstance(valor, bool)
    }
    return pd.DataFrame(linhas).astype(inteiros)
