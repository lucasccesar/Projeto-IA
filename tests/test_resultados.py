import pandas as pd

from src.evaluation.resultados import formatar_tabela, salvar_tabela


def _tabela():
    return pd.DataFrame({"modelo": ["knn", "arvore"], "k": [300, 5], "MAE": [5.1234567, 5.5]})


def test_salva_csv_com_seis_casas_e_cria_a_pasta(tmp_path):
    pasta = tmp_path / "metricas"
    caminho = salvar_tabela(_tabela(), "resumo.csv", pasta)

    assert caminho == pasta / "resumo.csv"
    assert caminho.read_text().splitlines() == [
        "modelo,k,MAE",
        "knn,300,5.123457",
        "arvore,5,5.500000",
    ]


def test_csv_gravado_pode_ser_lido_de_volta(tmp_path):
    caminho = salvar_tabela(_tabela(), "resumo.csv", tmp_path)
    lido = pd.read_csv(caminho)
    assert lido["modelo"].tolist() == ["knn", "arvore"]
    assert lido["k"].tolist() == [300, 5]
    assert lido["MAE"].tolist() == [5.123457, 5.5]


def test_formata_para_o_terminal_com_tres_casas_e_sem_indice():
    linhas = formatar_tabela(_tabela()).splitlines()
    assert linhas[0].split() == ["modelo", "k", "MAE"]
    assert linhas[1].split() == ["knn", "300", "5.123"]
    assert linhas[2].split() == ["arvore", "5", "5.500"]
