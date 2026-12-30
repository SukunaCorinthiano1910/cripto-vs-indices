"""Criptomoedas (Bitcoin, Ethereum, Solana) × índices (Ibovespa e Nasdaq).

Preços do Yahoo Finance. Criptos e Nasdaq são cotados em dólar e o Ibovespa em reais; para comparar
na mesma moeda, as séries são convertidas pelo câmbio USD/BRL do dia (USDBRL=X):
- em reais (visão do investidor brasileiro): ativo em US$ × câmbio;
- em dólares: Ibovespa ÷ câmbio.

Criptomoedas negociam todos os dias e as bolsas só em dias úteis. As séries são alinhadas nos dias úteis
com o último preço disponível (o movimento do fim de semana aparece na segunda-feira), por isso a
volatilidade é anualizada com 252 dias, como a das ações.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ATIVOS = {
    "Bitcoin": "BTC-USD",
    "Ethereum": "ETH-USD",
    "Solana": "SOL-USD",
    "Ibovespa": "^BVSP",
    "Nasdaq": "^IXIC",
}
MOEDA_ORIGEM = {"Bitcoin": "USD", "Ethereum": "USD", "Solana": "USD", "Ibovespa": "BRL", "Nasdaq": "USD"}
CAMBIO = "USDBRL=X"
CRIPTOS = ["Bitcoin", "Ethereum", "Solana"]
INDICES = ["Ibovespa", "Nasdaq"]
# Cor fixa por ativo (paleta categórica de referência, slots 1-5, modos claro e escuro)
CORES = {"Ethereum": "#3987e5", "Bitcoin": "#d95926", "Solana": "#199e70", "Ibovespa": "#c98500", "Nasdaq": "#d55181"}
PERIODOS = {"1 mês": "1mo", "3 meses": "3mo", "6 meses": "6mo", "No ano": "ytd", "1 ano": "1y",
            "2 anos": "2y", "5 anos": "5y", "Máximo": "max"}


def baixar_precos(periodo: str = "1y") -> pd.DataFrame:
    """Fechamentos diários (sem ajuste) dos 5 ativos e do câmbio, colunas com os nomes de ATIVOS e 'USDBRL'."""
    import warnings
    import yfinance as yf
    simbolos = list(ATIVOS.values()) + [CAMBIO]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dados = yf.download(simbolos, period=periodo, auto_adjust=False, progress=False, threads=True)
    if dados is None or dados.empty:
        return pd.DataFrame()
    fech = dados["Close"]
    nomes = {v: k for k, v in ATIVOS.items()}
    nomes[CAMBIO] = "USDBRL"
    fech = fech.rename(columns=nomes)
    fech.index = pd.to_datetime(fech.index).tz_localize(None).normalize()
    return fech.groupby(level=0).last()


def alinhar_dias_uteis(precos: pd.DataFrame) -> pd.DataFrame:
    """Dias úteis, com o último preço disponível de cada série (preenche feriados e fins de semana)."""
    if precos.empty:
        return precos
    dias = pd.bdate_range(precos.index.min(), precos.index.max())
    return precos.reindex(precos.index.union(dias)).sort_index().ffill().reindex(dias)


def converter_moeda(precos: pd.DataFrame, moeda: str = "BRL") -> pd.DataFrame:
    """Põe todos os ativos na mesma moeda usando a coluna USDBRL (já alinhada)."""
    if moeda not in ("BRL", "USD"):
        raise ValueError("Moeda deve ser BRL ou USD.")
    if "USDBRL" not in precos:
        raise ValueError("Sem a cotação do dólar (USDBRL) para converter as moedas.")
    saida = pd.DataFrame(index=precos.index)
    for ativo in ATIVOS:
        if ativo not in precos:
            continue
        origem = MOEDA_ORIGEM[ativo]
        if origem == moeda:
            saida[ativo] = precos[ativo]
        elif moeda == "BRL":
            saida[ativo] = precos[ativo] * precos["USDBRL"]
        else:
            saida[ativo] = precos[ativo] / precos["USDBRL"]
    return saida


def base_100(precos: pd.DataFrame) -> pd.DataFrame:
    """Rebaseia em 100 a partir do primeiro dia em que todos os ativos têm preço."""
    comum = precos.dropna()
    if comum.empty:
        raise ValueError("Os ativos não têm período em comum.")
    return comum / comum.iloc[0] * 100


def metricas(precos: pd.DataFrame, rf_anual_pct: float = 0.0) -> pd.DataFrame:
    """Retorno no período, retorno anualizado, volatilidade, Sharpe, queda máxima e beta contra o Ibovespa."""
    base = precos.dropna()
    r = base.pct_change().dropna()
    anos = max((base.index[-1] - base.index[0]).days / 365.25, 1 / 365.25)
    linhas = []
    for ativo in base.columns:
        total = base[ativo].iloc[-1] / base[ativo].iloc[0] - 1
        anual = (1 + total) ** (1 / anos) - 1
        vol = r[ativo].std() * np.sqrt(252)
        acumulado = base[ativo] / base[ativo].cummax() - 1
        beta = (r[ativo].cov(r["Ibovespa"]) / r["Ibovespa"].var()) if "Ibovespa" in r and r["Ibovespa"].var() > 0 \
            else float("nan")
        linhas.append({
            "Ativo": ativo, "Retorno no Período (%)": 100 * total, "Retorno Anualizado (%)": 100 * anual,
            "Volatilidade Anual (%)": 100 * vol,
            "Sharpe": (100 * anual - rf_anual_pct) / (100 * vol) if vol > 0 else float("nan"),
            "Queda Máxima (%)": 100 * acumulado.min(), "Beta vs Ibovespa": beta,
        })
    return pd.DataFrame(linhas)


def correlacoes(precos: pd.DataFrame) -> pd.DataFrame:
    """Correlação de Pearson dos retornos diários."""
    return precos.dropna().pct_change().dropna().corr()


def drawdowns(precos: pd.DataFrame) -> pd.DataFrame:
    """Distância (%) de cada ativo para a máxima anterior, dia a dia."""
    base = precos.dropna()
    return (base / base.cummax() - 1) * 100
