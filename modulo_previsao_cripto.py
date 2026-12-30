"""Modelos estatísticos para acompanhar e prever preços de criptomoedas (numpy/scipy, sem dependências extras).

Modelos (todos sobre log-preços/log-retornos diários; cripto negocia 365 dias por ano):
- Passeio aleatório: o melhor palpite é o último preço; a incerteza cresce com √h. É a referência (benchmark).
- GBM (movimento browniano geométrico): passeio aleatório com tendência = média histórica dos log-retornos.
- GARCH(1,1): σ²ₜ = ω + α·ε²ₜ₋₁ + β·σ²ₜ₋₁, estimado por máxima verossimilhança; prevê a volatilidade,
  que volta à média de longo prazo ω/(1−α−β). Centro = último preço (sem tendência).
- AR(1) nos retornos: rₜ = c + φ·rₜ₋₁ + eₜ (MQO); captura momento (φ>0) ou reversão (φ<0) de curto prazo.
- Holt (suavização exponencial dupla) no log-preço: nível + tendência, parâmetros por mínimos quadrados.

Intervalos: quantis da lognormal com a variância acumulada de cada modelo (bandas de 50% e 90%).
Backtest (validação fora da amostra, origem móvel): para cada origem, estima só com o passado e compara a
previsão de h dias com o preço realizado. Métricas: MAE e RMSE em %, U de Theil (RMSE do modelo / RMSE do
passeio aleatório; abaixo de 1 = melhor que o ingênuo), p-valor de Diebold-Mariano (a diferença de erro
para o passeio aleatório é estatisticamente significativa?), acerto de direção e cobertura do intervalo de 90%.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

DIAS_ANO = 365
MODELOS = ["Passeio aleatório", "GBM (tendência)", "GARCH(1,1)", "AR(1)", "Holt"]
QUANTIS = {"p05": 0.05, "p25": 0.25, "p50": 0.50, "p75": 0.75, "p95": 0.95}


def log_retornos(precos: pd.Series) -> pd.Series:
    return np.log(precos.astype(float)).diff().dropna()


# ──────────────────────────────────────────────
# GARCH(1,1)
# ──────────────────────────────────────────────

def ajustar_garch(r: np.ndarray) -> dict:
    """GARCH(1,1) gaussiano em retornos centrados, por máxima verossimilhança.
    Retorna ω, α, β, a variância condicional (série) e a do próximo dia."""
    e = np.asarray(r, dtype=float) - np.mean(r)
    var0 = float(np.var(e))

    def variancias(par):
        omega, alfa, beta = par
        s2 = np.empty(len(e))
        s2[0] = var0
        for t in range(1, len(e)):
            s2[t] = omega + alfa * e[t - 1] ** 2 + beta * s2[t - 1]
        return s2

    def nll(par):
        omega, alfa, beta = par
        if omega <= 0 or alfa < 0 or beta < 0 or alfa + beta >= 0.999:
            return 1e12
        s2 = variancias(par)
        return 0.5 * np.sum(np.log(2 * np.pi * s2) + e ** 2 / s2)

    inicio = [var0 * 0.05, 0.08, 0.90]
    res = minimize(nll, inicio, method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-10, "fatol": 1e-8})
    omega, alfa, beta = res.x if res.fun < 1e11 else inicio
    s2 = variancias((omega, alfa, beta))
    proxima = omega + alfa * e[-1] ** 2 + beta * s2[-1]
    return {"omega": float(omega), "alfa": float(alfa), "beta": float(beta), "variancias": s2,
            "variancia_proxima": float(proxima), "persistencia": float(alfa + beta),
            "variancia_longo_prazo": float(omega / max(1 - alfa - beta, 1e-6))}


def variancia_acumulada_garch(g: dict, h: int) -> np.ndarray:
    """Soma das variâncias diárias previstas de 1 a h dias (variância do log-retorno acumulado)."""
    persist, vlp = g["persistencia"], g["variancia_longo_prazo"]
    diarias = np.array([vlp + persist ** (k - 1) * (g["variancia_proxima"] - vlp) for k in range(1, h + 1)])
    return np.cumsum(diarias)


# ──────────────────────────────────────────────
# Holt (suavização exponencial dupla)
# ──────────────────────────────────────────────

def _holt_filtro(y: np.ndarray, a: float, b: float):
    nivel, tend = y[0], y[1] - y[0]
    erros = []
    for t in range(1, len(y)):
        prev = nivel + tend
        erros.append(y[t] - prev)
        novo = a * y[t] + (1 - a) * prev
        tend = b * (novo - nivel) + (1 - b) * tend
        nivel = novo
    return nivel, tend, np.array(erros)


def ajustar_holt(log_precos: np.ndarray) -> dict:
    def sse(par):
        a, b = par
        if not (0.01 <= a <= 0.99 and 0.0 <= b <= 0.5):
            return 1e12
        return float(np.sum(_holt_filtro(log_precos, a, b)[2] ** 2))
    res = minimize(sse, [0.9, 0.05], method="Nelder-Mead", options={"maxiter": 2000})
    a, b = res.x if res.fun < 1e11 else (0.9, 0.05)
    nivel, tend, erros = _holt_filtro(log_precos, a, b)
    return {"alfa": float(a), "beta": float(b), "nivel": float(nivel), "tendencia": float(tend),
            "sigma": float(np.std(erros, ddof=1))}


# ──────────────────────────────────────────────
# Previsões
# ──────────────────────────────────────────────

def _caminho(p0: float, mu_acum: np.ndarray, var_acum: np.ndarray) -> pd.DataFrame:
    sd = np.sqrt(np.maximum(var_acum, 0))
    dados = {nome: p0 * np.exp(mu_acum + norm.ppf(q) * sd) for nome, q in QUANTIS.items()}
    return pd.DataFrame(dados, index=pd.RangeIndex(1, len(mu_acum) + 1, name="dia"))


def prever(precos: pd.Series, h: int, garch: dict | None = None) -> dict:
    """{modelo: DataFrame (dia 1..h) com quantis p05..p95 do preço}; usa só os dados recebidos."""
    precos = precos.dropna().astype(float)
    r = log_retornos(precos).values
    p0, passos = float(precos.iloc[-1]), np.arange(1, h + 1)
    sigma, mu = float(np.std(r, ddof=1)), float(np.mean(r))
    saida = {
        "Passeio aleatório": _caminho(p0, np.zeros(h), sigma ** 2 * passos),
        "GBM (tendência)": _caminho(p0, mu * passos, sigma ** 2 * passos),
    }
    g = garch or ajustar_garch(r)
    saida["GARCH(1,1)"] = _caminho(p0, np.zeros(h), variancia_acumulada_garch(g, h))

    x, y = r[:-1], r[1:]
    phi = float(np.cov(x, y, ddof=1)[0, 1] / np.var(x, ddof=1)) if len(x) > 2 and np.var(x) > 0 else 0.0
    phi = float(np.clip(phi, -0.99, 0.99))
    c = float(np.mean(y) - phi * np.mean(x))
    s_e = float(np.std(y - (c + phi * x), ddof=2))
    retornos_prev, ultimo = [], r[-1]
    for _ in range(h):
        ultimo = c + phi * ultimo
        retornos_prev.append(ultimo)
    # variância do retorno acumulado de um AR(1): soma de (1 + φ + ... + φ^(k-1))²·σ²
    fatores = np.array([((1 - phi ** k) / (1 - phi)) ** 2 if phi != 1 else k ** 2 for k in range(1, h + 1)])
    saida["AR(1)"] = _caminho(p0, np.cumsum(retornos_prev), s_e ** 2 * np.cumsum(fatores))

    holt = ajustar_holt(np.log(precos.values))
    mu_holt = holt["nivel"] + holt["tendencia"] * passos - np.log(p0)
    saida["Holt"] = _caminho(p0, mu_holt, holt["sigma"] ** 2 * passos)
    return saida


def estatisticas_ar1(precos: pd.Series) -> dict:
    """AR(1) nos log-retornos, rₜ = c + φ·rₜ₋₁ + eₜ, com t e p-valor de φ (H₀: φ = 0, retornos sem memória)."""
    from scipy import stats
    r = log_retornos(precos).values
    x, y = r[:-1], r[1:]
    n = len(y)
    sxx = float(np.sum((x - x.mean()) ** 2))
    phi = float(np.sum((x - x.mean()) * (y - y.mean())) / sxx)
    c = float(y.mean() - phi * x.mean())
    s2 = float(np.sum((y - c - phi * x) ** 2) / (n - 2))
    t = phi / (s2 / sxx) ** 0.5
    return {"phi": phi, "t": float(t), "p": float(2 * stats.t.sf(abs(t), n - 2)), "n": n}


def diebold_mariano(erros_modelo, erros_referencia, h: int = 1) -> float:
    """p-valor do teste de Diebold-Mariano (H₀: mesma precisão). dₜ = e²(modelo) − e²(referência);
    variância de longo prazo de Newey-West com h − 1 defasagens (previsões de h passos se sobrepõem)."""
    from scipy import stats
    d = np.asarray(erros_modelo, dtype=float) ** 2 - np.asarray(erros_referencia, dtype=float) ** 2
    t_n = len(d)
    if t_n < 5 or np.allclose(d, 0):
        return float("nan")
    dc = d - d.mean()
    lrv = float(np.sum(dc ** 2) / t_n)
    for k in range(1, min(max(h - 1, 0), t_n - 1) + 1):
        lrv += 2 * (1 - k / (h)) * float(np.sum(dc[k:] * dc[:-k]) / t_n)
    if lrv <= 0:
        return float("nan")
    estatistica = d.mean() / (lrv / t_n) ** 0.5
    return float(2 * stats.norm.sf(abs(estatistica)))


def resumo_previsoes(previsoes: dict, p0: float) -> pd.DataFrame:
    linhas = []
    for modelo, df in previsoes.items():
        fim = df.iloc[-1]
        linhas.append({"Modelo": modelo, "Preço Previsto (mediana)": fim["p50"],
                       "Variação Prevista (%)": 100 * (fim["p50"] / p0 - 1),
                       "Mínimo 90%": fim["p05"], "Máximo 90%": fim["p95"],
                       "Amplitude do IC 90% (%)": 100 * (fim["p95"] - fim["p05"]) / p0})
    return pd.DataFrame(linhas)


def backtest(precos: pd.Series, h: int, n_origens: int = 60, janela: int = 365, passo: int | None = None) -> pd.DataFrame:
    """Validação fora da amostra com origem móvel: em cada origem t, ajusta com [t−janela, t] e prevê t+h."""
    precos = precos.dropna().astype(float)
    passo = passo or max(1, h // 2)
    ultimas = range(len(precos) - h - 1, janela, -passo)
    origens = sorted(list(ultimas)[:n_origens])
    if len(origens) < 10:
        raise ValueError("Histórico curto demais para o backtest; aumente o período.")
    erros = {m: [] for m in MODELOS}
    acertos = {m: [] for m in MODELOS}
    cobertura = {m: [] for m in MODELOS}
    for t in origens:
        treino = precos.iloc[t - janela:t + 1]
        real = float(precos.iloc[t + h])
        p0 = float(treino.iloc[-1])
        prev = prever(treino, h)
        for m in MODELOS:
            fim = prev[m].iloc[-1]
            erros[m].append(100 * (fim["p50"] / real - 1))
            mov_prev, mov_real = fim["p50"] - p0, real - p0
            if m != "Passeio aleatório" and abs(mov_prev) > 1e-12:
                acertos[m].append(np.sign(mov_prev) == np.sign(mov_real))
            cobertura[m].append(fim["p05"] <= real <= fim["p95"])
    rmse_ingenuo = float(np.sqrt(np.mean(np.square(erros["Passeio aleatório"]))))
    defasagens = max(1, int(np.ceil(h / passo)))          # quantas origens vizinhas compartilham o mesmo período
    linhas = []
    for m in MODELOS:
        e = np.array(erros[m])
        rmse = float(np.sqrt(np.mean(e ** 2)))
        p_dm = (float("nan") if m == "Passeio aleatório"
                else diebold_mariano(e, erros["Passeio aleatório"], defasagens))
        linhas.append({"Modelo": m, "MAE (%)": float(np.mean(np.abs(e))), "RMSE (%)": rmse,
                       "U de Theil": rmse / rmse_ingenuo if rmse_ingenuo > 0 else float("nan"),
                       "p-valor DM": p_dm,
                       "Acerto de Direção (%)": 100 * float(np.mean(acertos[m])) if acertos[m] else float("nan"),
                       "Cobertura IC 90% (%)": 100 * float(np.mean(cobertura[m])), "Previsões": len(e)})
    return pd.DataFrame(linhas)


def volatilidade_garch_anual(precos: pd.Series) -> pd.Series:
    """Volatilidade condicional do GARCH(1,1), anualizada em %, dia a dia."""
    r = log_retornos(precos)
    g = ajustar_garch(r.values)
    return pd.Series(100 * np.sqrt(g["variancias"] * DIAS_ANO), index=r.index, name="Volatilidade GARCH (%)")


def leitura_backtest(bt: pd.DataFrame, h: int, janela: int) -> str:
    """Interpretação do backtest em uma frase (usada no app e no relatório)."""
    melhor = bt[bt["Modelo"] != "Passeio aleatório"].sort_values("U de Theil").iloc[0]
    n = int(bt["Previsões"].iloc[0])
    if melhor["U de Theil"] < 0.97:
        reducao = f"{100 * (1 - melhor['U de Theil']):.1f}".replace(".", ",")
        conclusao = (f"O melhor modelo foi o {melhor['Modelo']}, com erro {reducao}% menor que o do passeio "
                     "aleatório nas mesmas datas.")
    else:
        conclusao = ("Nenhum modelo superou o passeio aleatório de forma relevante (U de Theil ≥ 0,97): o melhor palpite "
                     "para o preço continua sendo o preço de hoje, como prevê a hipótese de mercado eficiente. O valor "
                     "dos modelos está nas bandas e na volatilidade, para dimensionar risco e posição.")
    return (f"{n} previsões de {h} dias, cada uma estimada só com os {janela} dias anteriores. {conclusao} "
            "Cobertura perto de 90% indica bandas bem calibradas.")
