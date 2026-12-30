"""Relatório em PDF da comparação Criptomoedas × Ibovespa e Nasdaq (aba Cripto × Índices).

Usa a estrutura de relatorio_base (relatorio_base._Relatorio): figuras e tabelas numeradas,
com legendas explicativas.
"""
from __future__ import annotations

import io
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd

from relatorio_base import _png, _Relatorio, num, pct, plt
import modulo_cripto as mc

# Mesmas cores da aba, nas versões para fundo claro (paleta categórica de referência)
CORES_PAPEL = {"Ethereum": "#2a78d6", "Bitcoin": "#eb6834", "Solana": "#1baf7a", "Ibovespa": "#c98500",
               "Nasdaq": "#d55181"}


def _eixo_datas(ax):
    """Datas na horizontal (sem girar), para não colidirem com a legenda abaixo do gráfico."""
    import matplotlib.dates as mdates
    meses = ["jan", "fev", "mar", "abr", "mai", "jun", "jul", "ago", "set", "out", "nov", "dez"]
    inicio, fim = (mdates.num2date(v) for v in ax.get_xlim())
    if (fim - inicio).days > 3 * 365:
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        return
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=8))
    ax.xaxis.set_major_formatter(plt.FuncFormatter(
        lambda v, _: (lambda d: str(d.year) if d.month == 1 else meses[d.month - 1])(mdates.num2date(v))))


def grafico_base_100(base: pd.DataFrame, moeda: str, log: bool = False) -> io.BytesIO:
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for ativo in base.columns:
        indice = ativo in mc.INDICES
        ax.plot(base.index, base[ativo], label=ativo, color=CORES_PAPEL[ativo], linewidth=2.4 if indice else 1.8)
    ax.axhline(100, color="grey", linewidth=0.8, linestyle=":")
    if log:
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: num(v, 0)))
    ax.set_ylabel(f"Base 100 (em {moeda})", fontsize=11)
    ax.set_title(f"Desempenho em base 100, em {moeda}", fontsize=14)
    ax.legend(fontsize=10, ncol=5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.grid(alpha=0.3)
    _eixo_datas(ax)
    return _png(fig)


def grafico_drawdown(dd: pd.DataFrame) -> io.BytesIO:
    fig, ax = plt.subplots(figsize=(8.5, 4.0))
    for ativo in dd.columns:
        ax.plot(dd.index, dd[ativo], label=ativo, color=CORES_PAPEL[ativo], linewidth=1.8)
    ax.set_ylabel("% abaixo da máxima anterior", fontsize=11)
    ax.set_title("Queda a partir do topo anterior (drawdown)", fontsize=14)
    ax.legend(fontsize=10, ncol=5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.grid(alpha=0.3)
    _eixo_datas(ax)
    return _png(fig)


def grafico_risco_retorno(tabela: pd.DataFrame) -> io.BytesIO:
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    for _, linha in tabela.iterrows():
        ax.scatter(linha["Volatilidade Anual (%)"], linha["Retorno Anualizado (%)"], s=140,
                   color=CORES_PAPEL[linha["Ativo"]], edgecolor="white", linewidth=1.5, zorder=3)
        ax.annotate(linha["Ativo"], (linha["Volatilidade Anual (%)"], linha["Retorno Anualizado (%)"]),
                    textcoords="offset points", xytext=(8, 6), fontsize=10)
    ax.axhline(0, color="grey", linewidth=0.8)
    ax.set_xlabel("Volatilidade anualizada (%)", fontsize=11)
    ax.set_ylabel("Retorno anualizado (%)", fontsize=11)
    ax.set_title("Risco × retorno no período", fontsize=14)
    ax.margins(x=0.15, y=0.15)
    ax.grid(alpha=0.3)
    return _png(fig)


def grafico_correlacao(corr: pd.DataFrame) -> io.BytesIO:
    from matplotlib.colors import LinearSegmentedColormap
    mapa = LinearSegmentedColormap.from_list("divergente", ["#2a78d6", "#f0efec", "#eb6834"])
    n = len(corr)
    fig, ax = plt.subplots(figsize=(1.3 * n + 2.4, 1.1 * n + 1.2))
    img = ax.imshow(corr.values, cmap=mapa, vmin=-1, vmax=1)
    ax.set_xticks(range(n), corr.columns, fontsize=10)
    ax.set_yticks(range(n), corr.index, fontsize=10)
    for i in range(n):
        for j in range(n):
            ax.text(j, i, num(corr.values[i, j]), ha="center", va="center", fontsize=11, color="#0b0b0b")
    fig.colorbar(img, ax=ax, fraction=0.046, pad=0.04).set_label("Correlação", fontsize=10)
    ax.set_title("Correlação dos retornos diários", fontsize=14)
    return _png(fig)


def leitura_automatica(tabela: pd.DataFrame, corr: Optional[pd.DataFrame]) -> list:
    """Frases de interpretação geradas a partir dos números (melhor/pior, risco, correlação)."""
    t = tabela.set_index("Ativo")
    frases = []
    melhor, pior = t["Retorno no Período (%)"].idxmax(), t["Retorno no Período (%)"].idxmin()
    frases.append(f"Melhor desempenho: {melhor} ({pct(t.loc[melhor, 'Retorno no Período (%)'], 1)}); "
                  f"pior: {pior} ({pct(t.loc[pior, 'Retorno no Período (%)'], 1)}).")
    mais_vol = t["Volatilidade Anual (%)"].idxmax()
    menos_vol = t["Volatilidade Anual (%)"].idxmin()
    frases.append(f"Maior volatilidade: {mais_vol} ({pct(t.loc[mais_vol, 'Volatilidade Anual (%)'], 0)} a.a.); "
                  f"menor: {menos_vol} ({pct(t.loc[menos_vol, 'Volatilidade Anual (%)'], 0)} a.a.). A maior queda a "
                  f"partir do topo foi de {pct(t['Queda Máxima (%)'].min(), 1)} ({t['Queda Máxima (%)'].idxmin()}).")
    sharpe = t["Sharpe"].dropna()
    if not sharpe.empty:
        frases.append(f"Melhor relação risco-retorno (Sharpe): {sharpe.idxmax()} ({num(sharpe.max())}).")
    if corr is not None:
        criptos = [c for c in mc.CRIPTOS if c in corr.columns]
        indices = [c for c in mc.INDICES if c in corr.columns]
        if len(criptos) >= 2:
            entre = [corr.loc[a, b] for i, a in enumerate(criptos) for b in criptos[i + 1:]]
            frases.append(f"As criptomoedas andam juntas: correlação entre elas de {num(min(entre))} a "
                          f"{num(max(entre))}, o que limita o ganho de diversificação de manter mais de uma.")
        for indice in indices:
            if criptos:
                valores = [corr.loc[c, indice] for c in criptos]
                frases.append(f"Correlação das criptomoedas com o {indice}: {num(min(valores))} a {num(max(valores))}.")
    return frases


def grafico_previsao(item: dict, moeda: str) -> io.BytesIO:
    """Últimos 180 dias + bandas de 50% e 90% do modelo escolhido + mediana de cada modelo."""
    from modulo_previsao_cripto import MODELOS
    cores = dict(zip(MODELOS, ["#2a78d6", "#eb6834", "#1baf7a", "#c98500", "#d55181"]))
    serie, prev, modelo, h = item["serie"], item["previsoes"], item["modelo"], item["h"]
    hist = serie.iloc[-180:]
    datas = pd.date_range(serie.index[-1] + pd.Timedelta(days=1), periods=h, freq="D")
    fan = prev[modelo]
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    ax.plot(hist.index, hist.values, color="#52514e", linewidth=1.6, label="Histórico")
    ax.fill_between(datas, fan["p05"], fan["p95"], color=cores[modelo], alpha=0.18, linewidth=0,
                    label=f"Intervalo de 90% ({modelo})")
    ax.fill_between(datas, fan["p25"], fan["p75"], color=cores[modelo], alpha=0.35, linewidth=0,
                    label="Intervalo de 50%")
    for nome, df in prev.items():
        ax.plot(datas, df["p50"].values, color=cores[nome], linewidth=2.2 if nome == modelo else 1.3,
                linestyle="-" if nome == modelo else ":", label=f"Mediana: {nome}")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: num(v, 0)))
    ax.set_ylabel(f"Preço ({moeda})", fontsize=11)
    ax.set_title(f"{item['ativo']}: últimos 180 dias e previsão para {h} dias", fontsize=14)
    ax.legend(fontsize=8.5, ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    ax.grid(alpha=0.3)
    _eixo_datas(ax)
    return _png(fig)


def secao_previsao(pdf: "_Relatorio", numero: str, itens: list, moeda: str):
    """Previsão com modelos estatísticos: gráfico, tabela por modelo e backtest de cada criptomoeda."""
    from modulo_previsao_cripto import DIAS_ANO, leitura_backtest, resumo_previsoes
    simbolo = "R$" if moeda == "R$" else "US$"

    def preco(v):
        return f"{simbolo} {num(v)}"

    h, janela, modelo = itens[0]["h"], itens[0]["janela"], itens[0]["modelo"]
    pdf.titulo_secao(f"{numero}. Previsão com modelos estatísticos", espaco_mm=40)
    pdf.paragrafo(
        f"Horizonte de {h} dias, modelos estimados com os últimos {janela} dias de cada criptomoeda. As bandas "
        f"mostram onde o preço deve ficar com 50% e 90% de probabilidade segundo o modelo {modelo}; as linhas "
        "pontilhadas são as medianas dos demais modelos. O backtest mede, fora da amostra, se algum modelo prevê "
        "melhor que o passeio aleatório (o preço de hoje).", 10)
    for i, item in enumerate(itens, start=1):
        serie, g = item["serie"], item["garch"]
        p0 = float(serie.iloc[-1])
        fim = serie.index[-1] + pd.Timedelta(days=h)
        pdf.titulo_secao(f"{numero}.{i} {item['ativo']}", espaco_mm=125)
        vol_hoje = 100 * (g["variancia_proxima"] * DIAS_ANO) ** 0.5
        vol_lp = 100 * (g["variancia_longo_prazo"] * DIAS_ANO) ** 0.5
        pdf.paragrafo(f"Preço em {serie.index[-1]:%d/%m/%Y}: {preco(p0)}. Volatilidade GARCH para amanhã: "
                      f"{pct(vol_hoje, 1)} a.a. (longo prazo: {pct(vol_lp, 1)} a.a.; persistência α + β = "
                      f"{num(g['persistencia'], 3)}).", 10)
        pdf.figura_com_legenda(
            grafico_previsao(item, moeda), f"Previsão de {item['ativo']} para {h} dias",
            f"Linha cinza: preço nos últimos 180 dias. Faixas: intervalos de 50% (mais escura) e 90% do modelo "
            f"{modelo}. Linhas pontilhadas: preço mediano previsto por cada um dos outros modelos.")
        resumo = resumo_previsoes(item["previsoes"], p0)
        pdf.tabela(f"Previsão de {item['ativo']} para {fim:%d/%m/%Y}",
                   ["Modelo", "Preço previsto", "Variação", "Mínimo 90%", "Máximo 90%"],
                   [[l["Modelo"], preco(l["Preço Previsto (mediana)"]), pct(l["Variação Prevista (%)"]),
                     preco(l["Mínimo 90%"]), preco(l["Máximo 90%"])] for _, l in resumo.iterrows()],
                   larguras=(38, 36, 24, 40, 40), fonte_dados="mediana e quantis de 5% e 95% de cada modelo")
        bt = item.get("backtest")
        if bt is not None and not bt.empty:
            pdf.tabela(f"Backtest fora da amostra – {item['ativo']}",
                       ["Modelo", "MAE", "RMSE", "U de Theil", "p-valor DM", "Acerto direção", "Cobertura IC 90%"],
                       [[l["Modelo"], pct(l["MAE (%)"]), pct(l["RMSE (%)"]), num(l["U de Theil"]),
                         "—" if pd.isna(l.get("p-valor DM", float("nan"))) else num(l["p-valor DM"], 4),
                         "—" if pd.isna(l["Acerto de Direção (%)"]) else pct(l["Acerto de Direção (%)"], 1),
                         pct(l["Cobertura IC 90% (%)"], 1)] for _, l in bt.iterrows()],
                       larguras=(34, 20, 20, 22, 24, 28, 30),
                       fonte_dados="p-valor DM: teste de Diebold-Mariano contra o passeio aleatório (H₀: mesma precisão)")
            pdf.paragrafo(f"Leitura: {leitura_backtest(bt, h, janela)}", 10)


def gerar_relatorio_cripto_pdf(precos: pd.DataFrame, moeda: str, periodo: str, rf_pct: float,
                               log: bool = False, momento: Optional[datetime] = None,
                               previsoes: Optional[list] = None) -> bytes:
    """`precos`: preços já convertidos para a mesma moeda (modulo_cripto.converter_moeda), colunas = ativos.
    `moeda`: 'R$' ou 'US$'; `periodo`: rótulo exibido (ex.: '1 ano').
    `previsoes`: itens de aba_previsao_cripto.dados_relatorio (série, previsões, GARCH e backtest por cripto)."""
    momento = momento or datetime.now()
    data_texto = momento.strftime("%d/%m/%Y %H:%M")
    base = mc.base_100(precos)
    inicio, fim = base.index[0], base.index[-1]
    janela = precos.loc[inicio:]
    tabela = mc.metricas(janela, rf_pct)
    corr = mc.correlacoes(janela) if len(janela.columns) >= 2 else None

    pdf = _Relatorio(data_texto, "Criptomoedas × Ibovespa e Nasdaq", rodape="Fonte: Yahoo Finance.")
    pdf.add_page()
    pdf.set_font(pdf.fonte, "B", 20)
    pdf.set_text_color(25, 60, 120)
    pdf.multi_cell(0, 10, pdf.t("Criptomoedas × Ibovespa e Nasdaq"), new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(90)
    pdf.set_font(pdf.fonte, "", 10)
    pdf.multi_cell(0, 5.5, pdf.t(f"Período: {periodo} ({inicio:%d/%m/%Y} a {fim:%d/%m/%Y}) · valores em {moeda} · "
                               f"Gerado em {data_texto} · Plataforma de Automação Financeira"),
                   new_x="LMARGIN", new_y="NEXT")
    pdf.set_text_color(0)
    pdf.ln(4)

    pdf.titulo_secao("1. Resumo")
    pdf.tabela("Risco e retorno no período",
               ["Ativo", "Retorno", "Retorno a.a.", "Volatilidade", "Sharpe", "Queda máx.", "Beta Ibov."],
               [[l["Ativo"], pct(l["Retorno no Período (%)"]), pct(l["Retorno Anualizado (%)"]),
                 pct(l["Volatilidade Anual (%)"]), num(l["Sharpe"]), pct(l["Queda Máxima (%)"]),
                 "—" if pd.isna(l["Beta vs Ibovespa"]) else num(l["Beta vs Ibovespa"])]
                for _, l in tabela.iterrows()],
               larguras=(26, 24, 26, 26, 22, 26, 28),
               fonte_dados=f"Yahoo Finance; Sharpe com Rf de {pct(rf_pct)} a.a.; volatilidade = desvio dos retornos "
                           "diários × √252")
    pdf.paragrafo("Leitura:", 10.5)
    for frase in leitura_automatica(tabela, corr):
        pdf.paragrafo(f"• {frase}", 10)

    pdf.titulo_secao("2. Desempenho", espaco_mm=125)
    pdf.figura_com_legenda(
        grafico_base_100(base, moeda, log), "Desempenho em base 100",
        "Todos os ativos partem de 100 no primeiro dia com cotação de todos; 150 significa alta de 50% e 80, queda "
        f"de 20%. Valores em {moeda}: ativos cotados em outra moeda foram convertidos pelo câmbio do dia."
        + (" Escala logarítmica: variações percentuais iguais têm a mesma altura." if log else ""))
    pdf.figura_com_legenda(
        grafico_drawdown(mc.drawdowns(janela)), "Queda a partir do topo anterior",
        "Distância de cada ativo para a maior cotação já atingida dentro do período. Mede o tamanho e a duração "
        "das perdas que o investidor teria suportado.", altura_mm=85)

    pdf.titulo_secao("3. Risco × retorno", espaco_mm=125)
    pdf.figura_com_legenda(
        grafico_risco_retorno(tabela), "Risco × retorno anualizados",
        "Cada ponto é um ativo: à direita, mais volátil; acima, mais rentável no período. Ativos acima e à esquerda "
        "entregaram mais retorno por unidade de risco.")

    if corr is not None:
        pdf.titulo_secao("4. Correlação", espaco_mm=125)
        pdf.figura_com_legenda(
            grafico_correlacao(corr), "Correlação dos retornos diários",
            "Perto de 1 (laranja): os ativos sobem e caem juntos, pouca diversificação. Perto de 0 (cinza): "
            "movimentos independentes. Negativa (azul): tendem a andar em sentidos opostos.", altura_mm=95)

    if previsoes:
        secao_previsao(pdf, "5" if corr is not None else "4", previsoes, moeda)

    pdf.titulo_secao("Metodologia")
    pdf.paragrafo(
        "Cotações de fechamento do Yahoo Finance: BTC-USD, ETH-USD, SOL-USD, ^BVSP (Ibovespa), ^IXIC (Nasdaq "
        "Composite) e USDBRL=X (câmbio). Criptomoedas negociam todos os dias e as bolsas só em dias úteis: as séries "
        "foram alinhadas nos dias úteis com o último preço disponível, e o movimento do fim de semana entra na "
        "segunda-feira. Retorno anualizado composto pelo número de anos do período; beta = Cov(ativo, Ibovespa) / "
        "Var(Ibovespa) com retornos diários na moeda escolhida.", 9.5)
    if previsoes:
        pdf.paragrafo(
            "Previsão: modelos estimados com o histórico diário da criptomoeda (365 dias por ano) na moeda escolhida. "
            "Passeio aleatório (último preço; variância σ²·h), GBM (tendência = média dos log-retornos), GARCH(1,1) "
            "por máxima verossimilhança (volatilidade que reverte à média de longo prazo ω/(1−α−β)), AR(1) nos "
            "log-retornos por mínimos quadrados e suavização de Holt no log-preço. Bandas: quantis da lognormal. "
            "Backtest com origem móvel: em cada data, estimação só com a janela anterior e comparação com o preço "
            "realizado h dias depois; U de Theil = RMSE do modelo / RMSE do passeio aleatório.", 9.5)
    return bytes(pdf.output())
