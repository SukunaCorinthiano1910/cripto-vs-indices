# Criptomoedas × Índices

App em [Streamlit](https://streamlit.io) que compara Bitcoin, Ethereum e Solana com o Ibovespa e a Nasdaq e testa modelos de previsão.

## O que ele faz

- **Mesma moeda:** tudo em reais ou em dólares, pelo câmbio do dia.
- **Risco e retorno:** volatilidade, Sharpe, drawdown e correlação.
- **Previsão:** passeio aleatório, movimento browniano geométrico, GARCH(1,1), AR(1) e Holt, com bandas de 50% e 90%.
- **Backtest fora da amostra:** erro, U de Theil, teste de Diebold-Mariano e cobertura do intervalo.
- **Relatório em PDF.**

## Como rodar

Precisa de Python 3.9 ou mais novo.

```bash
git clone https://github.com/SukunaCorinthiano1910/cripto-vs-indices.git
cd cripto-vs-indices
python -m venv .venv
source .venv/bin/activate        # no Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

As cotações vêm do Yahoo Finance, então é preciso ter internet.

## Limitações

- Prever preço de cripto é muito difícil: compare sempre com o passeio aleatório, que o próprio app mostra.
- Os modelos supõem que o futuro se parece com o passado.
- É uma análise educacional, não uma recomendação de investimento.

## Estrutura

| Arquivo | Conteúdo |
|---|---|
| `app.py` | Ponto de entrada do Streamlit |
| `aba_cripto.py` | Tela de análise e relatório |
| `aba_previsao_cripto.py` | Tela de previsão |
| `modulo_cripto.py` | Preços, câmbio e métricas |
| `modulo_previsao_cripto.py` | Modelos e backtest |
| `relatorio_cripto.py` | Relatório em PDF |
| `relatorio_base.py` | Base dos PDFs |
| `formatacao.py` | Números no padrão brasileiro (R$ 1.234,56) |
| `test_*.py` | Testes (sem internet) |
| `pagina.py` | Evita a tradução automática do navegador, que deixa textos desatualizados na tela |

## Contribuindo

Ideias, correções e melhorias são bem-vindas. Bons pontos de partida:

- outras criptomoedas;
- outros modelos de volatilidade.

Para contribuir:

1. Faça um *fork* e crie um branch para a sua mudança.
2. Rode os testes: `python -m pytest -q`.
3. Abra um *pull request* explicando o que mudou e por quê.

## Licença

[MIT](LICENSE): use, modifique e distribua à vontade, mantendo o aviso de autoria.
