# Recuperação de Elos de Rastreabilidade entre Requisitos de Software e Código-Fonte Java com Grandes Modelos de Linguagem

Repositório oficial e pacote de replicação do Trabalho de Conclusão de Curso (TCC) desenvolvido no **Centro de Informática (CIn)** da **Universidade Federal de Pernambuco (UFPE)**.

| Campo | Descrição |
| :--- | :--- |
| **Título** | Recuperação de Elos de Rastreabilidade entre Requisitos de Software e Código-Fonte Java com Grandes Modelos de Linguagem |
| **Autor** | Lucas Luis de Souza |
| **Orientadora** | Profa. Dra. Jéssyka Vilela |
| **Instituição** | Centro de Informática (CIn) — Universidade Federal de Pernambuco (UFPE) |
| **Curso / Ano** | Bacharelado em Sistemas de Informação — 2026 |

---

## Visão Geral do Experimento

Este estudo avalia empiricamente a eficácia técnica e a viabilidade financeira de **Grandes Modelos de Linguagem (LLMs)** comerciais e abertos na **Recuperação de Elos de Rastreabilidade (Traceability Link Recovery — TLR)** entre especificações de requisitos e classes **Java** (`.java`) do *benchmark* público **iTrust**, em comparação pareada com métodos clássicos de Recuperação de Informação (RI).

* **Corpus iTrust:** 131 requisitos × 226 classes Java = **29.606 pares candidatos** (286 elos positivos; prevalência de 0,97%, proporção **1:102,5**).
* **Amostragem Estratificada:** 286 pares positivos (100%) + 572 negativos (`seed = 42`) = **858 pares** na proporção experimental controlada **1:2**.
* **Braço Neural (15 configurações):** 5 LLMs (`GPT-4o-mini`, `Claude 3.5 Sonnet`, `Gemini 3.6 Flash`, `DeepSeek-V3`, `Perplexity Sonar`) × 3 estratégias de *prompt* (*Zero-shot*, *Few-shot*, *Chain-of-Thought*) = **12.870 inferências**.
* **Braço Léxico (Baselines RI):** `TF-IDF` (cosseno), `Okapi BM25` e `LSI` (SVD, k = 100) calibrados com validação cruzada estratificada em 5 pastas (*5-fold CV*) na amostra 1:2 e avaliados integralmente nos 29.606 pares.
* **Rigor Estatístico:** Métricas `Precisão`, `Revocação`, `F1-Score`, `F2-Score` e `MCC`, Intervalos de Confiança de 95% via *Bootstrap* (10.000 reamostragens), Teste Exato de McNemar com ajuste de Holm-Bonferroni, *Odds Ratio*, *g* de Cohen e projeção matemática de sensibilidade até **1:102,5**.

---

## Questões de Pesquisa (RQs)

* **RQ1 (Desempenho dos LLMs e Engenharia de Prompt):** Qual o desempenho de cinco LLMs na recuperação de rastreabilidade entre requisitos e classes Java no iTrust, e qual o impacto de *Zero-shot*, *Few-shot* e *Chain-of-Thought* sobre Precisão, Revocação, F1-Score e MCC?
* **RQ2 (Comparação com RI Clássica e Desbalanceamento):** Como os LLMs se comparam a TF-IDF, BM25 e LSI na amostra controlada (1:2) e sob o desbalanceamento real do sistema completo (1:102,5)?
* **RQ3 (Análise de Erros e Fatores Arquiteturais):** Quais propriedades estruturais e léxicas dos artefatos (classes *Hub*, camada `DAO`/MVC, baixa similaridade lexical e subfluxos de exceção) estão associadas aos Falsos Positivos e Falsos Negativos?
* **RQ4 (Custo e Viabilidade Operacional):** Qual o custo financeiro via API e a relação custo-eficácia para emprego semiautomático (*Human-in-the-Loop*) em esteiras de engenharia de software?

---

## Principais Resultados

### Amostra Estratificada (1:2 — 858 pares)

| Modelo / Baseline | Estratégia / Protocolo | Precisão | Revocação | F1-Score | MCC | Custo / 1.000 Pares |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **GPT-4o-mini** | **Few-shot** | **92,31%** | **54,55%** | **68,57%** | **0,620** | **US\$ 0,28–0,30** |
| **Claude 3.5 Sonnet** | Few-shot | 96,33% | 36,71% | 53,16% | 0,510 | US\$ 6,96–7,34 |
| **Gemini 3.6 Flash** | Few-shot* | 98,95% | 32,87% | 49,34% | 0,491 | US\$ 0,00 (*Free Tier*) |
| **DeepSeek-V3** | Chain-of-Thought | 97,14% | 23,78% | 38,20% | 0,403 | US\$ 0,56 |
| **Perplexity Sonar** | Zero-shot | 93,15% | 23,78% | 37,88% | 0,387 | US\$ 5,03 |
| **LSI (SVD, k=100)** | Baseline RI (5-fold CV) | 74,70% | 65,03% | 69,53% | 0,561 | Local |
| **Okapi BM25** | Baseline RI (5-fold CV) | 63,42% | 75,17% | 68,80% | 0,516 | Local |
| **TF-IDF (cosseno)** | Baseline RI (5-fold CV) | 62,06% | 73,78% | 67,41% | 0,494 | Local |

<sub>*Gemini Few-shot teve 25 falhas parciais de API por limite de taxa (HTTP 429), contabilizadas conservadoramente como predições negativas.</sub>

### Comportamento sob Desbalanceamento Real (1:102,5 — 29.606 pares)

* Embora `LSI` e `GPT-4o-mini (Few-shot)` empatem estatisticamente em acertos globais na amostra 1:2 (McNemar p_Holm = 0,1700), o **MCC** já favorece o LLM (**0,620 vs. 0,561**) pelo baixo número de falsos positivos (13 vs. 63).
* Na matriz completa do iTrust (**1:102,5**), os métodos clássicos acumulam de **3.276 a 6.754 falsos positivos**, derrubando a Precisão para **3,28%–5,40%** (`MCC ≤ 0,165`). Já os LLMs projetam Precisão de **18,97% a 64,72%** e `MCC` entre **0,311 e 0,458**.
* Na inspeção qualitativa (RQ3), **80,8% dos falsos negativos** do modelo de referência concentraram-se em classes *Hub* altamente acopladas (ex.: `AuthDAO.java`, `EmailUtil.java`), onde a análise isolada de pares sem grafo de chamadas limita a revocação.

---

## Estrutura do Repositório

```text
tcc-tlr-llm/
├── data/
│   ├── raw/                             # Artefatos brutos do iTrust (não versionados no git)
│   └── processed/                       # Amostra estratificada e resultados consolidados
│       └── multimodel_prompt_results.csv
├── notebooks/
│   ├── 01_exploracao_dataset.ipynb      # Análise exploratória do corpus iTrust
│   └── 02_analise_erros.ipynb           # Estudo qualitativo dos FPs e FNs
├── results/
│   ├── analysis/                        # Tabelas CSV (métricas, MCC, McNemar, sensibilidade, custos)
│   ├── figures/                         # Gráficos gerados para a monografia
│   ├── analysis_stdout.txt              # Log da análise estatística completa
│   ├── dataset_stats.txt                # Estatísticas descritivas do benchmark
│   └── error_analysis_stdout.txt        # Log da análise qualitativa de erros
├── src/
│   ├── data_loader.py                   # Carregamento do iTrust e amostragem estratificada (1:2)
│   ├── prompt_templates.py              # Templates Zero-shot, Few-shot e Chain-of-Thought
│   ├── api_clients.py                   # Clientes API (OpenRouter e Google Gemini) com retry/backoff
│   ├── evaluate.py                      # Cálculo auxiliar de métricas de avaliação
│   ├── main.py                          # Orquestrador das 12.870 inferências e baselines RI
│   ├── analysis.py                      # Consolidação, Bootstrap IC 95%, McNemar, MCC, g de Cohen
│   ├── error_analysis.py                # Classificação estrutural e arquitetural dos erros
│   ├── visualize.py                     # Geração dos gráficos principais
│   └── visualize_extra.py               # Geração dos gráficos de sensibilidade e distribuição de erros
├── .env                                 # Chaves de API locais (não versionado)
├── .gitignore                           # Exclusões de versionamento
├── requirements.txt                     # Dependências Python do projeto
└── README.md                            # Documentação do pacote de replicação
```

---

## Configuração e Reprodutibilidade

### 1. Clonar e preparar o ambiente Python

```bash
git clone https://github.com/LucasLuis-Dev/tcc-tlr-llm.git
cd tcc-tlr-llm
python -m venv venv
source venv/bin/activate   # No Windows: .\venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configurar chaves de API (caso deseje reexecutar inferências)

Crie um arquivo `.env` na raiz com suas credenciais:

```env
GEMINI_API_KEY=sua_chave_gemini_aqui
OPENROUTER_API_KEY=sua_chave_openrouter_aqui
```

### 3. Executar as etapas do pipeline

```bash
# 1. Executar inferências via API e baselines clássicos (requer corpus iTrust em data/raw/)
python src/main.py

# 2. Calcular métricas (incl. MCC), IC 95% Bootstrap, McNemar, g de Cohen e sensibilidade
python src/analysis.py

# 3. Gerar análise arquitetural de Falsos Positivos e Falsos Negativos
python src/error_analysis.py

# 4. Gerar gráficos em results/figures/
python src/visualize.py
python src/visualize_extra.py
```

---

## Como Citar

```bibtex
@misc{souza2026tlrllm,
  author       = {Souza, Lucas Luis de},
  title        = {Recuperação de Elos de Rastreabilidade entre Requisitos de Software e Código-Fonte Java com Grandes Modelos de Linguagem},
  year         = {2026},
  howpublished = {Trabalho de Conclusão de Curso (Bacharelado em Sistemas de Informação), Centro de Informática (CIn), Universidade Federal de Pernambuco (UFPE)},
  url          = {https://github.com/LucasLuis-Dev/tcc-tlr-llm}
}
```
