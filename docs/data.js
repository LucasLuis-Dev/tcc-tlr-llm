/*
 * Dados oficiais do TCC (CIn/UFPE · 2026)
 * Extraídos diretamente de results/analysis/*.csv, results/dataset_stats.txt,
 * results/analysis_stdout.txt, results/error_analysis_stdout.txt e src/prompt_templates.py.
 */
(function () {
  function calcMcc(tp, fp, tn, fn) {
    var denom = Math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn));
    return denom > 0 ? (tp * tn - fp * fn) / denom : 0;
  }

  var llmMetricsRaw = [
    {
      model: "GPT-4o-mini",
      apiId: "openai/gpt-4o-mini",
      strategy: "Few-shot",
      vp: 156, fp: 13, vn: 559, fn: 130,
      precision: 0.9230769230769231,
      recall: 0.5454545454545454,
      f1: 0.6857142857142857,
      f2: 0.594059405940594,
      f1CiInf: 0.6344820341929875,
      f1CiSup: 0.732335555086407,
      precCiInf: 0.88,
      precCiSup: 0.9612903225806452,
      revCiInf: 0.4878027385537013,
      revCiSup: 0.6027397260273972,
      tpr: 0.5454545454545454,
      fpr: 0.022727272727272728,
      apiErrors: 0,
      costPer1k: 0.27972027972027974,
      isReference: true,
      mcnemarNote: "Configuração de referência (melhor equilíbrio F1/MCC/custo)"
    },
    {
      model: "GPT-4o-mini",
      apiId: "openai/gpt-4o-mini",
      strategy: "CoT",
      vp: 152, fp: 20, vn: 552, fn: 134,
      precision: 0.8837209302325582,
      recall: 0.5314685314685315,
      f1: 0.6637554585152838,
      f2: 0.5775075987841946,
      f1CiInf: 0.6116494018723994,
      f1CiSup: 0.7110187110187111,
      precCiInf: 0.8333333333333334,
      precCiSup: 0.9298273550117331,
      revCiInf: 0.4721308428301542,
      revCiSup: 0.5880398671096345,
      tpr: 0.5314685314685315,
      fpr: 0.03496503496503497,
      apiErrors: 0,
      costPer1k: 0.27972027972027974,
      mcnemarNote: "p_Holm = 0,2604 vs. ref (sem diferença significativa)"
    },
    {
      model: "GPT-4o-mini",
      apiId: "openai/gpt-4o-mini",
      strategy: "Zero-shot",
      vp: 132, fp: 14, vn: 558, fn: 154,
      precision: 0.9041095890410958,
      recall: 0.46153846153846156,
      f1: 0.6111111111111112,
      f2: 0.5116279069767442,
      f1CiInf: 0.5549731028134169,
      f1CiSup: 0.6621629179515085,
      precCiInf: 0.8541666666666666,
      precCiSup: 0.9503105590062112,
      revCiInf: 0.40344827586206894,
      revCiSup: 0.5177336626139817,
      tpr: 0.46153846153846156,
      fpr: 0.024475524475524476,
      apiErrors: 0,
      costPer1k: 0.27972027972027974,
      mcnemarNote: "p_Holm = 0,0024 vs. ref (significativo)"
    },
    {
      model: "Claude Sonnet 4",
      apiId: "anthropic/claude-3.5-sonnet",
      strategy: "Few-shot",
      vp: 105, fp: 4, vn: 568, fn: 181,
      precision: 0.963302752293578,
      recall: 0.36713286713286714,
      f1: 0.5316455696202531,
      f2: 0.41899441340782123,
      f1CiInf: 0.46965699208443273,
      f1CiSup: 0.5887856152079496,
      precCiInf: 0.9238095238095239,
      precCiSup: 0.9916666666666667,
      revCiInf: 0.3110367892976589,
      revCiSup: 0.4229390681003584,
      tpr: 0.36713286713286714,
      fpr: 0.006993006993006993,
      apiErrors: 0,
      costPer1k: 6.958041958041958,
      mcnemarNote: "p_Holm = 0,0001 vs. ref (significativo)"
    },
    {
      model: "Claude Sonnet 4",
      apiId: "anthropic/claude-3.5-sonnet",
      strategy: "Zero-shot",
      vp: 66, fp: 4, vn: 568, fn: 220,
      precision: 0.9428571428571428,
      recall: 0.23076923076923078,
      f1: 0.3707865168539326,
      f2: 0.27182866556836904,
      f1CiInf: 0.30508226054972915,
      f1CiSup: 0.4336107884888372,
      precCiInf: 0.8813559322033898,
      precCiSup: 0.9871794871794872,
      revCiInf: 0.18214285714285713,
      revCiSup: 0.2806465761177136,
      tpr: 0.23076923076923078,
      fpr: 0.006993006993006993,
      apiErrors: 0,
      costPer1k: 6.958041958041958,
      mcnemarNote: "p_Holm < 0,0001 vs. ref (significativo)"
    },
    {
      model: "Claude Sonnet 4",
      apiId: "anthropic/claude-3.5-sonnet",
      strategy: "CoT",
      vp: 44, fp: 2, vn: 570, fn: 242,
      precision: 0.9565217391304348,
      recall: 0.15384615384615385,
      f1: 0.26506024096385544,
      f2: 0.18487394957983194,
      f1CiInf: 0.2006269592476489,
      f1CiSup: 0.32653061224489793,
      precCiInf: 0.8888888888888888,
      precCiSup: 1.0,
      revCiInf: 0.11228070175438597,
      revCiSup: 0.19666666666666666,
      tpr: 0.15384615384615385,
      fpr: 0.0034965034965034965,
      apiErrors: 184,
      costPer1k: 6.958041958041958,
      mcnemarNote: "p_Holm < 0,0001 vs. ref (184 falhas de API tratadas como 0)"
    },
    {
      model: "Gemini Flash",
      apiId: "gemini-3.6-flash",
      strategy: "Few-shot",
      vp: 94, fp: 1, vn: 571, fn: 192,
      precision: 0.9894736842105263,
      recall: 0.32867132867132864,
      f1: 0.49343832020997375,
      f2: 0.37933817594834546,
      f1CiInf: 0.4293785310734463,
      f1CiSup: 0.5522388059701493,
      precCiInf: 0.9655172413793104,
      precCiSup: 1.0,
      revCiInf: 0.27407275603005143,
      revCiSup: 0.38267148014440433,
      tpr: 0.32867132867132864,
      fpr: 0.0017482517482517483,
      apiErrors: 25,
      costPer1k: 0.0,
      mcnemarNote: "p_Holm < 0,0001 vs. ref (25 falhas HTTP 429; Free Tier)"
    },
    {
      model: "Gemini Flash",
      apiId: "gemini-3.6-flash",
      strategy: "Zero-shot",
      vp: 58, fp: 1, vn: 571, fn: 228,
      precision: 0.9830508474576272,
      recall: 0.20279720279720279,
      f1: 0.336231884057971,
      f2: 0.24106400665004157,
      f1CiInf: 0.27167630057803466,
      f1CiSup: 0.3977280685001273,
      precCiInf: 0.9433962264150944,
      precCiSup: 1.0,
      revCiInf: 0.15789473684210525,
      revCiSup: 0.24912280701754386,
      tpr: 0.20279720279720279,
      fpr: 0.0017482517482517483,
      apiErrors: 0,
      costPer1k: 0.0,
      mcnemarNote: "p_Holm < 0,0001 vs. ref (Free Tier)"
    },
    {
      model: "Gemini Flash",
      apiId: "gemini-3.6-flash",
      strategy: "CoT",
      vp: 41, fp: 3, vn: 569, fn: 245,
      precision: 0.9318181818181818,
      recall: 0.14335664335664336,
      f1: 0.24848484848484848,
      f2: 0.17255892255892255,
      f1CiInf: 0.18452380952380953,
      f1CiSup: 0.3076923076923077,
      precCiInf: 0.8484848484848485,
      precCiSup: 1.0,
      revCiInf: 0.1026468840210562,
      revCiSup: 0.18367527222903293,
      tpr: 0.14335664335664336,
      fpr: 0.005244755244755245,
      apiErrors: 0,
      costPer1k: 0.0,
      mcnemarNote: "p_Holm < 0,0001 vs. ref (Free Tier)"
    },
    {
      model: "DeepSeek V3",
      apiId: "deepseek/deepseek-chat",
      strategy: "CoT",
      vp: 68, fp: 2, vn: 570, fn: 218,
      precision: 0.9714285714285714,
      recall: 0.23776223776223776,
      f1: 0.38202247191011235,
      f2: 0.2800658978583196,
      f1CiInf: 0.3171501302391665,
      f1CiSup: 0.4437869822485207,
      precCiInf: 0.9253731343283582,
      precCiSup: 1.0,
      revCiInf: 0.1895424836601307,
      revCiSup: 0.2862453531598513,
      tpr: 0.23776223776223776,
      fpr: 0.0034965034965034965,
      apiErrors: 0,
      costPer1k: 0.5633255633255633,
      mcnemarNote: "p_Holm < 0,0001 vs. ref (significativo)"
    },
    {
      model: "DeepSeek V3",
      apiId: "deepseek/deepseek-chat",
      strategy: "Few-shot",
      vp: 67, fp: 1, vn: 571, fn: 219,
      precision: 0.9852941176470589,
      recall: 0.23426573426573427,
      f1: 0.3785310734463277,
      f2: 0.2764026402640264,
      f1CiInf: 0.3117609565072488,
      f1CiSup: 0.44148936170212766,
      precCiInf: 0.9516129032258065,
      precCiSup: 1.0,
      revCiInf: 0.18531144781144782,
      revCiSup: 0.2842809364548495,
      tpr: 0.23426573426573427,
      fpr: 0.0017482517482517483,
      apiErrors: 0,
      costPer1k: 0.5633255633255633,
      mcnemarNote: "p_Holm < 0,0001 vs. ref (significativo)"
    },
    {
      model: "DeepSeek V3",
      apiId: "deepseek/deepseek-chat",
      strategy: "Zero-shot",
      vp: 26, fp: 0, vn: 572, fn: 260,
      precision: 1.0,
      recall: 0.09090909090909091,
      f1: 0.16666666666666666,
      f2: 0.1111111111111111,
      f1CiInf: 0.1111111111111111,
      f1CiSup: 0.22424384027187763,
      precCiInf: 1.0,
      precCiSup: 1.0,
      revCiInf: 0.058823529411764705,
      revCiSup: 0.12628076163104004,
      tpr: 0.09090909090909091,
      fpr: 0.0,
      apiErrors: 0,
      costPer1k: 0.5633255633255633,
      mcnemarNote: "p_Holm < 0,0001 vs. ref (0 FPs, mas 9,1% revocação)"
    },
    {
      model: "Perplexity Sonar",
      apiId: "perplexity/llama-3.1-sonar-large-128k-chat",
      strategy: "Zero-shot",
      vp: 68, fp: 5, vn: 567, fn: 218,
      precision: 0.9315068493150684,
      recall: 0.23776223776223776,
      f1: 0.3788300835654596,
      f2: 0.27937551355792933,
      f1CiInf: 0.31442930780559647,
      f1CiSup: 0.44148936170212766,
      precCiInf: 0.868421052631579,
      precCiSup: 0.9855124223602484,
      revCiInf: 0.1903114186851211,
      revCiSup: 0.2881944444444444,
      tpr: 0.23776223776223776,
      fpr: 0.008741258741258742,
      apiErrors: 0,
      costPer1k: 5.027195027195027,
      mcnemarNote: "p_Holm < 0,0001 vs. ref (significativo)"
    },
    {
      model: "Perplexity Sonar",
      apiId: "perplexity/llama-3.1-sonar-large-128k-chat",
      strategy: "CoT",
      vp: 52, fp: 2, vn: 570, fn: 234,
      precision: 0.9629629629629629,
      recall: 0.18181818181818182,
      f1: 0.3058823529411765,
      f2: 0.21702838063439064,
      f1CiInf: 0.23952095808383234,
      f1CiSup: 0.3678820531799805,
      precCiInf: 0.9047619047619048,
      precCiSup: 1.0,
      revCiInf: 0.1370357686453577,
      revCiSup: 0.2271062271062271,
      tpr: 0.18181818181818182,
      fpr: 0.0034965034965034965,
      apiErrors: 0,
      costPer1k: 5.027195027195027,
      mcnemarNote: "p_Holm < 0,0001 vs. ref (significativo)"
    },
    {
      model: "Perplexity Sonar",
      apiId: "perplexity/llama-3.1-sonar-large-128k-chat",
      strategy: "Few-shot",
      vp: 41, fp: 8, vn: 564, fn: 245,
      precision: 0.8367346938775511,
      recall: 0.14335664335664336,
      f1: 0.24477611940298508,
      f2: 0.17183570829840739,
      f1CiInf: 0.18181818181818182,
      f1CiSup: 0.30395258358662613,
      precCiInf: 0.723404255319149,
      precCiSup: 0.9333333333333333,
      revCiInf: 0.1033210332103321,
      revCiSup: 0.18439716312056736,
      tpr: 0.14335664335664336,
      fpr: 0.013986013986013986,
      apiErrors: 622,
      costPer1k: 5.027195027195027,
      mcnemarNote: "p_Holm < 0,0001 vs. ref (622 erros de API no Few-shot)"
    }
  ];

  var baselineRaw = [
    {
      model: "LSI (SVD, k=100)",
      apiId: "baseline-lsi",
      strategy: "Baseline RI",
      vp: 186, fp: 63, vn: 509, fn: 100,
      precision: 0.7469879518072289,
      recall: 0.6503496503496503,
      f1: 0.6953271028037383,
      f2: 0.6676238334529792,
      f1CiInf: 0.6491935483870968,
      f1CiSup: 0.738677527701918,
      tpr: 186 / 286,
      fpr: 63 / 572,
      apiErrors: 0,
      costPer1k: 0.0,
      fullMatrixVp: 187,
      fullMatrixFp: 3276,
      fullMatrixPrecision: 0.05399942246606988,
      fullMatrixF1: 0.09975993598292879,
      mcnemarNote: "Empate estatístico com GPT-4o-mini Few-shot em 1:2 (p_Holm = 0,1700), mas MCC menor (0,561 vs. 0,620)"
    },
    {
      model: "Okapi BM25",
      apiId: "baseline-bm25",
      strategy: "Baseline RI",
      vp: 215, fp: 124, vn: 448, fn: 71,
      precision: 0.6342182890855457,
      recall: 0.7517482517482518,
      f1: 0.688,
      f2: 0.724881995954147,
      f1CiInf: 0.6442941141533527,
      f1CiSup: 0.728341113814189,
      tpr: 215 / 286,
      fpr: 124 / 572,
      apiErrors: 0,
      costPer1k: 0.0,
      fullMatrixVp: 229,
      fullMatrixFp: 6754,
      fullMatrixPrecision: 0.032793928111127024,
      fullMatrixF1: 0.06300729123675884,
      mcnemarNote: "p_Holm = 0,0015 vs. ref em 1:2; explode para 6.754 FPs na matriz 1:102,5"
    },
    {
      model: "TF-IDF (cosseno)",
      apiId: "baseline-tfidf",
      strategy: "Baseline RI",
      vp: 211, fp: 129, vn: 443, fn: 75,
      precision: 0.6205882352941177,
      recall: 0.7377622377622378,
      f1: 0.6741214057507987,
      f2: 0.7109164420485176,
      f1CiInf: 0.6303226299877631,
      f1CiSup: 0.7151702786377709,
      tpr: 211 / 286,
      fpr: 129 / 572,
      apiErrors: 0,
      costPer1k: 0.0,
      fullMatrixVp: 205,
      fullMatrixFp: 4795,
      fullMatrixPrecision: 0.041,
      fullMatrixF1: 0.07756337495270525,
      mcnemarNote: "p_Holm = 0,0001 vs. ref em 1:2; acumula 4.795 FPs na matriz 1:102,5"
    }
  ];

  var allMetrics = llmMetricsRaw.concat(baselineRaw).map(function (row) {
    row.mcc = calcMcc(row.vp, row.fp, row.vn, row.fn);
    return row;
  });

  window.TCC_DATA = {
    meta: {
      title: "Recuperação de Elos de Rastreabilidade entre Requisitos de Software e Código-Fonte Java com Grandes Modelos de Linguagem",
      shortTitle: "TLR entre Requisitos e Código Java com LLMs",
      author: "Lucas Luis de Souza",
      advisor: "Profa. Dra. Jéssyka Vilela",
      institution: "Centro de Informática (CIn) · Universidade Federal de Pernambuco (UFPE)",
      courseYear: "Bacharelado em Sistemas de Informação · 2026",
      repoUrl: "https://github.com/LucasLuis-Dev/tcc-tlr-llm",
      corpus: {
        reqs: 131,
        classes: 226,
        totalPairs: 29606,
        positives: 286,
        negativesFull: 29320,
        prevalencePct: 0.966,
        fullRatio: 102.5,
        sampleSize: 858,
        sampleNegatives: 572,
        totalInferences: 12870
      }
    },
    metrics: allMetrics,
    costs: [
      {
        model: "GPT-4o-mini",
        requests: 2574,
        estInputTokens: 3835715,
        billedUsd: 0.72,
        costPerReq: 0.0002797202797202797,
        costPer1k: 0.27972027972027974,
        apiErrors: 0,
        bestStrategy: "Few-shot",
        bestF1: 0.6857142857142857,
        f1PerUsd: 0.9523809523809524,
        note: "Melhor custo-benefício: 0 erros e F1 = 68,57% por US$ 0,72 no experimento."
      },
      {
        model: "Gemini Flash",
        requests: 2574,
        estInputTokens: 3835715,
        billedUsd: 0.0,
        costPerReq: 0.0,
        costPer1k: 0.0,
        apiErrors: 25,
        bestStrategy: "Few-shot",
        bestF1: 0.49343832020997375,
        f1PerUsd: null,
        note: "Free Tier (US$ 0,00), com 25 falhas HTTP 429 no Few-shot e maior precisão (98,95%)."
      },
      {
        model: "DeepSeek V3",
        requests: 2574,
        estInputTokens: 3835715,
        billedUsd: 1.45,
        costPerReq: 0.0005633255633255633,
        costPer1k: 0.5633255633255633,
        apiErrors: 0,
        bestStrategy: "CoT",
        bestF1: 0.38202247191011235,
        f1PerUsd: 0.26346377373111196,
        note: "Conservador: alta precisão (97,1%–100%), baixa revocação (9,1%–23,8%)."
      },
      {
        model: "Claude Sonnet 4",
        requests: 2574,
        estInputTokens: 3835715,
        billedUsd: 17.91,
        costPerReq: 0.006958041958041958,
        costPer1k: 6.958041958041958,
        apiErrors: 184,
        bestStrategy: "Few-shot",
        bestF1: 0.5316455696202531,
        f1PerUsd: 0.02968428641095774,
        note: "2º melhor F1 neural (53,16%), porém ~25× mais caro que o GPT-4o-mini."
      },
      {
        model: "Perplexity Sonar",
        requests: 2574,
        estInputTokens: 3835715,
        billedUsd: 12.94,
        costPerReq: 0.005027195027195027,
        costPer1k: 5.027195027195027,
        apiErrors: 622,
        bestStrategy: "Zero-shot",
        bestF1: 0.3788300835654596,
        f1PerUsd: 0.02927589517507416,
        note: "Sofreu 622 erros de API na estratégia Few-shot."
      }
    ],
    pipelineStages: [
      {
        id: "corpus",
        step: "01",
        title: "Corpus iTrust",
        subtitle: "131 requisitos × 226 classes",
        metrics: ["29.606 pares candidatos", "286 elos positivos (0,97%)", "Proporção real 1:102,5"],
        description: "131 casos de uso (UC, S, E) × 226 classes Java MVC/DAO. Apenas 0,97% dos 29.606 pares são elos positivos.",
        highlight: "Mediana de tamanho: 255 caracteres por requisito e 72,5 linhas por classe Java."
      },
      {
        id: "sampling",
        step: "02",
        title: "Amostragem 1:2",
        subtitle: "858 pares estratificados",
        metrics: ["286 positivos (100%)", "572 negativos (seed = 42)", "100% dos elos reais preservados"],
        description: "Seed fixa (42) preserva 100% dos 286 elos positivos + 572 negativos sorteados, evitando ~444 mil chamadas na matriz cheia.",
        highlight: "Entrada total estimada: ~1,22M a 1,36M de tokens por modelo e estratégia."
      },
      {
        id: "arms",
        step: "03",
        title: "Braço Neural vs. Léxico",
        subtitle: "15 configs LLM vs. 3 baselines RI",
        metrics: ["5 LLMs × 3 prompts = 12.870 inferências", "TF-IDF, Okapi BM25 e LSI (k=100)", "5-fold CV estratificada nos baselines"],
        description: "5 LLMs × 3 estratégias de prompt (858 pares cada) comparados a TF-IDF, BM25 e LSI calibrados via 5-fold CV e testados nos 29.606 pares.",
        highlight: "Falhas transitórias de API (ex.: HTTP 429) foram tratadas conservadoramente como predição negativa (0)."
      },
      {
        id: "stats",
        step: "04",
        title: "Rigor Estatístico & RQ3",
        subtitle: "Inferência, projeção e erros",
        metrics: ["Bootstrap IC 95% (10.000×)", "McNemar exato + Holm-Bonferroni", "Projeção matemática até 1:102,5"],
        description: "McNemar exato + Holm-Bonferroni, IC 95% (Bootstrap 10.000×), projeção matemática até 1:102,5 e inspeção arquitetural de erros.",
        highlight: "União (OR) das 15 configurações atinge 71,3% de revocação (204/286), mas 82 elos nunca foram encontrados."
      }
    ],
    prompts: [
      {
        id: "Zero-shot",
        label: "Zero-shot",
        tokensAvg: "1.427 tokens/par",
        gptF1: "61,11%",
        gptPrec: "90,41%",
        gptRec: "46,15%",
        summary: "Instrução direta definindo o papel de engenheiro de software sênior no sistema médico iTrust e pedindo apenas SIM ou NÃO.",
        template: `Você é um engenheiro de software sênior responsável por manter a matriz de rastreabilidade de um sistema médico (iTrust).
Sua tarefa é identificar se existe um elo de rastreabilidade (Traceability Link) entre um Requisito de Software e uma Classe Java (Código-Fonte).

Existe uma ligação direta e semântica entre eles? A classe Java apresentada implementa, valida ou apoia diretamente o requisito apresentado?

[Requisito]:
{req_text}

[Código da Classe Java]:
{test_text}

Responda APENAS com a palavra SIM ou NÃO.`
      },
      {
        id: "Few-shot",
        label: "Few-shot (Vencedor)",
        tokensAvg: "1.582 tokens/par",
        gptF1: "68,57%",
        gptPrec: "92,31%",
        gptRec: "54,55%",
        summary: "Injeta 1 exemplo positivo (PatientDAO) e 1 negativo (AuthDAO) do domínio médico para calibrar o critério de ligação direta.",
        template: `Você é um engenheiro de software sênior responsável por manter a matriz de rastreabilidade de um sistema médico (iTrust).
Sua tarefa é identificar se existe um elo de rastreabilidade (Traceability Link) entre um Requisito de Software e uma Classe Java (Código-Fonte).
Abaixo estão dois exemplos de como você deve classificar, seguidos pelo caso real que você deve avaliar.

=== EXEMPLO 1 (COM LIGAÇÃO) ===
[Requisito]: O sistema deve permitir que o administrador registre um novo paciente com dados básicos.
[Código da Classe Java]: public class PatientDAO { public long addEmptyPatient() throws DBException { ... } }
Resposta: SIM

=== EXEMPLO 2 (SEM LIGAÇÃO) ===
[Requisito]: O sistema deve exibir o histórico de prescrições do paciente na tela principal.
[Código da Classe Java]: public class AuthDAO { public boolean authenticate(long mid, String password) { ... } }
Resposta: NÃO

=== CASO REAL A AVALIAR ===
Existe uma ligação direta e semântica entre o requisito e a classe Java abaixo? A classe implementa, valida ou apoia diretamente este requisito?

[Requisito]:
{req_text}

[Código da Classe Java]:
{test_text}

Responda APENAS com a palavra SIM ou NÃO.`
      },
      {
        id: "CoT",
        label: "Chain-of-Thought (CoT)",
        tokensAvg: "1.461 tokens/par",
        gptF1: "66,38%",
        gptPrec: "88,37%",
        gptRec: "53,15%",
        summary: "Instrui 3 passos de raciocínio antes da resposta final. Elevou DeepSeek V3 (melhor F1 do modelo), mas derrubou Claude Sonnet 4 e Gemini Flash.",
        template: `Você é um engenheiro de software sênior responsável por manter a matriz de rastreabilidade de um sistema médico (iTrust).
Avalie se há ligação de rastreabilidade (Traceability Link) entre o Requisito e a Classe Java (Código-Fonte) abaixo.

Passo 1: Analise os conceitos-chave e a funcionalidade esperada no requisito.
Passo 2: Analise o objetivo, os métodos e os atributos do código-fonte da classe Java.
Passo 3: Conclua se há implementação, validação ou apoio direto entre a classe Java e o requisito.

[Requisito]:
{req_text}

[Código da Classe Java]:
{test_text}

Explique brevemente o raciocínio e, na última linha, responda APENAS com a palavra SIM ou NÃO.`
      }
    ],
    errorAnalysis: {
      fnFactors: [
        { label: "Classe compartilhada / Hub (ligada a 5+ requisitos)", count: 105, total: 130, pct: 80.8 },
        { label: "Implementação distribuída (requisito com 3+ classes)", count: 89, total: 130, pct: 68.5 },
        { label: "Baixa similaridade lexical (1º quartil TF-IDF ≤ 0,047)", count: 64, total: 130, pct: 49.2 },
        { label: "Código extenso (4º quartil ≥ 13.790 chars)", count: 43, total: 130, pct: 33.1 },
        { label: "Classe de apoio (Bean/Loader/Validator/Exception/Outras)", count: 20, total: 130, pct: 15.4 }
      ],
      classTypeRecall: [
        { label: "Fator de risco (RiskFactor)", recall: 100.0, found: 3, total: 3 },
        { label: "Camada Action (Controladores MVC)", recall: 67.0, found: 73, total: 109 },
        { label: "Camada DAO (Persistência MySQL)", recall: 49.3, found: 72, total: 146 },
        { label: "Camada Validator (Validação)", recall: 46.2, found: 6, total: 13 },
        { label: "Outras (ex.: EmailUtil.java)", recall: 13.3, found: 2, total: 15 }
      ],
      tfidfQuartiles: [
        { label: "Q1: Menor sobreposição lexical (mediana 0,023)", recall: 11.1, n: 72 },
        { label: "Q2: Baixa-média sobreposição (mediana 0,076)", recall: 38.0, n: 71 },
        { label: "Q3: Média-alta sobreposição (mediana 0,152)", recall: 78.9, n: 71 },
        { label: "Q4: Maior sobreposição lexical (mediana 0,269)", recall: 90.3, n: 72 }
      ],
      reqTypes: [
        { label: "UC: Fluxo Principal", recall: 73.9, n: 23 },
        { label: "S: Subfluxos Alternativos", recall: 59.8, n: 214 },
        { label: "E: Subfluxos de Exceção", recall: 22.4, n: 49 }
      ],
      topHubs: [
        { name: "AuthDAO.java", totalLinks: 32, refFn: 28 },
        { name: "PatientDAO.java", totalLinks: 24, refFn: 13 },
        { name: "GetUserNameAction.java", totalLinks: 21, refFn: 21 },
        { name: "EmailUtil.java", totalLinks: 13, refFn: 13 },
        { name: "PersonnelDAO.java", totalLinks: 12, refFn: 11 }
      ],
      topFps: [
        { req: "UC10S1.txt", cls: "HealthRecordFormValidator.java", configs: 8, models: "Claude Sonnet 4, GPT-4o-mini, Gemini Flash", reason: "Vocabulário clínico compartilhado (health record / form), mas o requisito pertence a outra classe." },
        { req: "UC5S2.txt", cls: "ChronicDiseaseRiskAction.java", configs: 8, models: "Claude Sonnet 4, GPT-4o-mini, Gemini Flash, Perplexity Sonar", reason: "Importa TransactionDAO e TransactionType, simulando o requisito transversal de log de auditoria." },
        { req: "UC5S2.txt", cls: "UpdateICDCodeListAction.java", configs: 7, models: "Claude Sonnet 4, DeepSeek V3, GPT-4o-mini", reason: "Também registra TransactionType ao atualizar códigos ICD, confundindo ação local com requisito de auditoria." },
        { req: "UC1E1.txt", cls: "RemoteMonitoringDataBeanValidator.java", configs: 6, models: "Claude Sonnet 4, DeepSeek V3, GPT-4o-mini, Gemini Flash", reason: "Validador genérico de formato de dados confundido com o fluxo de erro específico de UC1." }
      ]
    },
    challengeCases: [
      {
        id: "uc10e1",
        tabLabel: "Caso 1 · Classe Hub + Exceção",
        reqId: "UC10E1.txt",
        classId: "GetUserNameAction.java",
        badge: "Subfluxo de Exceção (E) · Classe Hub (21 elos)",
        groundTruth: true,
        tfidf: 0.021,
        jaccard: 0.024,
        reqLinks: 2,
        clsLinks: 21,
        reqText: "The health care professional types an invalid medical identification number and is prompted to try again.",
        codeLabel: "Código-fonte completo (GetUserNameAction.java · 983 chars)",
        codeSnippet: `package edu.ncsu.csc.itrust.action;

import edu.ncsu.csc.itrust.dao.DAOFactory;
import edu.ncsu.csc.itrust.exception.iTrustException;

/**
 * Handles Getting the person's name associated with a certain mid Used by getUser.jsp
 * @author laurenhayward
 */
public class GetUserNameAction {
	private DAOFactory factory;

	public GetUserNameAction(DAOFactory factory) {
		this.factory = factory;
	}

	/**
	 * Returns the person's name that matches the inputMID param
	 * @throws iTrustException
	 */
	public String getUserName(String inputMID) throws iTrustException {
		try {
			long mid = Long.valueOf(inputMID);
			return factory.getAuthDAO().getUserName(mid);
		} catch (NumberFormatException e) {
			throw new iTrustException("MID not in correct form");
		}
	}
}`,
        refPrediction: false,
        refOutcome: "Falso Negativo (FN) no GPT-4o-mini Few-shot",
        classicNote: "TF-IDF = 0,021 (1º quartil de similaridade lexical: 'medical identification number' vs. 'MID').",
        explanation: "Elo verdadeiro! A classe valida inputMID e lança iTrustException, mas é um Hub (21 elos) com baixa sobreposição lexical ('medical identification number' vs. 'MID'), gerando 21 FNs na referência."
      },
      {
        id: "uc10s1",
        tabLabel: "Caso 2 · Armadilha Semântica",
        reqId: "UC10S1.txt",
        classId: "HealthRecordFormValidator.java",
        badge: "Falso Positivo Recorrente (8/15 configs)",
        groundTruth: false,
        tfidf: 0.171,
        jaccard: 0.080,
        reqLinks: 7,
        clsLinks: 0,
        reqText: "The health care personnel enters a MID [E1] of a patient and confirms their selection [E2]. The health care personnel may enter/edit personal health information including editing historical values from Data Format 6.4.1, 6.4.2, 6.4.3, and 6.4.4, immunizations, and office visit information (date, diagnoses, medication, name of attending physician but not notes, laboratory procedures), family history (the MIDs of the patient's mother and father), and Body Mass Index (BMI) [S3].",
        codeLabel: "Cabeçalho e Javadoc reais (HealthRecordFormValidator.java · 1.732 chars)",
        codeSnippet: `package edu.ncsu.csc.itrust.validate;

import edu.ncsu.csc.itrust.action.EditHealthHistoryAction;
import edu.ncsu.csc.itrust.beans.forms.HealthRecordForm;
import edu.ncsu.csc.itrust.exception.ErrorList;
import edu.ncsu.csc.itrust.exception.FormValidationException;

/**
 * Validator used in adding health information on Basic Health History, {@link EditHealthHistoryAction}
 *
 * @author Andy
 */
public class HealthRecordFormValidator extends BeanValidator<HealthRecordForm> {
	// Valida formulário de Basic Health History (camada Validator: 0 elos no ground truth)
}`,
        refPrediction: true,
        refOutcome: "Falso Positivo (FP) em 8 de 15 combinações (Claude, GPT-4o-mini, Gemini)",
        classicNote: "TF-IDF = 0,171 (acima da mediana do 3º quartil: alta sobreposição de termos clínicos).",
        explanation: "Sem elo! FP mais recorrente (8/15 configs). A classe tem 0 elos reais, mas termos como 'health information' e 'Health History' enganam métodos léxicos e LLMs."
      },
      {
        id: "uc5s2",
        tabLabel: "Caso 3 · Requisito Transversal",
        reqId: "UC5S2.txt",
        classId: "ChronicDiseaseRiskAction.java",
        badge: "Falso Positivo de Auditoria (8/15 configs)",
        groundTruth: false,
        tfidf: 0.134,
        jaccard: 0.099,
        reqLinks: 1,
        clsLinks: 1,
        reqText: "For creating, viewing, modifying, or deleting information, the following information is recorded: the MID of the logged in user, any appropriate secondary MID of the user whose information is being accessed, a transaction type corresponding to the given action, and the current timestamp.",
        codeLabel: "Imports reais da classe (ChronicDiseaseRiskAction.java · 2.776 chars)",
        codeSnippet: `package edu.ncsu.csc.itrust.action;

import java.util.List;
import edu.ncsu.csc.itrust.action.base.PatientBaseAction;
import edu.ncsu.csc.itrust.dao.DAOFactory;
import edu.ncsu.csc.itrust.dao.mysql.AuthDAO;
import edu.ncsu.csc.itrust.dao.mysql.TransactionDAO;
import edu.ncsu.csc.itrust.enums.TransactionType;
import edu.ncsu.csc.itrust.exception.DBException;
import edu.ncsu.csc.itrust.exception.NoHealthRecordsException;
import edu.ncsu.csc.itrust.exception.iTrustException;`,
        refPrediction: true,
        refOutcome: "Falso Positivo (FP) em 8 de 15 combinações (4 famílias de LLMs)",
        classicNote: "TF-IDF = 0,134 e Jaccard = 0,099 (termos TransactionDAO / TransactionType).",
        explanation: "Sem elo! UC5S2 especifica o log transversal de auditoria. Como ChronicDiseaseRiskAction apenas importa TransactionDAO/TransactionType como cliente, 8/15 configs confundiram uso com implementação."
      },
      {
        id: "uc19s1",
        tabLabel: "Caso 4 · Acerto Semântico (TP)",
        reqId: "UC19S1.txt",
        classId: "ViewPrescriptionRecordsAction.java",
        badge: "Camada Action · Elo Direto (Verdadeiro Positivo)",
        groundTruth: true,
        tfidf: null,
        jaccard: null,
        reqLinks: 3,
        clsLinks: null,
        reqText: "The user (patient or personal health representative) can choose to view a list of (1) their own prescriptions or (2) the prescriptions for whom the user is a person health representative by choosing one patient from a a list of these patients. A prescription list is then displayed [S3], sorted by start date (the later date is ranked earlier).",
        codeLabel: "Metadados do par no gabarito iTrust (results/dataset_stats.txt)",
        codeSnippet: `// Artefato Java: edu.ncsu.csc.itrust.action.ViewPrescriptionRecordsAction
// Camada arquitetural: Action (controlador de caso de uso)
//
// Elos verdadeiros do requisito UC19S1.txt no gabarito (3 classes):
//   1. ViewPrescriptionRecordsAction.java  -> Encontrado (TP na referência)
//   2. PatientDAO.java                     -> Encontrado (TP na referência)
//   3. EmailUtil.java (13 elos globais)    -> Perdido (FN na referência)`,
        refPrediction: true,
        refOutcome: "Verdadeiro Positivo (TP) no GPT-4o-mini Few-shot",
        classicNote: "Camada Action teve 67,0% de revocação na referência (vs. 49,3% em DAO e 13,3% em Outras).",
        explanation: "Elo verdadeiro acertado! Classes da camada Action com semântica direta ('view prescriptions' ↔ ViewPrescriptionRecordsAction) têm alta revocação, enquanto EmailUtil.java virou FN."
      }
    ]
  };
})();
