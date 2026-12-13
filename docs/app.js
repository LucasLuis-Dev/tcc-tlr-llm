(function () {
  "use strict";

  var D = window.TCC_DATA;
  if (!D) return;

  function $(id) {
    return document.getElementById(id);
  }

  function esc(str) {
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function pct(val, digits) {
    return (val * 100).toFixed(digits === undefined ? 1 : digits).replace(".", ",") + "%";
  }

  function num(val, digits) {
    if (digits === undefined) return Math.round(val).toLocaleString("pt-BR");
    return val.toFixed(digits).replace(".", ",");
  }

  // =========================================================================
  // Theme Toggle
  // =========================================================================
  function initTheme() {
    var root = document.documentElement;
    var btn = $("themeToggle");
    var icon = $("themeIcon");
    var label = $("themeLabel");

    function apply(theme) {
      if (theme === "dark") {
        root.setAttribute("data-theme", "dark");
        icon.textContent = "☀";
        label.textContent = "Modo Claro";
      } else {
        root.removeAttribute("data-theme");
        icon.textContent = "☾";
        label.textContent = "Modo Escuro";
      }
    }

    var saved = null;
    try {
      saved = localStorage.getItem("tcc-theme");
    } catch (e) {
      saved = null;
    }
    apply(saved || "light");

    btn.addEventListener("click", function () {
      var next = root.getAttribute("data-theme") === "dark" ? "light" : "dark";
      apply(next);
      try {
        localStorage.setItem("tcc-theme", next);
      } catch (e) {
        // Ignore storage restrictions under file://
      }
    });
  }

  // =========================================================================
  // Section 1: Desafio Prático
  // =========================================================================
  function initChallenge() {
    var cases = D.challengeCases;
    var activeIdx = 0;
    var guesses = {};

    var tabsEl = $("caseTabs");
    var revealEl = $("challengeReveal");

    function updateScore() {
      var answered = Object.keys(guesses).length;
      var hits = 0;
      Object.keys(guesses).forEach(function (id) {
        var found = cases.find(function (c) { return c.id === id; });
        if (found && guesses[id] === found.groundTruth) hits += 1;
      });
      $("challengeScore").textContent = "Placar: " + hits + " / " + answered + " acertados (de " + cases.length + ")";
    }

    function renderReveal(c) {
      if (guesses[c.id] === undefined) {
        revealEl.hidden = true;
        revealEl.innerHTML = "";
        return;
      }

      var userGuess = guesses[c.id];
      var userHit = userGuess === c.groundTruth;
      var gtText = c.groundTruth ? "SIM (Existe elo real no iTrust)" : "NÃO (Sem elo no gabarito)";
      var refText = c.refPrediction ? "SIM" : "NÃO";
      var refHit = c.refPrediction === c.groundTruth;

      revealEl.hidden = false;
      revealEl.innerHTML =
        '<div class="reveal-verdict">' +
          '<div style="font-size:1.02rem;font-weight:800;">' +
            (userHit
              ? '<span style="color:var(--emerald)">✓ Você acertou!</span> '
              : '<span style="color:var(--crimson)">✕ Pegadinha clássica!</span> ') +
            'Gabarito oficial: <span style="text-decoration:underline;">' + gtText + '</span>' +
          '</div>' +
          '<span class="pill ' + (c.groundTruth ? "pill-emerald" : "pill-crimson") + '">' +
            'Seu palpite: ' + (userGuess ? "SIM" : "NÃO") +
          '</span>' +
        '</div>' +
        '<div class="reveal-cards">' +
          '<div class="mini-stat">' +
            '<div class="k">GPT-4o-mini (Few-shot)</div>' +
            '<div class="v" style="color:' + (refHit ? "var(--emerald)" : "var(--crimson)") + ';">' +
              'Respondeu ' + refText + ' · ' + esc(c.refOutcome) +
            '</div>' +
          '</div>' +
          '<div class="mini-stat">' +
            '<div class="k">Sinal Léxico (RI)</div>' +
            '<div class="v">' + esc(c.classicNote) + '</div>' +
          '</div>' +
          '<div class="mini-stat">' +
            '<div class="k">Acoplamento no Grafo</div>' +
            '<div class="v">Req ligado a ' + c.reqLinks + ' classe(s) · Classe ligada a ' + (c.clsLinks === null ? "N/D" : c.clsLinks + " req(s)") + '</div>' +
          '</div>' +
        '</div>' +
        '<p style="margin:0.4rem 0 0;font-size:0.92rem;line-height:1.55;"><strong>Por que isso importa no TCC:</strong> ' + esc(c.explanation) + '</p>';
    }

    function renderCase(idx) {
      activeIdx = idx;
      var c = cases[idx];
      Array.prototype.forEach.call(tabsEl.querySelectorAll(".tab-btn"), function (b, i) {
        b.classList.toggle("active", i === idx);
      });

      $("caseTitleBadge").textContent = c.tabLabel;
      $("caseTypePill").textContent = c.badge;
      $("caseReqId").textContent = c.reqId;
      $("caseReqText").textContent = c.reqText;
      $("caseCodeLabel").textContent = c.codeLabel;
      $("caseClassId").textContent = c.classId;
      $("caseCodeSnippet").textContent = c.codeSnippet;

      renderReveal(c);
    }

    tabsEl.innerHTML = cases
      .map(function (c, i) {
        return '<button class="tab-btn' + (i === 0 ? " active" : "") + '" type="button" data-idx="' + i + '">' + esc(c.tabLabel) + '</button>';
      })
      .join("");

    tabsEl.addEventListener("click", function (ev) {
      var btn = ev.target.closest("[data-idx]");
      if (!btn) return;
      renderCase(Number(btn.getAttribute("data-idx")));
    });

    $("btnGuessYes").addEventListener("click", function () {
      var c = cases[activeIdx];
      guesses[c.id] = true;
      updateScore();
      renderReveal(c);
    });

    $("btnGuessNo").addEventListener("click", function () {
      var c = cases[activeIdx];
      guesses[c.id] = false;
      updateScore();
      renderReveal(c);
    });

    updateScore();
    renderCase(0);
  }

  // =========================================================================
  // Section 2: Pipeline & Prompt Templates
  // =========================================================================
  function initPipelineAndPrompts() {
    var stages = D.pipelineStages;
    var stepsEl = $("pipelineSteps");
    var detailEl = $("pipelineDetailCard");

    function renderStage(idx) {
      var s = stages[idx];
      Array.prototype.forEach.call(stepsEl.querySelectorAll(".pipe-card"), function (el, i) {
        el.classList.toggle("active", i === idx);
      });

      detailEl.innerHTML =
        '<div class="card-head">' +
          '<span class="card-head-title">Etapa ' + esc(s.step) + ' · ' + esc(s.title) + '</span>' +
          '<span class="pill pill-emerald">' + esc(s.subtitle) + '</span>' +
        '</div>' +
        '<p style="margin:0.3rem 0 0.9rem;font-size:0.95rem;color:var(--text);">' + esc(s.description) + '</p>' +
        '<div style="display:flex;flex-wrap:wrap;gap:0.5rem;margin-bottom:0.9rem;">' +
          s.metrics.map(function (m) {
            return '<span class="pill pill-indigo">' + esc(m) + '</span>';
          }).join("") +
        '</div>' +
        '<div class="mini-stat">' +
          '<div class="k">Detalhe-chave para a banca</div>' +
          '<div class="v" style="font-weight:700;font-size:0.9rem;">' + esc(s.highlight) + '</div>' +
        '</div>';
    }

    stepsEl.innerHTML = stages
      .map(function (s, i) {
        return (
          '<button class="pipe-card' + (i === 0 ? " active" : "") + '" type="button" data-stage="' + i + '">' +
            '<div class="pipe-num">ETAPA ' + esc(s.step) + '</div>' +
            '<div class="pipe-title">' + esc(s.title) + '</div>' +
            '<div class="pipe-sub">' + esc(s.subtitle) + '</div>' +
          '</button>'
        );
      })
      .join("");

    stepsEl.addEventListener("click", function (ev) {
      var card = ev.target.closest("[data-stage]");
      if (!card) return;
      renderStage(Number(card.getAttribute("data-stage")));
    });
    renderStage(0);

    // Prompts
    var prompts = D.prompts;
    var pTabs = $("promptTabs");

    function renderPrompt(idx) {
      var p = prompts[idx];
      Array.prototype.forEach.call(pTabs.querySelectorAll(".tab-btn"), function (el, i) {
        el.classList.toggle("active", i === idx);
      });
      $("promptSummary").textContent = p.summary;
      $("promptTemplateBox").textContent = p.template;
      $("promptMetricsStrip").innerHTML =
        '<div class="mini-stat"><div class="k">F1 (GPT-4o-mini)</div><div class="v" style="color:var(--primary)">' + esc(p.gptF1) + '</div></div>' +
        '<div class="mini-stat"><div class="k">Precisão</div><div class="v">' + esc(p.gptPrec) + '</div></div>' +
        '<div class="mini-stat"><div class="k">Revocação</div><div class="v">' + esc(p.gptRec) + '</div></div>' +
        '<div class="mini-stat"><div class="k">Tamanho Médio</div><div class="v">' + esc(p.tokensAvg) + '</div></div>';
    }

    pTabs.innerHTML = prompts
      .map(function (p, i) {
        return '<button class="tab-btn' + (i === 1 ? " active" : "") + '" type="button" data-prompt="' + i + '">' + esc(p.label) + '</button>';
      })
      .join("");

    pTabs.addEventListener("click", function (ev) {
      var btn = ev.target.closest("[data-prompt]");
      if (!btn) return;
      renderPrompt(Number(btn.getAttribute("data-prompt")));
    });
    renderPrompt(1); // Few-shot default
  }

  // =========================================================================
  // Section 3: Simulador de Desbalanceamento (1:2 -> 1:102.5)
  // =========================================================================
  function initSimulator() {
    var tracked = [
      { model: "GPT-4o-mini", strategy: "Few-shot", label: "GPT-4o-mini (Few-shot)", color: "var(--primary)", dashed: false },
      { model: "Gemini Flash", strategy: "Few-shot", label: "Gemini Flash (Few-shot)", color: "var(--emerald)", dashed: false },
      { model: "Claude Sonnet 4", strategy: "Few-shot", label: "Claude Sonnet 4 (Few-shot)", color: "var(--purple)", dashed: false },
      { model: "LSI (SVD, k=100)", strategy: "Baseline RI", label: "LSI (SVD, k=100)", color: "var(--amber)", dashed: true },
      { model: "Okapi BM25", strategy: "Baseline RI", label: "Okapi BM25", color: "var(--cyan)", dashed: true },
      { model: "TF-IDF (cosseno)", strategy: "Baseline RI", label: "TF-IDF (cosseno)", color: "var(--text-soft)", dashed: true }
    ].map(function (cfg) {
      var row = D.metrics.find(function (m) {
        return m.model === cfg.model && m.strategy === cfg.strategy;
      });
      return Object.assign({}, cfg, { data: row });
    });

    var currentRatio = 2;
    var currentMetric = "precision";

    var slider = $("ratioSlider");
    var display = $("ratioDisplay");
    var presets = $("ratioPresets");
    var metricTabs = $("simMetricTabs");

    function project(row, ratio) {
      var pos = 286;
      var neg = pos * ratio;
      var tp, fp;
      if (Math.abs(ratio - 102.5) < 0.05 && row.fullMatrixFp !== undefined) {
        tp = row.fullMatrixVp;
        fp = row.fullMatrixFp;
      } else {
        tp = pos * row.tpr;
        fp = neg * row.fpr;
      }
      var fn = pos - tp;
      var tn = neg - fp;
      var precision = tp + fp > 0 ? tp / (tp + fp) : 0;
      var recall = pos > 0 ? tp / pos : 0;
      var f1 = 2 * tp + fp + fn > 0 ? (2 * tp) / (2 * tp + fp + fn) : 0;
      var denom = Math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn));
      var mcc = denom > 0 ? (tp * tn - fp * fn) / denom : 0;
      return { tp: tp, fp: fp, tn: tn, fn: fn, precision: precision, recall: recall, f1: f1, mcc: mcc, totalPairs: pos + neg };
    }

    function renderChart() {
      var ratios = [2, 5, 10, 20, 35, 50, 75, 102.5];
      var w = 540;
      var h = 270;
      var pad = { top: 20, right: 20, bottom: 36, left: 48 };
      var iw = w - pad.left - pad.right;
      var ih = h - pad.top - pad.bottom;

      function xPos(r) {
        return pad.left + ((r - 2) / (102.5 - 2)) * iw;
      }
      function yPos(val) {
        return pad.top + (1 - Math.max(0, Math.min(1, val))) * ih;
      }

      var gridLines = [0, 0.25, 0.5, 0.75, 1].map(function (v) {
        var y = yPos(v);
        var label = currentMetric === "mcc" ? v.toFixed(2).replace(".", ",") : Math.round(v * 100) + "%";
        return (
          '<line x1="' + pad.left + '" y1="' + y + '" x2="' + (w - pad.right) + '" y2="' + y + '" stroke="var(--border)" stroke-dasharray="3,3" />' +
          '<text x="' + (pad.left - 8) + '" y="' + (y + 4) + '" text-anchor="end" font-size="11" fill="var(--text-soft)">' + label + '</text>'
        );
      }).join("");

      var xTicks = [2, 25, 50, 75, 102.5].map(function (r) {
        var x = xPos(r);
        var txt = r === 102.5 ? "1:102,5" : "1:" + r;
        return '<text x="' + x + '" y="' + (h - 10) + '" text-anchor="middle" font-size="11" fill="var(--text-soft)">' + txt + '</text>';
      }).join("");

      var curX = xPos(currentRatio);
      var cursorLine =
        '<line x1="' + curX + '" y1="' + pad.top + '" x2="' + curX + '" y2="' + (h - pad.bottom) + '" stroke="var(--crimson)" stroke-width="2" stroke-dasharray="4,3" />';

      var lines = tracked.map(function (item) {
        var pts = ratios.map(function (r) {
          var pr = project(item.data, r);
          return xPos(r).toFixed(1) + "," + yPos(pr[currentMetric]).toFixed(1);
        }).join(" ");

        var curPr = project(item.data, currentRatio);
        var cx = xPos(currentRatio).toFixed(1);
        var cy = yPos(curPr[currentMetric]).toFixed(1);

        var dashAttr = item.dashed ? ' stroke-dasharray="6,4"' : "";
        return (
          '<polyline fill="none" stroke="' + item.color + '" stroke-width="2.6"' + dashAttr + ' points="' + pts + '" />' +
          '<circle cx="' + cx + '" cy="' + cy + '" r="4.5" fill="' + item.color + '" stroke="#fff" stroke-width="1.5" />'
        );
      }).join("");

      var metricTitles = {
        precision: "Curva de Precisão sob Desbalanceamento",
        f1: "Curva de F1-Score sob Desbalanceamento",
        mcc: "Curva de MCC sob Desbalanceamento"
      };
      $("simChartTitle").textContent = metricTitles[currentMetric];

      $("simChartWrap").innerHTML =
        '<svg viewBox="0 0 ' + w + ' ' + h + '" width="100%" height="auto" role="img" aria-label="Gráfico de sensibilidade ao desbalanceamento">' +
          gridLines + xTicks + cursorLine + lines +
        '</svg>';

      $("simLegend").innerHTML = tracked.map(function (item) {
        var pr = project(item.data, currentRatio);
        var valTxt = currentMetric === "mcc" ? num(pr.mcc, 3) : pct(pr[currentMetric], 1);
        return (
          '<span class="legend-item">' +
            '<span class="legend-dot" style="background:' + item.color + '"></span>' +
            '<span>' + esc(item.label) + ': <strong>' + valTxt + '</strong></span>' +
          '</span>'
        );
      }).join("");
    }

    function renderQueue() {
      var totalPairs = Math.round(286 * (1 + currentRatio));
      $("simTotalPairsPill").textContent = num(totalPairs) + " pares (" + num(286 * currentRatio) + " negativos)";

      var projections = tracked.map(function (item) {
        return { item: item, pr: project(item.data, currentRatio) };
      });
      var maxFp = Math.max.apply(null, projections.map(function (x) { return x.pr.fp; }).concat([1]));

      var bm25Fp = Math.round(projections.find(function (x) { return x.item.model === "Okapi BM25"; }).pr.fp);
      var gptFp = Math.round(projections.find(function (x) { return x.item.model === "GPT-4o-mini"; }).pr.fp);
      var gemFp = Math.round(projections.find(function (x) { return x.item.model === "Gemini Flash"; }).pr.fp);

      $("simTakeaway").innerHTML =
        currentRatio < 10
          ? 'Em <strong>1:' + num(currentRatio, currentRatio % 1 === 0 ? 0 : 1) + '</strong>, baselines ainda parecem competitivos. Arraste até <strong>1:102,5</strong>.'
          : 'Em <strong>1:' + num(currentRatio, currentRatio % 1 === 0 ? 0 : 1) + '</strong>: <strong>BM25 = ' + num(bm25Fp) + ' FPs</strong> vs. <strong>GPT-4o-mini = ' + num(gptFp) + '</strong> e <strong>Gemini Flash = ' + num(gemFp) + '</strong>.';

      $("fpQueueList").innerHTML = projections
        .slice()
        .sort(function (a, b) { return a.pr.fp - b.pr.fp; })
        .map(function (entry) {
          var p = entry.pr;
          var widthPct = Math.max(2, (p.fp / maxFp) * 100);
          return (
            '<div class="fp-row">' +
              '<div class="fp-row-head">' +
                '<span>' + esc(entry.item.label) + '</span>' +
                '<span style="font-family:var(--font-mono);">' + num(p.fp) + ' FPs · Precisão ' + pct(p.precision, 1) + '</span>' +
              '</div>' +
              '<div class="bar-track">' +
                '<div class="bar-fill" style="width:' + widthPct.toFixed(1) + '%;background:' + entry.item.color + ';"></div>' +
              '</div>' +
            '</div>'
          );
        })
        .join("");
    }

    function setRatio(r) {
      currentRatio = r;
      slider.value = r;
      display.textContent = "1 : " + (r === 102.5 ? "102,5" : num(r, r % 1 === 0 ? 0 : 1));
      Array.prototype.forEach.call(presets.querySelectorAll(".tab-btn"), function (b) {
        b.classList.toggle("active", Math.abs(Number(b.getAttribute("data-ratio")) - r) < 0.05);
      });
      renderChart();
      renderQueue();
    }

    slider.addEventListener("input", function () {
      setRatio(Number(slider.value));
    });

    presets.addEventListener("click", function (ev) {
      var btn = ev.target.closest("[data-ratio]");
      if (!btn) return;
      setRatio(Number(btn.getAttribute("data-ratio")));
    });

    metricTabs.addEventListener("click", function (ev) {
      var btn = ev.target.closest("[data-metric]");
      if (!btn) return;
      currentMetric = btn.getAttribute("data-metric");
      Array.prototype.forEach.call(metricTabs.querySelectorAll(".tab-btn"), function (b) {
        b.classList.toggle("active", b === btn);
      });
      renderChart();
    });

    setRatio(2);
  }

  // =========================================================================
  // Section 4: Metrics Table & Cost Calculator
  // =========================================================================
  function initResultsAndCalculator() {
    var filter = "all";
    var sortKey = "f1";
    var tbody = $("metricsTableBody");
    var filterTabs = $("tableFilterTabs");
    var sortSelect = $("sortSelect");

    function renderTable() {
      var rows = D.metrics.filter(function (r) {
        return filter === "all" || r.strategy === filter;
      });

      rows.sort(function (a, b) {
        if (sortKey === "costPer1k") return a.costPer1k - b.costPer1k;
        return b[sortKey] - a[sortKey];
      });

      tbody.innerHTML = rows.map(function (r) {
        var stratPillClass =
          r.strategy === "Few-shot" ? "pill-emerald" :
          r.strategy === "Baseline RI" ? "pill-amber" :
          r.strategy === "CoT" ? "pill-indigo" : "pill-crimson";

        var costTxt = r.strategy === "Baseline RI" ? "Local (US$ 0)" :
          r.costPer1k === 0 ? "US$ 0,00 (Free)" : "US$ " + num(r.costPer1k, 2);

        var errBadge = r.apiErrors > 0
          ? ' <span class="pill pill-crimson" title="Falhas tratadas conservadoramente como 0">' + r.apiErrors + ' erros API</span>'
          : "";

        return (
          '<tr class="' + (r.isReference ? "ref-row" : "") + '">' +
            '<td><strong>' + esc(r.model) + '</strong>' + (r.isReference ? ' <span class="pill pill-indigo">Ref</span>' : "") + '</td>' +
            '<td><span class="pill ' + stratPillClass + '">' + esc(r.strategy) + '</span>' + errBadge + '</td>' +
            '<td>' + pct(r.precision, 2) + '</td>' +
            '<td>' + pct(r.recall, 2) + '</td>' +
            '<td>' +
              '<div class="metric-bar-cell">' +
                '<div class="mini-bar"><span style="width:' + (r.f1 * 100).toFixed(1) + '%;background:var(--primary)"></span></div>' +
                '<span><strong>' + pct(r.f1, 2) + '</strong> <small style="color:var(--text-soft)">[' + pct(r.f1CiInf, 1) + '–' + pct(r.f1CiSup, 1) + ']</small></span>' +
              '</div>' +
            '</td>' +
            '<td><strong>' + num(r.mcc, 3) + '</strong></td>' +
            '<td style="font-family:var(--font-mono);">' + r.vp + ' / ' + r.fp + '</td>' +
            '<td>' + costTxt + '</td>' +
            '<td style="white-space:normal;min-width:220px;font-size:0.8rem;color:var(--text-muted);">' + esc(r.mcnemarNote) + '</td>' +
          '</tr>'
        );
      }).join("");
    }

    filterTabs.addEventListener("click", function (ev) {
      var btn = ev.target.closest("[data-filter]");
      if (!btn) return;
      filter = btn.getAttribute("data-filter");
      Array.prototype.forEach.call(filterTabs.querySelectorAll(".tab-btn"), function (b) {
        b.classList.toggle("active", b === btn);
      });
      renderTable();
    });

    sortSelect.addEventListener("change", function () {
      sortKey = sortSelect.value;
      renderTable();
    });

    renderTable();

    // Cost calculator
    var reqInput = $("calcReqs");
    var clsInput = $("calcClasses");

    function renderCalc() {
      var reqs = Math.max(1, Number(reqInput.value) || 1);
      var cls = Math.max(1, Number(clsInput.value) || 1);
      var pairs = reqs * cls;
      var estTokens = pairs * 1490.17; // média empírica de tokens de entrada/par (3.835.715 / 2.574)

      $("calcPairsPill").textContent = num(pairs) + " pares candidatos";
      $("calcSummaryBox").innerHTML =
        '<div class="k">Volume estimado de entrada</div>' +
        '<div class="v">' + num(pairs) + ' pares · ~' + num(estTokens / 1e6, 2) + 'M tokens de entrada</div>';

      $("costCardsGrid").innerHTML = D.costs.map(function (c) {
        var usd = (pairs / 1000) * c.costPer1k;
        var isWinner = c.model === "GPT-4o-mini";
        return (
          '<div class="cost-item' + (isWinner ? " highlight" : "") + '">' +
            '<div style="display:flex;justify-content:space-between;align-items:center;gap:0.4rem;">' +
              '<strong>' + esc(c.model) + '</strong>' +
              '<span class="pill ' + (isWinner ? "pill-emerald" : "pill-indigo") + '">' + esc(c.bestStrategy) + '</span>' +
            '</div>' +
            '<div style="font-size:1.35rem;font-weight:800;margin:0.4rem 0 0.2rem;">' +
              (c.costPer1k === 0 ? "US$ 0,00" : "US$ " + num(usd, 2)) +
            '</div>' +
            '<div style="font-size:0.78rem;color:var(--text-muted);">' +
              'Melhor F1: <strong>' + pct(c.bestF1, 1) + '</strong> · ' +
              (c.costPer1k === 0 ? "Free Tier (cota)" : "US$ " + num(c.costPer1k, 2) + "/1k") +
            '</div>' +
            '<div style="font-size:0.76rem;color:var(--text-soft);margin-top:0.35rem;">' + esc(c.note) + '</div>' +
          '</div>'
        );
      }).join("");
    }

    reqInput.addEventListener("input", renderCalc);
    clsInput.addEventListener("input", renderCalc);

    Array.prototype.forEach.call(document.querySelectorAll("[data-calc-preset]"), function (btn) {
      btn.addEventListener("click", function () {
        var parts = btn.getAttribute("data-calc-preset").split(",");
        reqInput.value = parts[0];
        clsInput.value = parts[1];
        renderCalc();
      });
    });

    renderCalc();
  }

  // =========================================================================
  // Section 5: RQ3 Error Analysis
  // =========================================================================
  function initRq3() {
    var tabs = $("rq3Tabs");
    var panel = $("rq3Panel");
    var ea = D.errorAnalysis;

    function renderBars(items, valueField, maxVal, color, suffixBuilder) {
      return (
        '<div class="rq3-bars">' +
          items.map(function (it) {
            var val = it[valueField];
            var width = Math.max(3, (val / maxVal) * 100);
            return (
              '<div>' +
                '<div class="rq3-item-top">' +
                  '<span>' + esc(it.label) + '</span>' +
                  '<span style="font-family:var(--font-mono);">' + suffixBuilder(it) + '</span>' +
                '</div>' +
                '<div class="bar-track">' +
                  '<div class="bar-fill" style="width:' + width.toFixed(1) + '%;background:' + color + ';"></div>' +
                '</div>' +
              '</div>'
            );
          }).join("") +
        '</div>'
      );
    }

    function renderView(key) {
      Array.prototype.forEach.call(tabs.querySelectorAll(".tab-btn"), function (b) {
        b.classList.toggle("active", b.getAttribute("data-rq3") === key);
      });

      if (key === "fnFactors") {
        panel.innerHTML =
          '<div class="artifact-label"><span>Fatores Estruturais nos 130 FNs (GPT-4o-mini Few-shot)</span><span class="pill pill-crimson">Só 1 FN sem fator</span></div>' +
          '<p class="card-note"><strong>80,8%</strong> dos elos perdidos estão em classes <em>Hub</em> (5+ requisitos), onde pares isolados sem grafo de chamadas falham.</p>' +
          renderBars(ea.fnFactors, "pct", 100, "var(--crimson)", function (it) {
            return it.count + "/" + it.total + " (" + num(it.pct, 1) + "%)";
          });
      } else if (key === "classTypes") {
        panel.innerHTML =
          '<div class="grid-2">' +
            '<div>' +
              '<div class="artifact-label"><span>Revocação por Camada Arquitetural</span><span class="pill pill-indigo">286 positivos</span></div>' +
              renderBars(ea.classTypeRecall, "recall", 100, "var(--primary)", function (it) {
                return it.found + "/" + it.total + " (" + num(it.recall, 1) + "%)";
              }) +
            '</div>' +
            '<div>' +
              '<div class="artifact-label"><span>Revocação por Tipo de Fluxo</span><span class="pill pill-amber">Exceções: 22,4%</span></div>' +
              renderBars(ea.reqTypes, "recall", 100, "var(--amber)", function (it) {
                return num(it.recall, 1) + "% (n=" + it.n + ")";
              }) +
              '<p class="card-note" style="margin-top:0.85rem;">Subfluxos de exceção (<code>E</code>) são curtos e apontam para utilitários Hub (<code>AuthDAO</code>, <code>GetUserNameAction</code>).</p>' +
            '</div>' +
          '</div>';
      } else if (key === "lexical") {
        panel.innerHTML =
          '<div class="artifact-label"><span>Revocação por Quartil de TF-IDF</span><span class="pill pill-emerald">Dependência lexical</span></div>' +
          '<p class="card-note">A revocação salta de <strong>11,1%</strong> no Q1 (menor sobreposição lexical) para <strong>90,3%</strong> no Q4.</p>' +
          renderBars(ea.tfidfQuartiles, "recall", 100, "var(--emerald)", function (it) {
            return num(it.recall, 1) + "% (n=" + it.n + ")";
          });
      } else {
        panel.innerHTML =
          '<div class="grid-2">' +
            '<div>' +
              '<div class="artifact-label"><span>Classes Hub com Mais Elos e FNs</span><span class="pill pill-crimson">75 FNs nas 4 principais</span></div>' +
              '<div class="rq3-bars">' +
                ea.topHubs.map(function (h) {
                  return (
                    '<div class="mini-stat" style="display:flex;justify-content:space-between;align-items:center;">' +
                      '<div><strong><code>' + esc(h.name) + '</code></strong><div style="font-size:0.78rem;color:var(--text-soft)">' + h.totalLinks + ' elos no gabarito</div></div>' +
                      '<span class="pill pill-crimson">' + h.refFn + ' FNs na ref.</span>' +
                    '</div>'
                  );
                }).join("") +
              '</div>' +
            '</div>' +
            '<div>' +
              '<div class="artifact-label"><span>Falsos Positivos Mais Recorrentes (15 configs)</span><span class="pill pill-amber">39 pares viraram FP</span></div>' +
              '<div class="fp-cards-grid">' +
                ea.topFps.map(function (fp) {
                  return (
                    '<div class="mini-stat">' +
                      '<div class="k">' + esc(fp.req) + ' × ' + esc(fp.cls) + '</div>' +
                      '<div class="v" style="color:var(--amber);margin-bottom:0.25rem;">' + fp.configs + ' de 15 configs</div>' +
                      '<div style="font-size:0.78rem;color:var(--text-muted);">' + esc(fp.reason) + '</div>' +
                    '</div>'
                  );
                }).join("") +
              '</div>' +
            '</div>' +
          '</div>';
      }
    }

    tabs.addEventListener("click", function (ev) {
      var btn = ev.target.closest("[data-rq3]");
      if (!btn) return;
      renderView(btn.getAttribute("data-rq3"));
    });

    renderView("fnFactors");
  }

  function initMobileMenu() {
    var toggle = $("menuToggle");
    var drawer = $("mobileNav");
    if (!toggle || !drawer) return;

    function setOpen(open) {
      drawer.hidden = !open;
      toggle.setAttribute("aria-expanded", open ? "true" : "false");
    }

    toggle.addEventListener("click", function () {
      setOpen(drawer.hidden);
    });

    drawer.addEventListener("click", function (ev) {
      if (ev.target.closest("a")) setOpen(false);
    });

    document.addEventListener("keydown", function (ev) {
      if (ev.key === "Escape" && !drawer.hidden) setOpen(false);
    });

    window.addEventListener("resize", function () {
      if (window.innerWidth > 960 && !drawer.hidden) setOpen(false);
    });
  }

  function initScrollSpy() {
    var allLinks = Array.prototype.slice.call(document.querySelectorAll(".nav-links a, #mobileNav a"));
    var desktopLinks = Array.prototype.slice.call(document.querySelectorAll(".nav-links a"));
    if (!desktopLinks.length || typeof IntersectionObserver === "undefined") return;

    var sections = desktopLinks
      .map(function (a) { return document.querySelector(a.getAttribute("href")); })
      .filter(Boolean);

    var observer = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        if (!entry.isIntersecting) return;
        var id = "#" + entry.target.id;
        allLinks.forEach(function (a) {
          a.classList.toggle("current", a.getAttribute("href") === id);
        });
      });
    }, { rootMargin: "-25% 0px -60% 0px" });

    sections.forEach(function (sec) { observer.observe(sec); });
  }

  // Boot
  initTheme();
  initMobileMenu();
  initScrollSpy();
  initChallenge();
  initPipelineAndPrompts();
  initSimulator();
  initResultsAndCalculator();
  initRq3();
})();
