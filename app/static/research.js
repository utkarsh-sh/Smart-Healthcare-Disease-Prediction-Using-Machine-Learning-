
(() => {
  "use strict";

  const $ = id => document.getElementById(id);
  const percent = x => (x * 100).toFixed(1) + "%";
  const decimal = x => Number(x).toFixed(3);

  function node(tag, text, className) {
    const e = document.createElement(tag);

    if (text !== undefined) e.textContent = text;
    if (className) e.className = className;

    return e;
  }

  function table(headers, rows) {
    const wrapper = node("div", undefined, "research-table-wrap");
    const t = node("table");
    const head = node("thead");
    const hr = node("tr");

    headers.forEach(value => {
      const cell = node("th", value);
      cell.scope = "col";
      hr.append(cell);
    });

    head.append(hr);
    t.append(head);

    const body = node("tbody");

    rows.forEach(row => {
      const tr = node("tr");

      row.forEach(value => tr.append(node("td", value)));

      body.append(tr);
    });

    t.append(body);
    wrapper.append(t);
    return wrapper;
  }

  function renderMetrics(d) {
    const definitions = [
      ["Accuracy", "accuracy"],
      ["Precision", "precision"],
      ["Recall", "recall"],
      ["Specificity", "specificity"],
      ["F1-score", "f1"],
      ["ROC-AUC", "roc_auc"],
      ["MCC", "mcc"],
      ["Brier score", "brier"]
    ];

    const target = $("research-metrics");
    target.replaceChildren();

    definitions.forEach(([label, key]) => {
      const card = node("article", undefined, "research-metric");

      const format = ["roc_auc", "mcc", "brier"].includes(key)
        ? decimal : percent;

      card.append(
        node("span", label),
        node("strong", format(d.test[key]))
      );

      if (d.test_ci95[key]) {
        const ci = d.test_ci95[key];
        card.append(
          node("small",
            `95% CI: ${format(ci[0])} - ${format(ci[1])}`)
        );
      }

      target.append(card);
    });
  }

  function renderComparison(d) {
    const target = $("research-comparison");
    target.replaceChildren();

    const candidates = Object.entries(d.selection)
      .sort((a, b) => b[1].roc_auc.mean - a[1].roc_auc.mean);

    candidates.forEach(([name, metrics]) => {
      const selected = name === d.selected_model;
      const row = node("div", undefined, "comparison-row");
      const heading = node("div", undefined, "comparison-heading");

      heading.append(
        node("span", name + (selected ? " (selected)" : "")),
        node("strong", decimal(metrics.roc_auc.mean))
      );

      const track = node("div", undefined, "comparison-track");
      const bar = node("div", undefined,
        selected ? "comparison-fill selected" : "comparison-fill");

      bar.style.width =
        Math.max(0, Math.min(100, metrics.roc_auc.mean * 100)) + "%";

      track.append(bar);

      row.append(
        heading,
        track,
        node("small", "CV standard deviation: " +
          decimal(metrics.roc_auc.std))
      );

      target.append(row);
    });
  }

  function renderROC(d) {
    const ns = "http://www.w3.org/2000/svg";
    const svg = document.createElementNS(ns, "svg");

    svg.setAttribute("viewBox", "0 0 360 310");
    svg.setAttribute("role", "img");
    svg.setAttribute("aria-label", "Held-out ROC curve");

    function add(tag, attrs, text) {
      const item = document.createElementNS(ns, tag);

      Object.entries(attrs).forEach(([k, v]) => {
        item.setAttribute(k, String(v));
      });

      if (text !== undefined) item.textContent = text;

      svg.append(item);
      return item;
    }

    const x = v => 48 + 280 * v;
    const y = v => 260 - 225 * v;

    for (let i = 0; i <= 4; i++) {
      const v = i / 4;

      add("line", {
        x1: x(v), y1: y(0),
        x2: x(v), y2: y(1),
        stroke: "#dce5ec"
      });

      add("line", {
        x1: x(0), y1: y(v),
        x2: x(1), y2: y(v),
        stroke: "#dce5ec"
      });

      add("text", {
        x: x(v), y: 278,
        "text-anchor": "middle",
        "font-size": 10,
        fill: "#536779"
      }, v.toFixed(2));

      add("text", {
        x: 38, y: y(v) + 3,
        "text-anchor": "end",
        "font-size": 10,
        fill: "#536779"
      }, v.toFixed(2));
    }

    add("line", {
      x1: x(0), y1: y(0),
      x2: x(1), y2: y(1),
      stroke: "#94a3b8",
      "stroke-dasharray": "5 5"
    });

    const points = d.roc.fpr.map((v, i) =>
      `${x(v)},${y(d.roc.tpr[i])}`
    ).join(" ");

    add("polyline", {
      points,
      fill: "none",
      stroke: "#087f82",
      "stroke-width": 3,
      "stroke-linejoin": "round"
    });

    add("text", {
      x: 188, y: 302,
      "text-anchor": "middle",
      "font-size": 11,
      fill: "#536779"
    }, "False positive rate");

    add("text", {
      x: 12, y: 145,
      transform: "rotate(-90 12 145)",
      "text-anchor": "middle",
      "font-size": 11,
      fill: "#536779"
    }, "True positive rate");

    add("text", {
      x: 325, y: 20,
      "text-anchor": "end",
      "font-size": 13,
      "font-weight": "bold",
      fill: "#087f82"
    }, "AUC = " + decimal(d.test.roc_auc));

    $("research-roc").replaceChildren(svg);
  }

  function renderConfusion(d) {
    const c = d.test.confusion;

    const matrix = node("div", undefined, "confusion-grid");

    [
      ["True negative", c.tn, true],
      ["False positive", c.fp, false],
      ["False negative", c.fn, false],
      ["True positive", c.tp, true]
    ].forEach(([label, count, correct]) => {
      const cell = node("div", undefined,
        correct ? "confusion-correct" : "confusion-error");

      cell.append(node("span", label), node("strong", count));

      matrix.append(cell);
    });

    $("research-confusion").replaceChildren(
      matrix,
      node("p", `Total held-out records: ${d.test.n}`,
        "research-caption"),
      table(
        ["Actual / Predicted", "Negative", "Positive"],
        [
          ["Negative", c.tn, c.fp],
          ["Positive", c.fn, c.tp]
        ]
      )
    );
  }

  function renderScreening(d) {
    const s = d.screening;

    $("research-screening").replaceChildren(
      table(
        ["Metric", "Classification", "Screening"],
        [
          ["Threshold",
            percent(d.test.threshold), percent(s.threshold)],
          ["Recall",
            percent(d.test.recall), percent(s.test.recall)],
          ["Specificity",
            percent(d.test.specificity), percent(s.test.specificity)],
          ["Precision",
            percent(d.test.precision), percent(s.test.precision)],
          ["False negatives",
            d.test.confusion.fn, s.test.confusion.fn],
          ["False positives",
            d.test.confusion.fp, s.test.confusion.fp]
        ]
      ),
      node("p",
        `Out-of-fold training recall: ${percent(s.oof_train.recall)}`,
        "research-caption"),
      node("p",
        `Held-out records flagged: ${percent(s.test_flag_rate)}`,
        "research-caption"),
      node("p",
        "Changing a threshold changes the operating point, not the model score.",
        "research-caption")
    );
  }

  function renderDataset(d, data) {
    const ds = d.data;

    $("research-dataset").replaceChildren(
      table(
        ["Research parameter", "Recorded value"],
        [
          ["Dataset", ds.source],
          ["Raw records", ds.raw_rows],
          ["Duplicates removed", ds.duplicates_removed],
          ["Records used", ds.n_samples],
          ["Input features", ds.n_features],
          ["Training records", ds.n_train],
          ["Held-out records", ds.n_test],
          ["Cross-validation",
            `${data.cv_folds} folds x ${data.cv_repeats} repeats`],
          ["Positive records", ds.class_counts.positive],
          ["Negative records", ds.class_counts.negative],
          ["Research artifact generated", data.generated_at]
        ]
      )
    );
  }

  function render(data) {
    const d = data.diseases[$("research-disease").value];

    $("research-model").textContent = d.selected_model;
    $("research-train").textContent = d.data.n_train;
    $("research-test").textContent = d.data.n_test;

    renderMetrics(d);
    renderComparison(d);
    renderROC(d);
    renderConfusion(d);
    renderScreening(d);
    renderDataset(d, data);
  }

  async function init() {
    try {
      const url = $("research-script").dataset.results;
      const response = await fetch(url);

      if (!response.ok) {
        throw new Error("Research data unavailable");
      }

      const data = await response.json();

      render(data);

      $("research-disease").addEventListener("change", () => {
        render(data);
      });

      $("research-content").hidden = false;
      $("research-status").hidden = true;

    } catch (error) {
      $("research-status").textContent =
        "Research analytics could not be loaded. " + error.message;
    }
  }

  init();
})();
