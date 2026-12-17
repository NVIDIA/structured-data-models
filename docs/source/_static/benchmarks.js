// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

function showMemoryCapacity(layout, capacity, color) {
  layout.yaxis.range = [0, capacity * 1.13];
  layout.shapes = [{
    type: "line", xref: "paper", x0: 0, x1: 1, y0: capacity, y1: capacity,
    line: {color, width: 1.5, dash: "dot"},
  }];
  layout.annotations = [{
    xref: "paper", x: 1, xanchor: "right", y: capacity, yanchor: "bottom",
    text: "GPU capacity · " + capacity.toFixed(2) + " GiB",
    font: {color, size: 12}, bgcolor: layout.paper_bgcolor, showarrow: false,
  }];
}

function benchmarkChart(figure) {
  const rows = JSON.parse(figure.querySelector('script[type="application/json"]').textContent);
  const attention = figure.dataset.benchmark === "attention";
  const offload = figure.dataset.benchmark === "offload";
  const series = attention ? "Configuration" : "Placement";
  const plot = figure.querySelector(".plot");
  const table = figure.querySelector(".numbers");
  const style = getComputedStyle(figure);
  const color = name => style.getPropertyValue("--benchmark-" + name).trim();
  const metric = figure.querySelector('[name="metric"]');
  const gpuMenu = figure.querySelector('[name="GPU"]');
  const baselineMenu = figure.querySelector('[name="Baseline"]');
  const axisMenu = figure.querySelector('[name="axis"]');
  const compareMenu = figure.querySelector('[name="Compare"]');
  const filters = [...figure.querySelectorAll("select")].filter(s => s.name in rows[0]);
  const integer = new Intl.NumberFormat("en-US");

  let compact = figure.clientWidth < 540;
  function render() {
    const measure = metric?.value ?? figure.dataset.metric;
    const curve = measure === "Throughput vs. latency";
    const timing = attention && !curve;
    const fitting = measure === "Fit speedup";
    if (attention) {
      axisMenu.parentElement.hidden = curve;
      axisMenu.options[0].disabled = fitting;
      if (fitting && axisMenu.value === "Query rows") axisMenu.value = "Columns";
    }
    const workload = curve ? "Query rows" : axisMenu?.value ?? "Context rows";
    const time = fitting ? "Fit (s)" : "Predict (s)";
    const unit = fitting ? "s" : "ms";
    const timeDigits = fitting ? 2 : 1;
    let selected = rows;
    // Limit each selector to workloads measured for the preceding choices.
    for (const filter of filters) {
      filter.parentElement.hidden = filter.name === workload;
      if (filter.name === workload) continue;
      const available = new Set(selected.filter(r => !attention || r.Status === "ok").map(r => r[filter.name]));
      for (const option of filter.options) option.disabled = !available.has(option.value);
      if (!available.has(filter.value)) filter.value = [...available].at(-1);
      selected = selected.filter(r => r[filter.name] === filter.value);
    }
    const ink = color("ink");
    const grid = color("grid");
    const gray = color("default");
    const green = color("accent");
    const greenText = color("accent-text");
    const paper = getComputedStyle(document.documentElement).backgroundColor;

    // Use the same computed values in the keyboard-accessible table.
    const numbers = document.createElement("table");
    function addRow(section, cells) {
      const tr = section.insertRow();
      cells.forEach((text, i) => {
        const cell = document.createElement(!i || section === numbers.tHead ? "th" : "td");
        cell.textContent = text;
        tr.append(cell);
      });
    }
    const head = numbers.createTHead();
    const body = numbers.createTBody();
    function draw(traces, axes) {
      table.replaceChildren(numbers);
      const layout = {
        autosize: true, height: offload ? (compact ? 302 : 330) : 390,
        paper_bgcolor: paper,
        plot_bgcolor: "transparent",
        font: {family: style.fontFamily, size: compact ? 11 : 13, color: ink},
        margin: {l: compact ? 51 : 70, r: compact ? 16 : 29, t: offload ? 18 : 42, b: 52},
        modebar: {orientation: "h", bgcolor: "transparent", color: gray, activecolor: ink},
        hovermode: curve ? "closest" : "x unified",
        hoversort: offload ? "value ascending" : "value descending",
        hoverlabel: {bgcolor: color("hover"), bordercolor: grid, font: {color: ink, size: 12}},
        ...axes,
      };
      if (offload) showMemoryCapacity(layout, +gpuMenu.selectedOptions[0].dataset.capacity, color("muted"));
      if (plot.data) Plotly.Fx.unhover(plot);
      Plotly.react(plot, traces, layout, {
        displaylogo: false, responsive: true, displayModeBar: !offload && !compact, scrollZoom: false,
        modeBarButtons: [["zoom2d", "pan2d", "resetScale2d", "toImage"]],
        toImageButtonOptions: {filename: "sdm-" + figure.dataset.benchmark, scale: 2},
      });
    }

    if (attention) {
      const options = [...new Set(selected
        .filter(r => r.Status === "ok" && (!fitting || r["Fit (s)"]))
        .map(r => r.Configuration))];
      function updateMenu(menu, choices, initial) {
        const choice = menu.value || initial;
        menu.replaceChildren(...choices.map(key => new Option(key)));
        if (choices.includes(choice)) menu.value = choice;
        menu.disabled = choices.length < 2;
      }
      updateMenu(baselineMenu, options, "eager+16-bit");
      updateMenu(compareMenu, options.filter(key => key !== baselineMenu.value), "compile+fp8");
      selected = selected.filter(r => r.Configuration === baselineMenu.value || r.Configuration === compareMenu.value);
    }
    const settings = attention ? [baselineMenu.value, compareMenu.value] : ["GPU", "GPU with CPU offloading"];
    selected.sort((a, b) => a[workload] - b[workload]);
    const [reference, comparison] = settings;
    const groups = new Map();
    for (const row of selected) {
      const key = row[workload];
      if (!groups.has(key)) groups.set(key, Object.create(null));
      groups.get(key)[row[series]] = row;
    }
    const workloads = [...groups.values()];
    const notes = [];
    let failures = selected.filter(row => row.Status === "oom");
    if (offload) {
      const missing = [];
      const both = new Set();
      for (const [size, group] of groups) {
        if (!group[reference]) missing.push(integer.format(size));
        if (group[reference]?.Status === "oom" && group[comparison]?.Status === "oom") both.add(size);
      }
      if (missing.length) notes.push("No GPU baseline was measured at " + missing.join(", ") + " context rows.");
      if (both.size) {
        notes.push("Both settings ran out of memory at " + [...both].map(integer.format).join(", ") + " context rows.");
        failures = failures.filter(row => !both.has(row[workload]));
      }
    }
    for (const key of new Set(failures.map(row => row[series]))) {
      const sizes = failures.filter(row => row[series] === key).map(row => integer.format(row[workload]));
      const reason = offload ? " ran out of memory at " : " ran out of GPU memory at ";
      notes.push(key + reason + sizes.join(", ") + " " + workload.toLowerCase() + ".");
    }
    const compiled = attention && settings.some(key => key.startsWith("compile+"));
    if (attention) {
      if (fitting) notes.push("The query batch size identifies the run. Only context rows enter fit.");
      if (compiled) notes.push("Compiled prediction times exclude warm-up.");
      for (const [status, message] of [["host_oom", "The fit ran out of host memory"], ["not_run", "Compiled predictions were not measured"]]) {
        const sizes = new Set(selected.filter(r => r.Status === status).map(r => integer.format(r[workload])));
        if (sizes.size) notes.push(message + " at " + [...sizes].join(", ") + " " + workload.toLowerCase() + ".");
      }
      figure.querySelector(".chart-help").textContent = curve ? "Hover over a point to see its query batch size." : "";
    }
    figure.querySelector("[role=status]").textContent = notes.join(" ");

    const axis = timing ? measure
      : curve ? "Query rows per second" : "Peak GPU memory (GiB)";
    const suffix = timing ? "×" : "";
    function value(row) {
      if (!row || row.Status !== "ok") return null;
      if (timing) return fitting ? +row[time] : 1000 * row[time];
      if (curve) return row["Query rows"] / row[time];
      return +row[measure];
    }

    const x = [...groups.keys()].map(Number);
    const ticks = offload && compact ? x.filter((_, i) => i % 2 === 0 || i === x.length - 1) : x;
    const changes = offload && workloads.map(group => {
      const gpu = value(group[reference]);
      const cpu = value(group[comparison]);
      if (gpu === null || cpu === null) return null;
      return 100 * (gpu - cpu) / gpu;
    });
    function changeLabel(percent) {
      if (percent === null) return "—";
      if (percent === 0) return "No change";
      const amount = Math.abs(percent) < 0.1 ? "<0.1" : Math.abs(percent).toFixed(1);
      return amount + (percent < 0 ? "% more" : "% less");
    }
    const traces = settings.map(setting => {
      const baseline = setting === reference;
      const isDefault = setting === "eager+16-bit" || setting === "GPU";
      const trace = {
        type: "scatter", mode: "lines+markers", name: setting,
        line: {
          color: isDefault ? gray : green,
          width: baseline ? 2 : 3, dash: baseline ? "dash" : "solid",
        },
        marker: {
          size: compact ? 7 : 9,
          symbol: baseline ? "square" : "circle",
          line: {color: isDefault ? paper : greenText, width: 1.4},
        },
      };
      const values = workloads.map(group => value(group[setting]));
      const format = "%{y:,.2f}" + suffix;
      if (offload) {
        return {
          ...trace, x, y: values,
          customdata: changes.map(pct => pct === null ? "" : "  (" + changeLabel(pct) + ")"),
          hovertemplate: setting + (compact ? "<br>" : "  ") + "<b>" + format + " GiB</b>"
            + (baseline ? "" : "%{customdata}") + "<extra></extra>",
        };
      }
      // Only compare successful runs for the same workload.
      const ratios = timing && workloads.map(group => {
        const base = group[reference];
        const row = group[setting];
        return base?.Status === "ok" && row?.Status === "ok" ? base[time] / row[time] : null;
      });
      const seconds = curve && workloads.map(group =>
        group[setting]?.Status === "ok" ? +group[setting][time] : null);
      return {
        ...trace, x: curve ? seconds : x, y: curve ? values : ratios,
        customdata: curve ? x : values,
        hovertemplate: curve
          ? "<b>" + setting + "</b> · %{customdata:,d} query rows<br>%{x:.4f} s · %{y:,.2f} rows/s<extra></extra>"
          : setting + (compact ? "<br>" : "  ") + "<b>" + format + "</b>  (%{customdata:,." + timeDigits + "f} " + unit + ")<extra></extra>",
      };
    });

    if (attention) {
      const columns = timing
        ? [workload, series, fitting ? "Fit time (s)" : "Prediction latency (ms)", "Speedup"]
        : [workload, series, "Latency (ms)", "Rows/s"];
      if (curve && !compiled) columns.push("Peak GPU (GiB)");
      numbers.createCaption().textContent = timing ? measure + " vs. " + reference : "Prediction performance by batch size";
      addRow(head, columns);
      for (const [i, group] of workloads.entries()) {
        for (const [j, setting] of settings.entries()) {
          const row = group[setting];
          const cells = [integer.format(x[i]), setting];
          if (!row || row.Status !== "ok") {
            cells.push(!row || row.Status === "not_run" ? "Not measured"
              : row.Status === "host_oom" ? "Out of host memory" : "Out of GPU memory");
            while (cells.length < columns.length) cells.push("—");
          } else if (timing) {
            const ratio = traces[j].y[i];
            cells.push(traces[j].customdata[i].toFixed(timeDigits), ratio === null ? "—" : ratio.toFixed(2) + "×");
          } else {
            cells.push((1000 * row[time]).toFixed(1), value(row).toFixed(2));
            if (!compiled) cells.push(row["Predict peak (GiB)"]);
          }
          addRow(body, cells);
        }
      }
    } else {
      numbers.createCaption().textContent = axis;
      addRow(head, [workload, ...settings, "Change"]);
      x.forEach((key, i) => addRow(body, [
        integer.format(key), ...traces.map((t, j) => {
          if (!workloads[i][settings[j]]) return "Not measured";
          return t.y[i] === null ? "Out of memory" : t.y[i].toFixed(2);
        }),
        changeLabel(changes[i]),
      ]));
    }

    draw(traces, {
      showlegend: !offload,
      legend: {
        uirevision: JSON.stringify(settings),
        orientation: "h", x: 0, y: 1.04, yanchor: "bottom", maxheight: 0.28,
        font: {size: compact ? 11 : 13},
      },
      xaxis: {
        gridcolor: grid, automargin: true, showgrid: !timing,
        ...(curve ? {
          type: "linear", rangemode: "tozero",
          title: {text: "Prediction latency (s)", standoff: 12},
        } : timing ? {
          type: "category", tickvals: x, ticktext: x.map(integer.format),
          tickangle: compact && x.length > 4 ? -35 : 0,
          title: {text: workload, standoff: 12},
          unifiedhovertitle: {text: "<b>%{x:,d} " + workload.toLowerCase() + "</b>"},
        } : {
          type: "log",
          title: {text: "Context rows (log scale)", standoff: 12},
          tickvals: ticks, tickangle: compact ? -50 : 0,
          ticktext: ticks.map(n => n % 1048576 === 0 ? (n / 1048576) + "M" : n % 1024 === 0 ? (n / 1024) + "K" : integer.format(n)),
          unifiedhovertitle: {text: "<b>%{x:,d} context rows</b>"},
        }),
      },
      yaxis: {
        title: {text: axis, standoff: 10},
        gridcolor: grid, zerolinecolor: grid, automargin: true, ticksuffix: suffix,
        type: "linear", rangemode: attention ? "normal" : "tozero",
      },
    });
  }

  figure.addEventListener("change", render);
  const buttons = figure.querySelectorAll("button[data-view]");
  for (const button of buttons) {
    button.addEventListener("click", () => {
      for (const other of buttons) other.setAttribute("aria-pressed", other === button);
      Plotly.Fx.unhover(plot);
      plot.hidden = button.dataset.view !== "chart";
      table.hidden = !plot.hidden;
      if (!plot.hidden) Plotly.Plots.resize(plot);
    });
  }
  new ResizeObserver(() => {
    if (compact === (figure.clientWidth < 540)) return;
    compact = figure.clientWidth < 540;
    render();
  }).observe(figure);
  new MutationObserver(render).observe(document.documentElement, {attributes: true, attributeFilter: ["class"]});
  render();
}

document.querySelectorAll("figure[data-benchmark]").forEach(benchmarkChart);
