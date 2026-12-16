(() => {
  "use strict";

  const NS = "http://www.w3.org/2000/svg";
  const number = new Intl.NumberFormat("en-US");
  const POLL_INTERVAL_MS = 3000;
  const FETCH_TIMEOUT_MS = 15000;
  const STAGE_COLORS = [
    "#c96442",
    "#a95f63",
    "#6f8067",
    "#4f7468",
    "#547384",
    "#78658c",
    "#a77b3a",
    "#9a7130",
  ];
  const state = {
    data: null,
    gpuHistory: [],
    cpuHistory: [],
    pollTimer: null,
    inFlight: false,
  };

  const $ = (id) => document.getElementById(id);

  function svgEl(tag, attrs = {}, parent = null) {
    const node = document.createElementNS(NS, tag);
    for (const [key, value] of Object.entries(attrs)) {
      node.setAttribute(key, String(value));
    }
    if (parent) parent.appendChild(node);
    return node;
  }

  function finite(value) {
    return typeof value === "number" && Number.isFinite(value);
  }

  function fmtNumber(value, digits = 0) {
    if (!finite(value)) return "—";
    return value.toLocaleString("en-US", {
      minimumFractionDigits: digits,
      maximumFractionDigits: digits,
    });
  }

  function fmtCompact(value) {
    if (!finite(value)) return "—";
    const abs = Math.abs(value);
    if (abs >= 1e9) return `${(value / 1e9).toFixed(2)}B`;
    if (abs >= 1e6) return `${(value / 1e6).toFixed(2)}M`;
    if (abs >= 1e3) return `${(value / 1e3).toFixed(1)}k`;
    return fmtNumber(value);
  }

  function fmtPct(value, digits = 1) {
    if (!finite(value)) return "—";
    return `${value.toFixed(digits)}%`;
  }

  function fmtPower(value) {
    if (!finite(value)) return "—";
    return `${value.toFixed(1)} W`;
  }

  function clamp(value, low, high) {
    return Math.min(high, Math.max(low, value));
  }

  function stageColor(index) {
    if (!Number.isInteger(index) || index < 1) return STAGE_COLORS[0];
    return STAGE_COLORS[(index - 1) % STAGE_COLORS.length];
  }

  function setProgress(id, pct) {
    const value = finite(pct) ? clamp(pct, 0, 100) : 0;
    $(id).style.width = `${value}%`;
    const track = $(id).parentElement;
    track.setAttribute("aria-valuenow", value.toFixed(1));
  }

  function setRing(id, pct) {
    const value = finite(pct) ? clamp(pct, 0, 100) : 0;
    $(id).style.setProperty("--value", value.toFixed(1));
  }

  function setLiveStatus(status) {
    const badge = $("liveBadge");
    const text = $("liveText");
    badge.classList.remove("waiting", "live", "stale", "error");
    if (status === "live") {
      badge.classList.add("live");
      text.textContent = "LIVE · 训练中";
    } else if (status === "complete") {
      badge.classList.add("live");
      text.textContent = "训练完成";
    } else if (status === "stale") {
      badge.classList.add("stale");
      text.textContent = "日志已暂停";
    } else if (status === "error") {
      badge.classList.add("error");
      text.textContent = "连接异常";
    } else {
      badge.classList.add("waiting");
      text.textContent = "等待数据";
    }
  }

  function renderSummary(data) {
    const stage = data.stage || {};
    const training = data.training || {};
    const model = data.model || {};

    $("runName").textContent = data.run || "Joker-Zero";
    $("stageName").textContent = stage.label || "等待数据";
    $("stageIndex").textContent = finite(stage.index)
      ? `STAGE ${String(stage.index).padStart(2, "0")} / ${stage.label || ""}`
      : "—";

    const stageStep = finite(stage.step) ? stage.step : null;
    const stageTarget = finite(stage.target_step) ? stage.target_step : null;
    $("stageStep").textContent =
      stageStep != null && stageTarget != null
        ? `${fmtCompact(stageStep)} / ${fmtCompact(stageTarget)}`
        : "等待 update";
    $("stagePct").textContent = fmtPct(stage.progress_pct, 2);
    setProgress("stageProgress", stage.progress_pct);

    $("globalStep").textContent = fmtNumber(training.step);
    $("globalStep").title = finite(training.step) ? `${fmtNumber(training.step)} decisions` : "";
    $("updateIndex").textContent = finite(training.update)
      ? `UPD ${fmtNumber(training.update)}`
      : "—";
    $("globalPct").textContent = fmtPct(training.progress_pct, 2);
    setProgress("globalProgress", training.progress_pct);
    $("globalBudget").textContent = finite(training.total_target)
      ? `总预算 ${fmtCompact(training.total_target)} decisions`
      : "总预算 —";

    $("paramCount").textContent = fmtNumber(model.parameters);
    $("modelDetail").textContent = finite(model.layers)
      ? `${fmtNumber(model.layers)}-layer Entity Transformer`
      : "Joker-Zero";

    const tokenBucket = finite(training.token_bucket_max)
      ? Math.round(training.token_bucket_max)
      : null;
    $("tokenBucket").textContent = tokenBucket == null ? "—" : `Bucket ${tokenBucket}`;
    $("tokenBucket").title =
      tokenBucket == null ? "" : `本 update 最大打包长度 ${tokenBucket} tokens`;
    $("tokenBucketChip").textContent = tokenBucket == null ? "动态" : "MAX";
    $("tokenDetail").textContent =
      finite(training.token_active_mean) && finite(training.token_active_max)
        ? `有效均值 ${training.token_active_mean.toFixed(1)} · ` +
          `P95 ${finite(training.token_active_p95) ? training.token_active_p95.toFixed(0) : "—"} · ` +
          `峰值 ${training.token_active_max.toFixed(0)} · ` +
          `所需桶 ${finite(training.token_required_bucket_max) ? training.token_required_bucket_max.toFixed(0) : "—"}`
        : "等待有效 Token 数据";

    $("stepsPerMinute").textContent = finite(training.steps_per_minute)
      ? fmtCompact(training.steps_per_minute)
      : "—";
    $("stepsPerMinute").title = finite(training.steps_per_minute)
      ? `${fmtNumber(Math.round(training.steps_per_minute))} decisions / minute`
      : "";

    $("anteValue").textContent = finite(training.ante) ? `Ante ${training.ante.toFixed(2)}` : "—";
    $("winValue").textContent = finite(training.win_rate)
      ? fmtPct(training.win_rate * 100, 3)
      : "—";
    $("rndValue").textContent = finite(training.rounds) ? training.rounds.toFixed(2) : "—";
    $("maxScoreValue").textContent = finite(training.max_score)
      ? fmtCompact(training.max_score)
      : "—";
    $("finalScoreValue").textContent = finite(training.final_score)
      ? fmtCompact(training.final_score)
      : "—";

    if (finite(data.updated_at)) {
      const stamp = new Date(data.updated_at * 1000).toLocaleTimeString("zh-CN", {
        hour: "2-digit",
        minute: "2-digit",
        second: "2-digit",
      });
      $("lastUpdated").textContent = `最近日志 ${stamp}`;
    }
    $("healthLine").textContent =
      `KL ${finite(training.kl) ? training.kl.toFixed(4) : "—"} · ` +
      `Token bucket ${tokenBucket == null ? "—" : tokenBucket} · 数据源 metrics.jsonl`;
    setLiveStatus(data.status);
  }

  function renderResources(system) {
    const gpu = system?.gpu;
    const cpu = system?.cpu;

    if (gpu) {
      $("gpuName").textContent = gpu.name || "GPU";
      $("gpuTemp").textContent = finite(gpu.temperature_c)
        ? `${Math.round(gpu.temperature_c)}°C`
        : "—";
      $("gpuUtil").textContent = finite(gpu.utilization_pct)
        ? `${Math.round(gpu.utilization_pct)}%`
        : "—";
      $("gpuPower").textContent = fmtPower(gpu.power_w);
      $("gpuMemory").textContent =
        finite(gpu.memory_used_mb) && finite(gpu.memory_total_mb)
          ? `${(gpu.memory_used_mb / 1024).toFixed(1)} / ${(gpu.memory_total_mb / 1024).toFixed(1)} GB`
          : "—";
      $("gpuMeta").textContent =
        finite(gpu.power_limit_w)
          ? `功耗上限 ${gpu.power_limit_w.toFixed(0)} W · 显存 ${fmtPct(gpu.memory_pct, 0)}`
          : "nvidia-smi telemetry";
      setRing("gpuRing", gpu.utilization_pct);
      if (finite(gpu.utilization_pct)) state.gpuHistory.push(gpu.utilization_pct);
    } else {
      $("gpuName").textContent = "GPU unavailable";
      $("gpuUtil").textContent = "—";
      $("gpuPower").textContent = "—";
      $("gpuMemory").textContent = "—";
      $("gpuTemp").textContent = "—";
      $("gpuMeta").textContent = "nvidia-smi 未返回数据";
    }

    if (cpu) {
      $("cpuName").textContent = cpu.name || "CPU";
      $("cpuCores").textContent = finite(cpu.logical_cores)
        ? `${fmtNumber(cpu.logical_cores)} threads`
        : "—";
      $("cpuUtil").textContent = finite(cpu.utilization_pct)
        ? `${Math.round(cpu.utilization_pct)}%`
        : "—";
      $("cpuPower").textContent = fmtPower(cpu.power_w);
      $("cpuTrainer").textContent = finite(cpu.trainer_process_pct)
        ? `${Math.round(cpu.trainer_process_pct)}%`
        : "—";
      $("cpuMeta").textContent = finite(cpu.trainer_process_pct)
        ? `训练进程约 ${(cpu.trainer_process_pct / 100).toFixed(1)} 个逻辑核心 · CPU package power`
        : "CPU package power via RAPL";
      setRing("cpuRing", cpu.utilization_pct);
      if (finite(cpu.utilization_pct)) state.cpuHistory.push(cpu.utilization_pct);
    }

    state.gpuHistory = state.gpuHistory.slice(-90);
    state.cpuHistory = state.cpuHistory.slice(-90);
    renderSparkline($("gpuSpark"), state.gpuHistory, "#c96442", 100);
    renderSparkline($("cpuSpark"), state.cpuHistory, "#6f8067", 100);
  }

  function renderSparkline(svg, values, color, maxValue) {
    svg.innerHTML = "";
    const width = Math.max(80, svg.clientWidth || 120);
    const height = Math.max(36, svg.clientHeight || 56);
    svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
    if (!values.length) return;

    const pad = 3;
    const xFor = (index) =>
      pad + (index / Math.max(1, values.length - 1)) * (width - pad * 2);
    const yFor = (value) =>
      height - pad - (clamp(value, 0, maxValue) / maxValue) * (height - pad * 2);
    const points = values.map((value, index) => [xFor(index), yFor(value)]);
    const path = points.map(([x, y], index) => `${index ? "L" : "M"}${x.toFixed(2)},${y.toFixed(2)}`).join(" ");
    const area = `${path} L${points[points.length - 1][0].toFixed(2)},${height - pad} L${points[0][0].toFixed(2)},${height - pad} Z`;

    svgEl("path", { d: area, fill: color, opacity: 0.1 }, svg);
    svgEl(
      "path",
      {
        d: path,
        fill: "none",
        stroke: color,
        "stroke-width": 1.6,
        "stroke-linecap": "round",
        "stroke-linejoin": "round",
        "vector-effect": "non-scaling-stroke",
      },
      svg,
    );
    const [lastX, lastY] = points[points.length - 1];
    svgEl("circle", { cx: lastX, cy: lastY, r: 2.7, fill: color }, svg);
  }

  function niceMaximum(value, minimum, step) {
    if (!finite(value)) return minimum;
    return Math.max(minimum, Math.ceil(value / step) * step);
  }

  function stepLabel(value) {
    if (!finite(value)) return "—";
    if (Math.abs(value) >= 1e6) {
      return `${(value / 1e6).toFixed(value % 1e6 === 0 ? 0 : 1)}M`;
    }
    if (Math.abs(value) >= 1e3) {
      return `${(value / 1e3).toFixed(value % 1e3 === 0 ? 0 : 1)}k`;
    }
    return fmtNumber(value);
  }

  function renderStageLegend(stageSpans) {
    const root = $("stageLegend");
    root.innerHTML = "";
    (stageSpans || []).forEach((span) => {
      if (!span || typeof span.label !== "string") return;
      const item = document.createElement("span");
      item.className = "stage-legend-item";
      if (span.current) item.classList.add("current");
      const dot = document.createElement("i");
      dot.className = "stage-legend-dot";
      dot.style.background = stageColor(span.index);
      dot.setAttribute("aria-hidden", "true");
      item.append(dot, document.createTextNode(span.label));
      root.appendChild(item);
    });
  }

  const FILTER_ALPHA = 0.08;

  function filteredSeries(series, alpha = FILTER_ALPHA) {
    let state = null;
    return (series || []).map((row) => {
      if (!finite(row.step) || !finite(row.value)) {
        return { ...row, value: null };
      }
      state = state == null ? row.value : alpha * row.value + (1 - alpha) * state;
      return { ...row, value: state };
    });
  }

  function renderLineChart(svgId, series, options) {
    const svg = $(svgId);
    const frame = svg.closest(".chart-frame");
    const tooltip = frame.querySelector(".chart-tooltip");
    svg.innerHTML = "";

    const W = Math.max(260, Math.round(svg.clientWidth || frame.clientWidth || 360));
    const H = Math.max(180, Math.round(svg.clientHeight || 220));
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);

    const rows = (series || []).filter(
      (row) => finite(row.step) && finite(row.value),
    );
    const secondaryRows = (options.secondarySeries || []).filter(
      (row) => finite(row.step) && finite(row.value),
    );
    const filteredRows = (options.filteredSeries || []).filter(
      (row) => finite(row.step) && finite(row.value),
    );
    const secondaryFilteredRows = (
      options.secondaryFilteredSeries || []
    ).filter((row) => finite(row.step) && finite(row.value));
    const filteredByStep = new Map(
      filteredRows.map((row) => [row.step, row.value]),
    );
    const secondaryFilteredByStep = new Map(
      secondaryFilteredRows.map((row) => [row.step, row.value]),
    );
    svg.setAttribute(
      "aria-label",
      rows.length
        ? `${options.title}随训练步数变化，最新值 ${options.format(rows[rows.length - 1].value)}` +
          (secondaryRows.length
            ? `，${options.secondaryLabel || "第二序列"} ${options.secondaryFormat(secondaryRows[secondaryRows.length - 1].value)}`
            : "") +
          (filteredRows.length
            ? `，EMA 滤波 ${options.format(filteredRows[filteredRows.length - 1].value)}`
            : "")
        : `${options.title}尚无训练数据`,
    );
    if (!rows.length) {
      const empty = svgEl(
        "text",
        {
          x: W / 2,
          y: H / 2,
          "text-anchor": "middle",
          class: "empty-copy",
        },
        svg,
      );
      empty.textContent = "等待训练指标";
      return;
    }

    const margin = { left: 48, right: 18, top: 17, bottom: 28 };
    const plotW = Math.max(1, W - margin.left - margin.right);
    const plotH = Math.max(1, H - margin.top - margin.bottom);
    const xMin = 0;
    const xMax = Math.max(rows[rows.length - 1].step, rows[0].step, 1);
    const rawMax = Math.max(
      ...rows.map((row) => row.value),
      ...secondaryRows.map((row) => row.value),
      ...filteredRows.map((row) => row.value),
      ...secondaryFilteredRows.map((row) => row.value),
    );
    const yMax = options.fixedMax ?? niceMaximum(rawMax, options.minimumMax, options.step ?? 0.5);
    const xFor = (value) =>
      margin.left + ((value - xMin) / Math.max(1, xMax - xMin)) * plotW;
    const yFor = (value) =>
      margin.top + (1 - clamp(value, 0, yMax) / yMax) * plotH;

    const yTicks = 4;
    for (let index = 0; index <= yTicks; index += 1) {
      const value = (yMax * index) / yTicks;
      const y = yFor(value);
      svgEl(
        "line",
        {
          x1: margin.left,
          x2: W - margin.right,
          y1: y,
          y2: y,
          class: "grid-line",
        },
        svg,
      );
      const label = svgEl(
        "text",
        {
          x: margin.left - 8,
          y: y + 3.5,
          "text-anchor": "end",
          class: "axis-label",
        },
        svg,
      );
      label.textContent = options.yFormat(value);
    }

    const xTicks = W < 430 ? 3 : 4;
    for (let index = 0; index <= xTicks; index += 1) {
      const value = (xMax * index) / xTicks;
      const x = xFor(value);
      const label = svgEl(
        "text",
        {
          x,
          y: H - 8,
          "text-anchor": index === 0 ? "start" : index === xTicks ? "end" : "middle",
          class: "axis-label",
        },
        svg,
      );
      label.textContent = stepLabel(value);
    }

    for (const span of options.stageSpans || []) {
      const boundary = span?.start_step;
      if (!finite(boundary) || boundary <= 0 || boundary > xMax) continue;
      const x = xFor(boundary);
      svgEl(
        "line",
        {
          x1: x,
          x2: x,
          y1: margin.top,
          y2: H - margin.bottom,
          class: "stage-boundary",
          stroke: stageColor(span.index),
        },
        svg,
      );
    }

    const defs = svgEl("defs", {}, svg);
    const gradientId = `${svgId}-gradient`;
    const gradient = svgEl(
      "linearGradient",
      { id: gradientId, x1: "0", y1: "0", x2: "0", y2: "1" },
      defs,
    );
    svgEl("stop", { offset: "0%", "stop-color": options.color, "stop-opacity": 0.34 }, gradient);
    svgEl("stop", { offset: "100%", "stop-color": options.color, "stop-opacity": 0 }, gradient);

    const coords = rows.map((row) => [xFor(row.step), yFor(row.value)]);
    const linePath = coords
      .map(([x, y], index) => `${index ? "L" : "M"}${x.toFixed(2)},${y.toFixed(2)}`)
      .join(" ");
    const baseline = margin.top + plotH;
    const areaPath = `${linePath} L${coords[coords.length - 1][0].toFixed(2)},${baseline.toFixed(2)} L${coords[0][0].toFixed(2)},${baseline.toFixed(2)} Z`;

    if (secondaryRows.length) {
      const secondaryCoords = secondaryRows.map((row) => [
        xFor(row.step),
        yFor(row.value),
      ]);
      let secondaryPath = `M${secondaryCoords[0][0].toFixed(2)},${secondaryCoords[0][1].toFixed(2)}`;
      for (let index = 1; index < secondaryCoords.length; index += 1) {
        const previousY = secondaryCoords[index - 1][1];
        const [currentX, currentY] = secondaryCoords[index];
        if (options.secondaryStep) {
          secondaryPath += ` L${currentX.toFixed(2)},${previousY.toFixed(2)}`;
        }
        secondaryPath += ` L${currentX.toFixed(2)},${currentY.toFixed(2)}`;
      }
      svgEl(
        "path",
        {
          d: secondaryPath,
          stroke: options.secondaryColor || "#9a7130",
          class: "secondary-line",
        },
        svg,
      );
    }

    svgEl("path", { d: areaPath, fill: `url(#${gradientId})`, class: "series-area" }, svg);
    svgEl(
      "path",
      {
        d: linePath,
        stroke: options.color,
        class: "series-line",
      },
      svg,
    );

    if (secondaryFilteredRows.length) {
      const coordinates = secondaryFilteredRows.map((row) => [
        xFor(row.step),
        yFor(row.value),
      ]);
      const path = coordinates
        .map(
          ([x, y], index) =>
            `${index ? "L" : "M"}${x.toFixed(2)},${y.toFixed(2)}`,
        )
        .join(" ");
      svgEl(
        "path",
        {
          d: path,
          stroke: options.secondaryColor || "#9a7130",
          class: "filtered-line",
        },
        svg,
      );
    }

    if (filteredRows.length) {
      const coordinates = filteredRows.map((row) => [
        xFor(row.step),
        yFor(row.value),
      ]);
      const path = coordinates
        .map(
          ([x, y], index) =>
            `${index ? "L" : "M"}${x.toFixed(2)},${y.toFixed(2)}`,
        )
        .join(" ");
      svgEl(
        "path",
        {
          d: path,
          stroke: options.color,
          class: "filtered-line",
        },
        svg,
      );
    }

    if (rows.length <= 28) {
      coords.forEach(([x, y], index) => {
        svgEl(
          "circle",
          {
            cx: x,
            cy: y,
            r: 2.8,
            fill: options.color,
            class: "series-dot",
            "aria-hidden": "true",
            "data-index": index,
          },
          svg,
        );
      });
    }

    const filteredEnd = filteredRows[filteredRows.length - 1];
    const [lastX, lastY] = filteredEnd
      ? [xFor(filteredEnd.step), yFor(filteredEnd.value)]
      : coords[coords.length - 1];
    svgEl(
      "circle",
      {
        cx: lastX,
        cy: lastY,
        r: 4.3,
        fill: options.color,
        class: "end-dot",
      },
      svg,
    );

    const crosshair = svgEl(
      "line",
      {
        x1: 0,
        x2: 0,
        y1: margin.top,
        y2: H - margin.bottom,
        class: "crosshair",
        visibility: "hidden",
      },
      svg,
    );
    const hoverDot = svgEl(
      "circle",
      {
        r: 4,
        fill: options.color,
        stroke: "#fffdf8",
        "stroke-width": 2,
        visibility: "hidden",
      },
      svg,
    );

    svg.addEventListener("pointermove", (event) => {
      const rect = svg.getBoundingClientRect();
      const px = ((event.clientX - rect.left) / Math.max(rect.width, 1)) * W;
      const normalized = clamp((px - margin.left) / plotW, 0, 1);
      const targetStep = xMin + normalized * (xMax - xMin);
      let nearestIndex = 0;
      let nearestDistance = Infinity;
      rows.forEach((row, index) => {
        const distance = Math.abs(row.step - targetStep);
        if (distance < nearestDistance) {
          nearestDistance = distance;
          nearestIndex = index;
        }
      });
      const row = rows[nearestIndex];
      const [x, y] = coords[nearestIndex];
      crosshair.setAttribute("x1", x);
      crosshair.setAttribute("x2", x);
      crosshair.setAttribute("visibility", "visible");
      hoverDot.setAttribute("cx", x);
      hoverDot.setAttribute("cy", y);
      hoverDot.setAttribute("visibility", "visible");
      tooltip.hidden = false;
      const stagePrefix =
        typeof row.stage_label === "string" ? `${row.stage_label} · ` : "";
      tooltip.innerHTML =
        `<span>${stagePrefix}${stepLabel(row.step)} global steps` +
        `${finite(row.update) ? ` · #${fmtNumber(row.update)}` : ""}</span>` +
        `<strong>${options.format(row.value)}</strong>` +
        (filteredByStep.has(row.step)
          ? `<span class="secondary-value">EMA 滤波 ` +
            `${options.format(filteredByStep.get(row.step))}</span>`
          : "") +
        (secondaryRows[nearestIndex]
          ? `<span class="secondary-value">${options.secondaryLabel || "第二序列"} ` +
            `${options.secondaryFormat(secondaryRows[nearestIndex].value)}</span>`
          : "") +
        (secondaryFilteredByStep.has(row.step)
          ? `<span class="secondary-value">${options.secondaryFilteredLabel || "第二序列 EMA"} ` +
            `${options.secondaryFormat(secondaryFilteredByStep.get(row.step))}</span>`
          : "");
      const frameRect = frame.getBoundingClientRect();
      const localX = ((x / W) * rect.width) + (rect.left - frameRect.left);
      const tipWidth = tooltip.offsetWidth || 112;
      tooltip.style.left = `${clamp(localX + 12, 4, frameRect.width - tipWidth - 4)}px`;
      tooltip.style.top = `${clamp((event.clientY - frameRect.top) - 30, 4, frameRect.height - 62)}px`;
    });
    svg.addEventListener("pointerleave", () => {
      crosshair.setAttribute("visibility", "hidden");
      hoverDot.setAttribute("visibility", "hidden");
      tooltip.hidden = true;
    });
  }

  function renderCharts(history, stageSpans = []) {
    const rows = history || [];
    renderStageLegend(stageSpans);
    const anteSeries = rows.map((row) => ({
      step: row.step,
      update: row.update,
      value: row.ante,
    }));
    const winSeries = rows.map((row) => ({
      step: row.step,
      update: row.update,
      value: finite(row.win_rate) ? row.win_rate * 100 : null,
    }));
    const rndSeries = rows.map((row) => ({
      step: row.step,
      update: row.update,
      value: row.rounds,
    }));
    const maxScoreSeries = rows.map((row) => ({
      step: row.step,
      update: row.update,
      value: row.max_score,
    }));
    const finalScoreSeries = rows.map((row) => ({
      step: row.step,
      update: row.update,
      value: row.final_score,
    }));
    const tokenSeries = rows.map((row) => ({
      step: row.step,
      update: row.update,
      value: row.token_active_mean,
    }));
    const tokenBucketSeries = rows.map((row) => ({
      step: row.step,
      update: row.update,
      value: row.token_bucket_max,
    }));

    renderLineChart("anteChart", anteSeries, {
      title: "平均 Ante",
      color: "#c96442",
      filteredSeries: filteredSeries(anteSeries),
      stageSpans,
      minimumMax: 1.5,
      step: 0.5,
      yFormat: (value) => value.toFixed(1),
      format: (value) => value.toFixed(3),
    });
    renderLineChart("winChart", winSeries, {
      title: "训练胜率",
      color: "#6f8067",
      filteredSeries: filteredSeries(winSeries),
      stageSpans,
      fixedMax: 100,
      minimumMax: 100,
      yFormat: (value) => `${Math.round(value)}%`,
      format: (value) => `${value.toFixed(3)}%`,
    });
    renderLineChart("rndChart", rndSeries, {
      title: "平均 Rounds",
      color: "#a77b3a",
      filteredSeries: filteredSeries(rndSeries),
      stageSpans,
      minimumMax: 1.5,
      step: 0.5,
      yFormat: (value) => value.toFixed(1),
      format: (value) => value.toFixed(3),
    });
    renderLineChart("maxScoreChart", maxScoreSeries, {
      title: "历史最高分数",
      color: "#7a5c9e",
      filteredSeries: filteredSeries(maxScoreSeries),
      stageSpans,
      minimumMax: 100,
      yFormat: (value) => fmtCompact(value),
      format: (value) => fmtNumber(Math.round(value)),
    });
    renderLineChart("finalScoreChart", finalScoreSeries, {
      title: "平均终局分数",
      color: "#b35f78",
      filteredSeries: filteredSeries(finalScoreSeries),
      stageSpans,
      minimumMax: 100,
      yFormat: (value) => fmtCompact(value),
      format: (value) => fmtNumber(Math.round(value)),
    });
    renderLineChart("tokenChart", tokenSeries, {
      title: "有效 Token 均值与动态桶",
      color: "#55758a",
      filteredSeries: filteredSeries(tokenSeries),
      secondarySeries: tokenBucketSeries,
      secondaryFilteredSeries: filteredSeries(tokenBucketSeries),
      secondaryLabel: "使用桶",
      secondaryFilteredLabel: "使用桶 EMA",
      secondaryColor: "#a77b3a",
      secondaryStep: true,
      secondaryFormat: (value) => `${value.toFixed(0)} tokens`,
      minimumMax: 32,
      step: 16,
      yFormat: (value) => value.toFixed(0),
      format: (value) => value.toFixed(2),
    });

    const latest = rows.length ? rows[rows.length - 1] : null;
    const bucket = finite(latest?.token_bucket_max)
      ? Math.round(latest.token_bucket_max)
      : null;
    $("tokenChartValue").textContent =
      finite(latest?.token_active_mean) && bucket != null
        ? `${latest.token_active_mean.toFixed(1)} · B${bucket}`
        : "—";
    $("tokenChartNote").textContent =
      finite(latest?.token_active_p95) && finite(latest?.token_active_max)
        ? `P95 ${latest.token_active_p95.toFixed(0)} · 峰值 ${latest.token_active_max.toFixed(0)} · ` +
          `本 update 所需桶 ${finite(latest?.token_required_bucket_max) ? latest.token_required_bucket_max.toFixed(0) : "—"}`
        : "等待 Token 分桶数据";
  }

  function showError(message) {
    const banner = $("errorBanner");
    if (!message) {
      banner.hidden = true;
      banner.textContent = "";
      return;
    }
    banner.hidden = false;
    banner.textContent = message;
    setLiveStatus("error");
  }

  async function refresh() {
    if (state.inFlight || document.hidden) return;
    state.inFlight = true;
    const controller = new AbortController();
    const timeout = window.setTimeout(() => controller.abort(), FETCH_TIMEOUT_MS);
    try {
      const response = await fetch("/api/training", {
        cache: "no-store",
        signal: controller.signal,
      });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const data = await response.json();
      state.data = data;
      showError("");
      renderSummary(data);
      renderResources(data.system || {});
      renderCharts(data.history || [], data.stage_spans || []);
    } catch (error) {
      const message = error.name === "AbortError" ? "请求超时" : error.message;
      showError(`无法读取训练数据：${message}`);
    } finally {
      window.clearTimeout(timeout);
      state.inFlight = false;
    }
  }

  let resizeTimer = null;
  window.addEventListener("resize", () => {
    window.clearTimeout(resizeTimer);
    resizeTimer = window.setTimeout(() => {
      if (state.data) {
        renderCharts(state.data.history || [], state.data.stage_spans || []);
        renderSparkline($("gpuSpark"), state.gpuHistory, "#c96442", 100);
        renderSparkline($("cpuSpark"), state.cpuHistory, "#6f8067", 100);
      }
    }, 120);
  });

  refresh();
  state.pollTimer = window.setInterval(refresh, POLL_INTERVAL_MS);
})();
