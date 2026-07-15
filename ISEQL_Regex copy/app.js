/**
 * ISEQL Interval Workbench — Frontend Engine
 * Modernized with interactive SVG timeline, compound query execution, toast notifications, and builder integration.
 */

const API = window.location.origin;

const EXAMPLES = [
  "a DJ b",
  "a DJ (δ : 4) b",
  "a DJ (δ : 4, ε : 0) b",
  "a Bef (δ : 3) b",
  "a Bef (δ : 0) b",
  "o Before p",
  "c Meets d",
  "e Equals f",
  "g Starts h",
  "i Finishes j",
  "k Overlaps l",
  "m During n",
  "p After o",
  "d MetBy c",
  "n Contains m",
  "a · SP(δ:5) · b",
  "c · Meets · d",
  "k · Overlaps · l",
  "m · During · n",
];

let lastPairs = [];
let lastMatches = []; // For compound regex queries
let isRegexQuery = false;
let databaseIntervals = [];

const SIMPLE_SET = "EVENT";

document.addEventListener("DOMContentLoaded", () => {
  initTabs();
  initExamples();
  initQueryConsole();
  initDataTab();
  initTimeline();
  checkHealth();
  loadRelations();
  initSQLPanels();
});

// --- Tab Navigation ---
function initTabs() {
  document.querySelectorAll(".main-tabs .tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document
        .querySelectorAll(".main-tabs .tab-btn")
        .forEach((b) => b.classList.remove("active"));
      document
        .querySelectorAll(".tab-panel")
        .forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");

      const targetPanel = document.getElementById(`tab-${btn.dataset.tab}`);
      if (targetPanel) {
        targetPanel.classList.add("active");
      }

      if (btn.dataset.tab === "timeline") {
        drawTimeline();
      }
    });
  });
}

// --- Query Console Examples ---
function initExamples() {
  const container = document.getElementById("exampleChips");
  if (!container) return;
  container.innerHTML = "";

  EXAMPLES.forEach((ex) => {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = "op-chip";
    chip.style.width = "auto";
    chip.style.display = "inline-flex";
    chip.style.marginRight = "8px";
    chip.style.marginBottom = "8px";
    chip.textContent = ex;
    chip.addEventListener("click", () => {
      document.getElementById("iseqlQueryInput").value = ex;
      runQuery();
    });
    container.appendChild(chip);
  });
}

// --- Query Console Initialization ---
function initQueryConsole() {
  const runBtn = document.getElementById("runQueryBtn");
  const input = document.getElementById("iseqlQueryInput");

  if (runBtn) {
    runBtn.addEventListener("click", runQuery);
  }
  if (input) {
    input.addEventListener("keydown", (e) => {
      if (e.key === "Enter") runQuery();
    });
  }
}

// --- API Health & Metadata Loading ---
async function checkHealth() {
  const el = document.getElementById("apiStatus");
  if (!el) return;

  try {
    const res = await fetch(`${API}/api/health`);
    if (res.ok) {
      el.textContent = "Connected";
      el.className = "api-badge connected";
    } else {
      throw new Error();
    }
  } catch {
    el.textContent = "Server Offline";
    el.className = "api-badge error";
    showToast("Database server offline. Run npm start.", "error");
  }
}

async function loadRelations() {
  try {
    await fetch(`${API}/api/relations`);
    await loadIntervalsTable();
    await drawTimeline();
  } catch (e) {
    console.warn("Failed to refresh views", e);
  }
}

// --- Execute Queries ---
function setResultHeaders(headers) {
  const thead = document.querySelector("#pairsTable thead");
  if (!thead) return;

  thead.innerHTML = `<tr>${headers
    .map((header) => `<th>${escapeHtml(header)}</th>`)
    .join("")}</tr>`;
}

function getDisplayTimeBase(intervals) {
  const values = intervals
    .flatMap((iv) => [parseTime(iv.ts_start), parseTime(iv.ts_end)])
    .filter(Number.isFinite);
  if (!values.length) return null;
  return values.some((value) => value > 1e6) ? Math.min(...values) : null;
}

function formatDisplayTime(value, base) {
  const parsed = parseTime(value);
  if (!Number.isFinite(parsed)) return String(value ?? "");
  const display = base === null ? parsed : parsed - base;
  return Number.isInteger(display) ? String(display) : display.toFixed(3);
}

function formatDisplayRange(interval, base) {
  return `${formatDisplayTime(interval.ts_start, base)}→${formatDisplayTime(interval.ts_end, base)}`;
}

async function runQuery() {
  const query = document.getElementById("iseqlQueryInput").value.trim();
  const notation = document.getElementById("queryNotation");
  const explanation = document.getElementById("queryExplanation");
  const tbody = document.querySelector("#pairsTable tbody");

  if (!query) return;

  const binaryJoinPattern = /^\w+\s+\w+\s*(?:\([^)]*\))?\s+\w+$/i;
  const cardinalityJoinPattern = /^\w+\s*\^\s*\([^)]*\)\s+\w+\s+\w+$/i;
  const isCompound =
    !binaryJoinPattern.test(query) && !cardinalityJoinPattern.test(query);

  try {
    const url = isCompound ? `${API}/api/query-regex` : `${API}/api/query`;
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Query failed");

    isRegexQuery = isCompound;
    notation.textContent = data.notation || "";
    explanation.textContent = data.explanation || "";

    const sqlQueryDisplay = document.getElementById("sqlQueryDisplay");
    if (sqlQueryDisplay) {
      sqlQueryDisplay.textContent = data.sql || "-- No SQL generated";
    }

    tbody.innerHTML = "";

    if (isCompound) {
      setResultHeaders(["Match", "Events", "", "Ts → Te"]);
      lastMatches = data.matches || [];
      lastPairs = []; // Clear binary pairs
      const timeBase = getDisplayTimeBase(lastMatches.flatMap((m) => m.intervals || []));

      if (!lastMatches.length) {
        tbody.innerHTML =
          '<tr><td colspan="4">No matching patterns found</td></tr>';
      } else {
        lastMatches.forEach((m, idx) => {
          const tr = document.createElement("tr");
          tr.className = "timeline-match-row";
          tr.dataset.matchIdx = idx;

          const chainLabels = m.intervals
            .map(
              (iv) =>
                `${escapeHtml(iv.label || iv.pred)} [${iv.ts_start}–${iv.ts_end}]`,
            )
            .join(" · ");
          const detail = m.intervals
            .map((iv) => formatDisplayRange(iv, timeBase))
            .join(" | ");

          tr.innerHTML = `
                        <td>Match ${idx + 1}</td>
                        <td colspan="2">${chainLabels}</td>
                        <td>${detail}</td>
                    `;

          // Highlight match on hover
          tr.addEventListener("mouseenter", () => highlightTimelineMatch(idx));
          tr.addEventListener("mouseleave", () => resetTimelineHighlight());

          tbody.appendChild(tr);
        });
      }
      showToast(`Found ${lastMatches.length} matching event sequence(s)`);
    } else {
      setResultHeaders(["Pair", "Left", "Right", "Ts → Te"]);
      lastPairs = data.pairs || [];
      lastMatches = []; // Clear regex matches
      const timeBase = getDisplayTimeBase(
        lastPairs.flatMap((p) => [p.left, p.right]),
      );

      if (!lastPairs.length) {
        tbody.innerHTML = '<tr><td colspan="4">No matching pairs</td></tr>';
      } else {
        lastPairs.forEach((p, idx) => {
          const tr = document.createElement("tr");
          tr.className = "timeline-pair-row";
          tr.dataset.pairIdx = idx;
          tr.innerHTML = `
                        <td>${escapeHtml(p.label)}</td>
                        <td>${escapeHtml(p.left.label || p.left.pred)} [${p.left.ts_start}–${p.left.ts_end}]</td>
                        <td>${escapeHtml(p.right.label || p.right.pred)} [${p.right.ts_start}–${p.right.ts_end}]</td>
                        <td>${formatDisplayRange(p.left, timeBase)} | ${formatDisplayRange(p.right, timeBase)}</td>
                    `;

          tr.addEventListener("mouseenter", () => highlightTimelinePair(idx));
          tr.addEventListener("mouseleave", () => resetTimelineHighlight());

          tbody.appendChild(tr);
        });
      }
      showToast(`Join returned ${lastPairs.length} matching pair(s)`);
    }

    // Switch to query console tab to show results if query was manually run there
    document.getElementById("tab-btn-query").click();

    // Redraw timeline with highlights
    drawTimeline();
  } catch (e) {
    notation.innerHTML = `<span style="color:var(--accent-red)">Error: ${e.message}</span>`;
    explanation.textContent =
      "Verify the syntax matches the ISEQL specification.";
    tbody.innerHTML =
      '<tr><td colspan="4" style="color:var(--accent-red)">Query error</td></tr>';
    showToast(e.message, "error");
  }
}

// --- Visual Event Model Builder Hook ---
window.executeBuilderQuery = async function (query) {
  document.getElementById("iseqlQueryInput").value = query;
  await runQuery();

  // Jump user to timeline view to see their visual query results
  document.getElementById("tab-btn-timeline").click();
};

// --- Data Tab & CRUD Operations ---
function initDataTab() {

  const resetBtn = document.getElementById("resetDemo");
  if (resetBtn) {
    resetBtn.addEventListener("click", async () => {
      if (
        !confirm(
          "Are you sure you want to reset the database to the single-stream event demo?",
        )
      )
        return;
      try {
        const res = await fetch(`${API}/api/reset-demo`, { method: "POST" });
        if (res.ok) {
          showToast("Demo data restored successfully");
          loadRelations();
        } else throw new Error();
      } catch {
        showToast("Failed to reset demo data", "error");
      }
    });
  }

  const form = document.getElementById("addIntervalForm");
  if (form) {
    form.addEventListener("submit", async (e) => {
      e.preventDefault();
      const fd = new FormData(form);
      const body = Object.fromEntries(fd.entries());

      body.pred = String(body.pred || "").trim().toLowerCase();
      body.label = body.pred;
      body.relation_set = SIMPLE_SET;
      delete body.arg2;

      try {
        const res = await fetch(`${API}/api/intervals`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(body),
        });

        if (res.ok) {
          form.reset();
          showToast("Interval successfully inserted into database");
          loadRelations();
        } else {
          const err = await res.json();
          throw new Error(err.error || "Failed to insert");
        }
      } catch (e) {
        showToast(e.message, "error");
      }
    });
  }
}

async function loadIntervalsTable() {
  const url = `${API}/api/intervals`;
  const tbody = document.querySelector("#intervalsTable tbody");
  if (!tbody) return;

  try {
    const res = await fetch(url);
    databaseIntervals = await res.json();

    tbody.innerHTML = databaseIntervals
      .map(
        (r) => `
            <tr>
                <td><strong>${escapeHtml(r.pred || r.label || "")}</strong></td>
                <td>${escapeHtml(r.ts_start)}</td>
                <td>${escapeHtml(r.ts_end)}</td>
                <td>${escapeHtml(r.name || "")}</td>
                <td><button type="button" class="btn btn-secondary btn-sm" style="padding:4px 8px" data-del="${r.id}">✕</button></td>
            </tr>
        `,
      )
      .join("");

    tbody.querySelectorAll("[data-del]").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const id = btn.dataset.del;
        try {
          const delRes = await fetch(`${API}/api/intervals/${id}`, {
            method: "DELETE",
          });
          if (delRes.ok) {
            showToast("Interval deleted");
            loadRelations();
          } else throw new Error();
        } catch {
          showToast("Failed to delete interval", "error");
        }
      });
    });
  } catch {
    tbody.innerHTML = '<tr><td colspan="5">Server offline</td></tr>';
  }
}

// --- Interactive SVG Timeline ---
function initTimeline() {
  const refresh = document.getElementById("refreshTimeline");
  if (refresh) {
    refresh.addEventListener("click", drawTimeline);
  }


}

// Global state for hovering/highlighting timeline elements
let currentHoveredMatchIdx = null;
let currentHoveredPairIdx = null;

async function drawTimeline() {
  const svg = document.getElementById("timelineSvg");
  if (!svg) return;

  // Clear SVG
  svg.innerHTML = "";

  let dbIntervals = [];
  try {
    dbIntervals = await (await fetch(`${API}/api/intervals`)).json();
    databaseIntervals = dbIntervals;
  } catch (e) {
    const text = document.createElementNS("http://www.w3.org/2000/svg", "text");
    text.setAttribute("x", 40);
    text.setAttribute("y", 60);
    text.setAttribute("fill", "var(--text-secondary)");
    text.textContent = "Offline — start backend server to view timeline";
    svg.appendChild(text);
    return;
  }

  // Single-stream view: all rows are events, not relation categories.
  const tracks = [
    {
      name: "events",
      intervals: dbIntervals,
      colorClass: "left",
    },
  ];

  // Pack intervals into non-overlapping lanes per track
  const packedTracks = [];
  let yCursor = 30;
  tracks.forEach((track) => {
    const sorted = [...track.intervals].sort(
      (a, b) => parseTime(a.ts_start) - parseTime(b.ts_start),
    );

    const laneEnds = [];
    const placed = sorted.map((row) => {
      const ts = parseTime(row.ts_start);
      const te = parseTime(row.ts_end);
      let lane = laneEnds.findIndex((end) => ts > end);
      if (lane === -1) {
        lane = laneEnds.length;
        laneEnds.push(te);
      } else {
        laneEnds[lane] = te;
      }
      return { row, ts, te, lane };
    });

    const laneCount = Math.max(1, laneEnds.length);
    const height = 24 + laneCount * 18;

    packedTracks.push({
      ...track,
      yOffset: yCursor,
      height,
      placed,
    });

    yCursor += height + 26;
  });

  // Calculate time bounds
  const allIntervals = packedTracks.flatMap((t) => t.intervals);
  const timePoints = allIntervals
    .flatMap((i) => {
      const ts = parseTime(i.ts_start);
      const te = parseTime(i.ts_end);
      return [ts, te];
    })
    .filter(Number.isFinite);

  const minT = timePoints.length ? Math.min(...timePoints) : 0;
  const maxT = timePoints.length ? Math.max(...timePoints) : 12;
  const axisMin = Math.floor(minT);
  const axisMax = Math.ceil(maxT);
  const timeRange = axisMax - axisMin || 1;

  const width = 900;
  const padding = 50;
  const scale = (t) =>
    padding + ((t - axisMin) / timeRange) * (width - padding * 2);

  const timelineHeight = yCursor + 10;
  svg.setAttribute("viewBox", `0 0 900 ${timelineHeight + 40}`);

  // Ticks & grid lines. Labels are normalized natural offsets from axisMin.
  const axisRange = axisMax - axisMin;
  let step = 1;
  if (axisRange > 20) step = 5;
  if (axisRange > 60) step = 10;
  if (axisRange > 120) step = 20;
  if (axisRange > 300) step = 50;
  for (let t = axisMin; t <= axisMax; t += step) {
    const x = scale(t);
    const grid = document.createElementNS(
      "http://www.w3.org/2000/svg",
      "line",
    );
    grid.setAttribute("class", "axis-tick");
    grid.setAttribute("x1", x);
    grid.setAttribute("y1", 15);
    grid.setAttribute("x2", x);
    grid.setAttribute("y2", timelineHeight);
    grid.setAttribute("stroke-dasharray", "4 4");
    svg.appendChild(grid);
    const label = document.createElementNS(
      "http://www.w3.org/2000/svg",
      "text",
    );
    label.setAttribute("class", "axis-label");
    label.setAttribute("x", x);
    label.setAttribute("y", timelineHeight + 20);
    label.setAttribute("text-anchor", "middle");
    label.textContent = String(t - axisMin);
    svg.appendChild(label);
  }

  // Base Axis line
  const axis = document.createElementNS("http://www.w3.org/2000/svg", "line");
  axis.setAttribute("class", "axis-line");
  axis.setAttribute("x1", padding);
  axis.setAttribute("y1", timelineHeight);
  axis.setAttribute("x2", width - padding);
  axis.setAttribute("y2", timelineHeight);
  svg.appendChild(axis);

  const hasActiveResult = isRegexQuery
    ? lastMatches.length > 0
    : lastPairs.length > 0;

  // Tracks & Intervals
  packedTracks.forEach((track) => {
    const title = document.createElementNS("http://www.w3.org/2000/svg", "text");
    title.setAttribute("class", "set-label");
    title.setAttribute("x", padding);
    title.setAttribute("y", track.yOffset);
    title.textContent = track.name;
    svg.appendChild(title);

    track.placed.forEach(({ row, ts, te, lane }) => {
      if (!Number.isFinite(ts) || !Number.isFinite(te)) return;
      const x1 = scale(ts);
      const x2 = scale(te);
      const w = Math.max(x2 - x1, 6);
      const y = track.yOffset + 10 + lane * 18;

      const isHighlighted = isIntervalHighlighted(row.id);
      const dimClass = hasActiveResult && !isHighlighted ? " dimmed" : "";

      const bar = document.createElementNS("http://www.w3.org/2000/svg", "rect");
      bar.setAttribute(
        "class",
        `interval-bar ${track.colorClass}${isHighlighted ? " highlighted" : ""}${dimClass}`,
      );
      bar.setAttribute("x", x1);
      bar.setAttribute("y", y);
      bar.setAttribute("width", w);
      bar.setAttribute("height", 14);
      bar.setAttribute("data-id", row.id);

      const text = document.createElementNS("http://www.w3.org/2000/svg", "text");
      text.setAttribute("class", `interval-label${hasActiveResult && !isHighlighted ? " dimmed" : ""}`);
      text.setAttribute("x", x1 + 4);
      text.setAttribute("y", y + 10);
      text.textContent = row.label || row.pred || row.id;

      bar.addEventListener("mousemove", (e) => {
        showTimelineTooltip(e, row);
      });
      bar.addEventListener("mouseleave", () => {
        hideTimelineTooltip();
      });

      svg.appendChild(bar);
      svg.appendChild(text);
    });
  });

  // Draw links / connecting traces if a compound match is hovered
  if (
    isRegexQuery &&
    currentHoveredMatchIdx !== null &&
    lastMatches[currentHoveredMatchIdx]
  ) {
    drawMatchSequenceLinks(lastMatches[currentHoveredMatchIdx], svg);
  }
}

// Parse custom datetime strings or generic floating point values.
// Date strings are represented in seconds so δ/ε parameters are also seconds.
function parseTime(t) {
  if (t == null || t === "") return NaN;
  const s = String(t).trim();
  const n = Number(s);
  if (Number.isFinite(n)) return n;
  const d = Date.parse(s.replace(" ", "T"));
  return Number.isNaN(d) ? NaN : d / 1000;
}

function isIntervalHighlighted(id) {
  const strId = String(id);

  if (isRegexQuery) {
    if (
      currentHoveredMatchIdx !== null &&
      lastMatches[currentHoveredMatchIdx]
    ) {
      return lastMatches[currentHoveredMatchIdx].intervals.some(
        (iv) => String(iv.id) === strId,
      );
    }
    return lastMatches.some((m) =>
      m.intervals.some((iv) => String(iv.id) === strId),
    );
  } else {
    if (currentHoveredPairIdx !== null && lastPairs[currentHoveredPairIdx]) {
      const p = lastPairs[currentHoveredPairIdx];
      return String(p.left.id) === strId || String(p.right.id) === strId;
    }
    return lastPairs.some(
      (p) => String(p.left.id) === strId || String(p.right.id) === strId,
    );
  }
}

// Draw dashed curves representing matching sequences on the timeline
function drawMatchSequenceLinks(match, svg) {
  const bars = Array.from(svg.querySelectorAll(".interval-bar"));

  // Collect coordinates of matched intervals
  const coords = [];
  match.intervals.forEach((iv) => {
    const bar = bars.find(
      (b) => String(b.getAttribute("data-id")) === String(iv.id),
    );
    if (bar) {
      const x = parseFloat(bar.getAttribute("x"));
      const y = parseFloat(bar.getAttribute("y"));
      const w = parseFloat(bar.getAttribute("width"));
      coords.push({ x: x + w / 2, y: y + 7 });
    }
  });

  // Draw connections between sequence steps
  for (let i = 0; i < coords.length - 1; i++) {
    const c1 = coords[i];
    const c2 = coords[i + 1];

    // Curved Bezier route
    const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
    const cx1 = c1.x;
    const cy1 = (c1.y + c2.y) / 2;
    const cx2 = c2.x;
    const cy2 = (c1.y + c2.y) / 2;

    path.setAttribute(
      "d",
      `M ${c1.x} ${c1.y} C ${cx1} ${cy1}, ${cx2} ${cy2}, ${c2.x} ${c2.y}`,
    );
    path.setAttribute("fill", "none");
    path.setAttribute("stroke", "var(--accent-green)");
    path.setAttribute("stroke-width", "1.5");
    path.setAttribute("stroke-dasharray", "5 3");
    path.setAttribute("opacity", "0.85");

    svg.appendChild(path);
  }
}

// Tooltip rendering inside SVG wrapper
function showTimelineTooltip(e, row) {
  const tooltip = document.getElementById("timelineTooltip");
  if (!tooltip) return;

  const svgWrapRect = document
    .getElementById("timelineSvgWrap")
    .getBoundingClientRect();
  const x = e.clientX - svgWrapRect.left + 15;
  const y = e.clientY - svgWrapRect.top + 15;

  tooltip.innerHTML = `
        <div class="tt-label">${escapeHtml(row.pred || row.label || row.id)}</div>
        <div class="tt-detail">Interval: [${escapeHtml(row.ts_start)} to ${escapeHtml(row.ts_end)}]</div>
        ${row.name ? `<div class="tt-detail">Name: <code>${escapeHtml(row.name)}</code></div>` : ""}
        ${row.notes ? `<div class="tt-detail" style="font-style:italic; margin-top:4px">${escapeHtml(row.notes)}</div>` : ""}
    `;

  tooltip.style.left = `${x}px`;
  tooltip.style.top = `${y}px`;
  tooltip.classList.add("visible");
}

function hideTimelineTooltip() {
  const tooltip = document.getElementById("timelineTooltip");
  if (tooltip) tooltip.classList.remove("visible");
}

// Match & Pair Hover callbacks
function highlightTimelineMatch(idx) {
  currentHoveredMatchIdx = idx;
  drawTimeline();
}

function highlightTimelinePair(idx) {
  currentHoveredPairIdx = idx;
  drawTimeline();
}

function resetTimelineHighlight() {
  currentHoveredMatchIdx = null;
  currentHoveredPairIdx = null;
  drawTimeline();
}

// --- Dynamic Toast System ---
function showToast(message, type = "success") {
  const container = document.getElementById("toastContainer");
  if (!container) return;

  const toast = document.createElement("div");
  toast.className = "toast" + (type === "error" ? " error" : "");
  toast.textContent = message;

  container.appendChild(toast);

  // Animate in
  setTimeout(() => toast.classList.add("visible"), 10);

  // Animate out
  setTimeout(() => {
    toast.classList.remove("visible");
    setTimeout(() => toast.remove(), 300);
  }, 4000);
}

// --- General HTML Helpers ---
function escapeHtml(s) {
  return String(s || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
}

function initSQLPanels() {
  // --- Visual Builder SQL Toggles ---
  const toggleSqlBuilderBtn = document.getElementById("toggleSqlBuilderBtn");
  const sqlBuilderPanel = document.getElementById("sqlBuilderPanel");
  const copySqlBuilderBtn = document.getElementById("copySqlBuilderBtn");
  const executeSqlBuilderBtn = document.getElementById("executeSqlBuilderBtn");
  const sqlBuilderDisplay = document.getElementById("sqlBuilderDisplay");

  if (toggleSqlBuilderBtn && sqlBuilderPanel) {
    toggleSqlBuilderBtn.addEventListener("click", () => {
      if (sqlBuilderPanel.style.display === "none") {
        sqlBuilderPanel.style.display = "block";
        toggleSqlBuilderBtn.textContent = "Hide Equivalent SQL";
      } else {
        sqlBuilderPanel.style.display = "none";
        toggleSqlBuilderBtn.textContent = "Show Equivalent SQL";
      }
    });
  }

  if (copySqlBuilderBtn && sqlBuilderDisplay) {
    copySqlBuilderBtn.addEventListener("click", () => {
      const sql = sqlBuilderDisplay.textContent;
      if (sql) {
        navigator.clipboard.writeText(sql);
        showToast("SQL query copied to clipboard");
      }
    });
  }

  if (executeSqlBuilderBtn && sqlBuilderDisplay) {
    executeSqlBuilderBtn.addEventListener("click", async () => {
      const sql = sqlBuilderDisplay.textContent;
      if (sql) {
        await executeSQLQuery(sql);
      }
    });
  }

  // --- Query Console SQL Toggles ---
  const toggleSqlQueryBtn = document.getElementById("toggleSqlQueryBtn");
  const sqlQueryPanel = document.getElementById("sqlQueryPanel");
  const copySqlQueryBtn = document.getElementById("copySqlQueryBtn");
  const executeSqlQueryBtn = document.getElementById("executeSqlQueryBtn");
  const sqlQueryDisplay = document.getElementById("sqlQueryDisplay");

  if (toggleSqlQueryBtn && sqlQueryPanel) {
    toggleSqlQueryBtn.addEventListener("click", () => {
      if (sqlQueryPanel.style.display === "none") {
        sqlQueryPanel.style.display = "block";
        toggleSqlQueryBtn.textContent = "Hide Equivalent SQL";
      } else {
        sqlQueryPanel.style.display = "none";
        toggleSqlQueryBtn.textContent = "Show Equivalent SQL";
      }
    });
  }

  if (copySqlQueryBtn && sqlQueryDisplay) {
    copySqlQueryBtn.addEventListener("click", () => {
      const sql = sqlQueryDisplay.textContent;
      if (sql) {
        navigator.clipboard.writeText(sql);
        showToast("SQL query copied to clipboard");
      }
    });
  }

  if (executeSqlQueryBtn && sqlQueryDisplay) {
    executeSqlQueryBtn.addEventListener("click", async () => {
      const sql = sqlQueryDisplay.textContent;
      if (sql) {
        await executeSQLQuery(sql);
      }
    });
  }
}

async function executeSQLQuery(sql) {
  try {
    const res = await fetch(`${API}/api/query-sql`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ sql }),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "SQL query execution failed");

    renderSqlResults(data.rows);
    showToast(`SQL query executed. Returned ${data.rows.length} row(s).`);

    // Switch user to Query Console tab so they can see the dynamic results grid
    document.getElementById("tab-btn-query").click();
  } catch (e) {
    showToast(e.message, "error");
  }
}

function renderSqlResults(rows) {
  const tbody = document.querySelector("#pairsTable tbody");
  const thead = document.querySelector("#pairsTable thead");
  const explanation = document.getElementById("queryExplanation");
  const notation = document.getElementById("queryNotation");

  if (!tbody || !thead) return;

  tbody.innerHTML = "";
  thead.innerHTML = "";

  if (explanation)
    explanation.textContent =
      "Executed raw SQL statement directly against SQLite database.";
  if (notation)
    notation.innerHTML = `<span style="color:var(--accent-cyan)">SQL Results Grid</span>`;

  if (!rows || rows.length === 0) {
    thead.innerHTML = "<tr><th>Result</th></tr>";
    tbody.innerHTML =
      "<tr><td>No matching rows returned from SQL query.</td></tr>";
    return;
  }

  const cols = Object.keys(rows[0]);

  // Render dynamic headers
  const trHead = document.createElement("tr");
  cols.forEach((col) => {
    const th = document.createElement("th");
    th.textContent = col;
    trHead.appendChild(th);
  });
  thead.appendChild(trHead);

  // Render data rows
  rows.forEach((row) => {
    const tr = document.createElement("tr");
    cols.forEach((col) => {
      const td = document.createElement("td");
      const val = row[col];
      td.textContent = val !== null && val !== undefined ? val : "NULL";
      tr.appendChild(td);
    });
    tbody.appendChild(tr);
  });
}
