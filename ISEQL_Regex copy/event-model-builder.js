/**
 * ISEQL Event Model Builder — graphical interface
 * Handles visual nodes, edges, snap-to-grid, templates, and live query generation.
 */

class EventModelBuilder {
  constructor() {
    this.nodes = [];
    this.edges = [];
    this.selectedNodeId = null;
    this.selectedEdgeId = null;

    this.currentTool = "select"; // 'select', 'connect', 'delete'
    this.activeOp = "SP"; // Default selected operator
    this.connectStartNodeId = null;

    this.dragNode = null;
    this.dragOffset = { x: 0, y: 0 };

    this.svg = document.getElementById("builderCanvas");
    this.canvasWrap = document.getElementById("builderCanvasWrap");
    this.emptyState = document.getElementById("canvasEmpty");
    this.generatedQueryDisplay = document.getElementById("generatedQuery");
    this.executeBtn = document.getElementById("executeGenerated");
    this.copyBtn = document.getElementById("copyQuery");

    this.predicates = "abcdefghijklmnopqrstuvwxyz".split("");

    this.init();
  }

  async init() {
    this.setupEventListeners();
    await this.loadPredicatesFromDb();
    this.render();
  }

  async loadPredicatesFromDb() {
    try {
      const res = await fetch(`${window.location.origin}/api/predicates`);
      if (res.ok) {
        const data = await res.json();
        if (data && data.length > 0) {
          this.predicates = [
            ...new Set([...data.map((d) => d.pred), ...this.predicates]),
          ];
        }
      }
    } catch (e) {
      console.warn("Failed to load database predicates, using defaults.", e);
    }
  }

  setupEventListeners() {
    // Toolbar tools
    const tools = {
      toolSelect: "select",
      toolConnect: "connect",
      toolDelete: "delete",
    };

    Object.entries(tools).forEach(([btnId, tool]) => {
      const btn = document.getElementById(btnId);
      if (btn) {
        btn.addEventListener("click", () => {
          if (tool === "delete") {
            if (this.selectedNodeId || this.selectedEdgeId) {
              this.deleteSelected();
            } else {
              this.setTool("delete", btnId);
            }
          } else {
            this.setTool(tool, btnId);
          }
        });
      }
    });

    // Sidebar operators
    document.querySelectorAll(".operator-list .op-chip").forEach((btn) => {
      btn.addEventListener("click", () => {
        document
          .querySelectorAll(".operator-list .op-chip")
          .forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        this.activeOp = btn.dataset.op;
        this.updateCanvasStatus();

        // If we select an operator, automatically switch to connect tool for better UX
        if (this.currentTool !== "connect") {
          this.setTool("connect", "toolConnect");
        }
      });
    });

    // Add Node button
    const addBtn = document.getElementById("addCustomEvent");
    if (addBtn) {
      addBtn.addEventListener("click", () => {
        this.addNodeAtCenter();
      });
    }

    // Canvas events
    this.svg.addEventListener("mousedown", (e) => this.onMouseDown(e));
    window.addEventListener("mousemove", (e) => this.onMouseMove(e));
    window.addEventListener("mouseup", () => this.onMouseUp());

    // Keyboard shortcuts
    window.addEventListener("keydown", (e) => {
      const tag = document.activeElement?.tagName;
      if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;

      if (e.key === "Delete" || e.key === "Backspace") {
        this.deleteSelected();
      }
      if (e.key.toLowerCase() === "n") {
        this.addNodeAtCenter();
      }
    });

    // Templates
    const templates = {
      "tpl-containment": "containment",
      "tpl-meets": "meets",
      "tpl-sequence": "sequence",
    };

    Object.entries(templates).forEach(([btnId, name]) => {
      const btn = document.getElementById(btnId);
      if (btn) {
        btn.addEventListener("click", () => {
          this.loadTemplate(name);
        });
      }
    });

    // Clear Canvas
    const clearBtn = document.getElementById("clearCanvas");
    if (clearBtn) {
      clearBtn.addEventListener("click", () => {
        if (confirm("Clear the entire canvas?")) {
          this.clear();
        }
      });
    }

    // Copy Query
    if (this.copyBtn) {
      this.copyBtn.addEventListener("click", () => {
        const query = this.generatedQueryDisplay.textContent;
        if (query) {
          navigator.clipboard.writeText(query);
          this.showToast("Query copied to clipboard");
        }
      });
    }

    // Execute Query
    if (this.executeBtn) {
      this.executeBtn.addEventListener("click", () => {
        const query = this.generatedQueryDisplay.textContent;
        if (query && window.executeBuilderQuery) {
          window.executeBuilderQuery(query);
        }
      });
    }

    // Default visual state on startup
    this.setTool("select", "toolSelect");
    const defaultOpBtn = document.getElementById("op-sp");
    if (defaultOpBtn) defaultOpBtn.classList.add("active");
    this.updateCanvasStatus();
  }

  setTool(tool, btnId) {
    this.currentTool = tool;
    document
      .querySelectorAll(".canvas-toolbar .canvas-tool-btn")
      .forEach((btn) => btn.classList.remove("active"));
    const activeBtn = document.getElementById(btnId);
    if (activeBtn) activeBtn.classList.add("active");

    // Reset connection status if switching out of connect
    if (tool !== "connect") {
      this.connectStartNodeId = null;
    }

    this.updateCanvasStatus();
    this.render();
  }

  updateCanvasStatus() {
    const status = document.getElementById("canvasStatus");
    if (!status) return;
    const tool = this.currentTool.toUpperCase();
    status.textContent = `Tool: ${tool} · Operator: ${this.activeOp} · Shortcuts: N add, Del remove`;
  }

  addNodeAtCenter() {
    const rect = this.svg.getBoundingClientRect();
    const x = Math.round(rect.width / 2 / 20) * 20;
    const y = Math.round(rect.height / 2 / 20) * 20;

    const id = "node_" + Date.now() + "_" + Math.floor(Math.random() * 100);
    const newNode = { id, x, y, predicate: "a", relationSet: "EVENT" };
    this.nodes.push(newNode);

    this.selectedNodeId = id;
    this.selectedEdgeId = null;

    this.render();
    // Open inline name editor immediately so user can type a custom name
    this.editNodePredicate(newNode);
  }

  clear() {
    this.nodes = [];
    this.edges = [];
    this.selectedNodeId = null;
    this.selectedEdgeId = null;
    this.connectStartNodeId = null;
    this.closePopover();
    this.updateQuery();
    this.render();
  }

  deleteSelected() {
    if (this.selectedNodeId) {
      // Delete node and its connected edges
      this.nodes = this.nodes.filter((n) => n.id !== this.selectedNodeId);
      this.edges = this.edges.filter(
        (e) => e.from !== this.selectedNodeId && e.to !== this.selectedNodeId,
      );
      this.selectedNodeId = null;
      this.updateQuery();
      this.render();
      this.showToast("Deleted node");
    } else if (this.selectedEdgeId) {
      this.edges = this.edges.filter((e) => e.id !== this.selectedEdgeId);
      this.selectedEdgeId = null;
      this.closePopover();
      this.updateQuery();
      this.render();
      this.showToast("Deleted connector");
    }
  }

  getMouseCoords(e) {
    const rect = this.svg.getBoundingClientRect();
    return {
      x: e.clientX - rect.left,
      y: e.clientY - rect.top,
    };
  }

  onMouseDown(e) {
    const coords = this.getMouseCoords(e);

    // Check if we clicked on a node
    const clickedNode = this.findNodeAt(coords.x, coords.y);
    if (clickedNode) {
      e.stopPropagation();

      if (this.currentTool === "connect") {
        if (!this.connectStartNodeId) {
          this.connectStartNodeId = clickedNode.id;
          this.render();
        } else {
          if (this.connectStartNodeId !== clickedNode.id) {
            // Create edge
            const id = "edge_" + Date.now();

            // Prevent duplicate edge in same direction
            const exists = this.edges.some(
              (eg) =>
                eg.from === this.connectStartNodeId && eg.to === clickedNode.id,
            );
            if (!exists) {
              this.edges.push({
                id,
                from: this.connectStartNodeId,
                to: clickedNode.id,
                operator: this.activeOp,
                params: {},
              });
              this.selectedEdgeId = id;
              this.selectedNodeId = null;
              this.updateQuery();
            } else {
              this.showToast("Connection already exists");
            }
          }
          this.connectStartNodeId = null;
          this.render();
        }
      } else if (this.currentTool === "delete") {
        this.selectedNodeId = clickedNode.id;
        this.deleteSelected();
      } else {
        // Select tool or drag
        this.selectedNodeId = clickedNode.id;
        this.selectedEdgeId = null;
        this.dragNode = clickedNode;
        this.dragOffset.x = coords.x - clickedNode.x;
        this.dragOffset.y = coords.y - clickedNode.y;
        this.closePopover();
        this.render();
      }
      return;
    }

    // Click on empty canvas just deselects
    // (node creation is explicit via "+ Add Event Node" or keyboard N)
    // Existing deselect logic
    this.selectedNodeId = null;
    this.selectedEdgeId = null;
    this.connectStartNodeId = null;
    this.closePopover();
    this.render();
  }
  onMouseMove(e) {
    const coords = this.getMouseCoords(e);
    this.mouseCoords = coords;

    if (this.dragNode && this.currentTool === "select") {
      let rawX = coords.x - this.dragOffset.x;
      let rawY = coords.y - this.dragOffset.y;

      // Snap to 20px grid
      const snap = 20;
      this.dragNode.x = Math.max(80, Math.round(rawX / snap) * snap);
      this.dragNode.y = Math.max(40, Math.round(rawY / snap) * snap);

      this.render();
    } else if (this.currentTool === "connect" && this.connectStartNodeId) {
      this.render();
    }
  }

  onMouseUp() {
    if (this.dragNode) {
      this.dragNode = null;
      this.updateQuery();
    }
  }

  findNodeAt(x, y) {
    // Find if coordinates are inside any node (120x50 rectangle centered at node.x, node.y)
    return this.nodes.find((n) => {
      return x >= n.x - 60 && x <= n.x + 60 && y >= n.y - 25 && y <= n.y + 25;
    });
  }

  getNodeEdgePoint(fromNode, toNode, isStart) {
    // Compute direction vector
    const dx = toNode.x - fromNode.x;
    const dy = toNode.y - fromNode.y;
    const len = Math.hypot(dx, dy);
    if (len === 0) return { x: fromNode.x, y: fromNode.y };
    const ux = dx / len;
    const uy = dy / len;

    // Node rectangle half-dimensions (width=120, height=50)
    const halfW = 60;
    const halfH = 25;

    // Determine intersection distance based on which side is hit first
    // Use parametric line intersection with rectangle sides
    const tx = halfW / Math.abs(ux);
    const ty = halfH / Math.abs(uy);
    // Choose the smaller t to stay within rectangle bounds
    const t = Math.min(tx, ty);

    if (isStart) {
      return { x: fromNode.x + ux * t, y: fromNode.y + uy * t };
    } else {
      // Back off a bit for arrowhead (8px)
      return { x: toNode.x - ux * (t + 8), y: toNode.y - uy * (t + 8) };
    }
  }

  async updateQuery() {
    if (this.nodes.length === 0) {
      this.generatedQueryDisplay.textContent = "";
      this.generatedQueryDisplay.classList.remove("has-query");
      this.executeBtn.disabled = true;
      const sqlBuilderDisplay = document.getElementById("sqlBuilderDisplay");
      if (sqlBuilderDisplay) sqlBuilderDisplay.textContent = "";
      return;
    }

    try {
      const res = await fetch(`${window.location.origin}/api/build-query`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          nodes: this.nodes.map((n) => ({
            id: n.id,
            predicate: n.predicate,
            relationSet: n.relationSet,
          })),
          edges: this.edges.map((e) => ({
            from: e.from,
            to: e.to,
            operator: e.operator,
            params: e.params,
          })),
        }),
      });

      const data = await res.json();
      if (res.ok) {
        this.generatedQueryDisplay.textContent = data.query || "";
        this.generatedQueryDisplay.classList.toggle("has-query", Boolean(data.query));
        this.executeBtn.disabled = !data.query;

        const sqlBuilderDisplay = document.getElementById("sqlBuilderDisplay");
        if (sqlBuilderDisplay) {
          sqlBuilderDisplay.textContent = data.sql || "-- No SQL generated";
        }
      } else {
        throw new Error(data.error || "Failed to build query");
      }
    } catch (e) {
      const msg = `Error: ${e.message || "Failed to build query"}`;
      this.generatedQueryDisplay.textContent = msg;
      this.generatedQueryDisplay.classList.remove("has-query");
      this.executeBtn.disabled = true;
      const sqlBuilderDisplay = document.getElementById("sqlBuilderDisplay");
      if (sqlBuilderDisplay) sqlBuilderDisplay.textContent = "-- SQL unavailable (API error)";
      this.showToast(msg, "error");
      console.error("Failed to update generated query", e);
    }
  }

  loadTemplate(name) {
    this.clear();

    if (name === "containment") {
      this.nodes = [
        { id: "n1", x: 200, y: 240, predicate: "n", relationSet: "EVENT" },
        { id: "n2", x: 380, y: 140, predicate: "m", relationSet: "EVENT" },
        { id: "n3", x: 560, y: 240, predicate: "p", relationSet: "EVENT" },
      ];
      this.edges = [
        { id: "e1", from: "n2", to: "n1", operator: "During", params: {} },
        { id: "e2", from: "n1", to: "n3", operator: "Bef", params: {} },
      ];
      this.showToast("Loaded single-stream containment template");
    } else if (name === "meets") {
      this.nodes = [
        { id: "n1", x: 250, y: 200, predicate: "c", relationSet: "EVENT" },
        { id: "n2", x: 550, y: 200, predicate: "d", relationSet: "EVENT" },
      ];
      this.edges = [
        {
          id: "e1",
          from: "n1",
          to: "n2",
          operator: "Bef",
          params: { delta: 0 },
        },
      ];
      this.showToast("Loaded c → d (Meets) template");
    } else if (name === "sequence") {
      this.nodes = [
        { id: "n1", x: 150, y: 200, predicate: "a", relationSet: "EVENT" },
        { id: "n2", x: 340, y: 200, predicate: "b", relationSet: "EVENT" },
        { id: "n3", x: 530, y: 200, predicate: "q", relationSet: "EVENT" },
        { id: "n4", x: 720, y: 200, predicate: "r", relationSet: "EVENT" },
      ];
      this.edges = [
        { id: "e1", from: "n1", to: "n2", operator: "SP", params: {} },
        { id: "e2", from: "n2", to: "n3", operator: "Bef", params: {} },
        { id: "e3", from: "n3", to: "n4", operator: "Bef", params: {} },
      ];
      this.showToast("Loaded a → b → q → r sequence template");
    }

    this.updateQuery();
    this.render();
  }

  render() {
    // Toggle empty state overlay
    if (this.nodes.length === 0) {
      this.emptyState.style.display = "flex";
    } else {
      this.emptyState.style.display = "none";
    }

    // Remove existing dynamic SVG elements (nodes, edges, markers, temp elements)
    const toRemove = this.svg.querySelectorAll(
      ".event-node, .edge-group, .temp-line",
    );
    toRemove.forEach((el) => el.remove());

    // Render edges first so they sit below nodes visually
    this.edges.forEach((edge) => this.renderEdge(edge));

    // Render temp edge if connecting and mouse coords exist
    if (
      this.currentTool === "connect" &&
      this.connectStartNodeId &&
      this.mouseCoords
    ) {
      const startNode = this.nodes.find(
        (n) => n.id === this.connectStartNodeId,
      );
      if (startNode) {
        const tempLine = document.createElementNS(
          "http://www.w3.org/2000/svg",
          "line",
        );
        tempLine.setAttribute("class", "temp-edge temp-line");
        tempLine.setAttribute("x1", startNode.x);
        tempLine.setAttribute("y1", startNode.y);
        tempLine.setAttribute("x2", this.mouseCoords.x);
        tempLine.setAttribute("y2", this.mouseCoords.y);
        this.svg.appendChild(tempLine);
      }
    }

    // Render nodes
    this.nodes.forEach((node) => this.renderNode(node));
  }

  renderNode(node) {
    const isConnectingStart = node.id === this.connectStartNodeId;
    const g = document.createElementNS("http://www.w3.org/2000/svg", "g");
    g.setAttribute(
      "class",
      "event-node" +
        (node.id === this.selectedNodeId ? " selected" : "") +
        (isConnectingStart ? " connecting-start" : ""),
    );
    g.setAttribute("transform", `translate(${node.x}, ${node.y})`);

    // Body (120x50 rect)
    const rect = document.createElementNS("http://www.w3.org/2000/svg", "rect");
    rect.setAttribute("class", "event-node-body");
    rect.setAttribute("x", -60);
    rect.setAttribute("y", -25);
    rect.setAttribute("width", 120);
    rect.setAttribute("height", 50);

    // Main Label
    const label = document.createElementNS(
      "http://www.w3.org/2000/svg",
      "text",
    );
    label.setAttribute("class", "node-label");
    label.setAttribute("y", -2);
    label.textContent = node.predicate;

    g.appendChild(rect);
    g.appendChild(label);

    // Double click to edit event name
    g.addEventListener("dblclick", (e) => {
      e.stopPropagation();
      this.editNodePredicate(node);
    });

    this.svg.appendChild(g);
  }

  editNodePredicate(node) {
    const currentPredicate = node.predicate;

    // Create an autocomplete datalist if it doesn't exist
    let datalist = document.getElementById("predicates-list");
    if (!datalist) {
      datalist = document.createElement("datalist");
      datalist.id = "predicates-list";
      document.body.appendChild(datalist);
    }
    datalist.innerHTML = this.predicates
      .map((p) => `<option value="${p}"></option>`)
      .join("");

    const input = document.createElement("input");
    input.type = "text";
    input.setAttribute("list", "predicates-list");
    input.className = "select-input";
    input.style.position = "absolute";
    input.style.left = `${node.x - 60}px`;
    input.style.top = `${node.y - 15}px`;
    input.style.width = "120px";
    input.style.zIndex = 1000;
    input.value = "";
    input.placeholder = currentPredicate;

    const finishEdit = () => {
      const val = input.value.trim();
      if (val) {
        node.predicate = val;
        if (!this.predicates.includes(val)) {
          this.predicates.push(val);
        }
        this.updateQuery();
      }
      this.render();
      input.remove();
    };

    input.addEventListener("change", finishEdit);
    input.addEventListener("blur", finishEdit);
    input.addEventListener("keydown", (e) => {
      if (e.key === "Enter") {
        finishEdit();
      }
      if (e.key === "Escape") {
        input.value = "";
        finishEdit();
      }
    });

    this.canvasWrap.appendChild(input);
    input.focus();
    input.select();
  }

  renderEdge(edge) {
    const fromNode = this.nodes.find((n) => n.id === edge.from);
    const toNode = this.nodes.find((n) => n.id === edge.to);
    if (!fromNode || !toNode) return;

    const pts = this.getNodeEdgePoint(fromNode, toNode, false);
    const startPts = this.getNodeEdgePoint(fromNode, toNode, true);

    const g = document.createElementNS("http://www.w3.org/2000/svg", "g");
    g.setAttribute("class", "edge-group");

    // Clamp points to SVG viewbox to avoid drawing outside canvas
    const svgRect = this.svg.getBoundingClientRect();
    const clamp = (val, min, max) => Math.min(Math.max(val, min), max);
    const sx = clamp(startPts.x, 0, svgRect.width);
    const sy = clamp(startPts.y, 0, svgRect.height);
    const ex = clamp(pts.x, 0, svgRect.width);
    const ey = clamp(pts.y, 0, svgRect.height);

    // Main path line
    const path = document.createElementNS("http://www.w3.org/2000/svg", "path");
    path.setAttribute(
      "class",
      "edge-line" + (edge.id === this.selectedEdgeId ? " highlighted" : ""),
    );
    path.setAttribute("d", `M ${sx} ${sy} L ${ex} ${ey}`);
    path.setAttribute("marker-end", "url(#arrowhead)");
    g.appendChild(path);

    // Interactive invisible wide line for easier clicking
    const pathInteractive = document.createElementNS(
      "http://www.w3.org/2000/svg",
      "path",
    );
    pathInteractive.setAttribute("d", `M ${sx} ${sy} L ${ex} ${ey}`);
    pathInteractive.setAttribute("stroke", "transparent");
    pathInteractive.setAttribute("stroke-width", 15);
    pathInteractive.setAttribute("fill", "none");
    pathInteractive.setAttribute("cursor", "pointer");

    pathInteractive.addEventListener("click", (e) => {
      e.stopPropagation();
      if (this.currentTool === "delete") {
        this.selectedEdgeId = edge.id;
        this.deleteSelected();
      } else {
        this.selectedEdgeId = edge.id;
        this.selectedNodeId = null;
        this.render();
        const coords = this.getMouseCoords(e);
        this.showPopover(edge, coords.x, coords.y);
      }
    });

    g.appendChild(pathInteractive);

    // Chip in the middle
    const midX = (startPts.x + pts.x) / 2;
    const midY = (startPts.y + pts.y) / 2;

    const chipG = document.createElementNS("http://www.w3.org/2000/svg", "g");
    chipG.setAttribute("transform", `translate(${midX}, ${midY})`);

    // Operator Name & Parameter format
    const paramSummary = this.formatParamsSummary(edge.params);

    const chipBg = document.createElementNS(
      "http://www.w3.org/2000/svg",
      "rect",
    );
    chipBg.setAttribute("class", "edge-label-bg");
    chipBg.setAttribute("x", -30);
    chipBg.setAttribute("y", -10);
    chipBg.setAttribute("width", 60);
    chipBg.setAttribute("height", 20);

    const chipText = document.createElementNS(
      "http://www.w3.org/2000/svg",
      "text",
    );
    chipText.setAttribute("class", "edge-label");
    chipText.setAttribute("y", 1);
    chipText.textContent = edge.operator;

    chipG.appendChild(chipBg);
    chipG.appendChild(chipText);

    if (paramSummary) {
      const paramText = document.createElementNS(
        "http://www.w3.org/2000/svg",
        "text",
      );
      paramText.setAttribute("class", "edge-params");
      paramText.setAttribute("y", 20);
      paramText.textContent = paramSummary;
      chipG.appendChild(paramText);
    }

    // Event listeners on chip
    chipBg.addEventListener("click", (e) => {
      e.stopPropagation();
      this.selectedEdgeId = edge.id;
      this.selectedNodeId = null;
      this.render();
      const coords = this.getMouseCoords(e);
      this.showPopover(edge, coords.x, coords.y);
    });

    chipText.addEventListener("click", (e) => {
      e.stopPropagation();
      this.selectedEdgeId = edge.id;
      this.selectedNodeId = null;
      this.render();
      const coords = this.getMouseCoords(e);
      this.showPopover(edge, coords.x, coords.y);
    });

    g.appendChild(chipG);
    this.svg.appendChild(g);
  }

  formatParamsSummary(params) {
    if (!params || Object.keys(params).length === 0) return "";
    const summary = [];
    const greek = { zeta: "ζ", eta: "η", delta: "δ", epsilon: "ε", rho: "ρ" };

    for (const [k, v] of Object.entries(params)) {
      if (v === undefined || v === null || v === Infinity || v === "") continue;
      summary.push(`${greek[k] || k}:${v}`);
    }
    return summary.join(", ");
  }

  showPopover(edge, x, y) {
    this.closePopover();

    const popover = document.createElement("div");
    popover.className = "param-popover";
    popover.id = "activePopover";

    // Calculate position relative to the canvas wrap
    const svgRect = this.svg.getBoundingClientRect();
    const wrapRect = this.canvasWrap.getBoundingClientRect();

    // Offset
    const left = x + (svgRect.left - wrapRect.left) + 10;
    const top = y + (svgRect.top - wrapRect.top) - 80;

    popover.style.left = `${Math.max(10, Math.min(left, wrapRect.width - 250))}px`;
    popover.style.top = `${Math.max(10, Math.min(top, wrapRect.height - 300))}px`;

    const params = edge.params || {};
    const zetaVal = params.zeta !== undefined ? params.zeta : "<=";
    const etaVal = params.eta !== undefined ? params.eta : "<=";
    const deltaVal =
      params.delta !== undefined && params.delta !== Infinity
        ? params.delta
        : "";
    const deltaInf = params.delta === undefined || params.delta === Infinity;
    const epsilonVal =
      params.epsilon !== undefined && params.epsilon !== Infinity
        ? params.epsilon
        : "";
    const epsilonInf =
      params.epsilon === undefined || params.epsilon === Infinity;
    const rhoVal = params.rho !== undefined ? params.rho : 0;

    popover.innerHTML = `
            <h4>Configure ${edge.operator} params</h4>
            <div class="param-row">
                <label>ζ</label>
                <select id="popZeta">
                    <option value="<" ${zetaVal === "<" ? "selected" : ""}>&lt;</option>
                    <option value="<=" ${zetaVal === "<=" ? "selected" : ""}>&le;</option>
                </select>
            </div>
            <div class="param-row">
                <label>η</label>
                <select id="popEta">
                    <option value="<" ${etaVal === "<" ? "selected" : ""}>&lt;</option>
                    <option value="<=" ${etaVal === "<=" ? "selected" : ""}>&le;</option>
                </select>
            </div>
            <div class="param-row">
                <label>δ</label>
                <input type="number" id="popDelta" value="${deltaVal}" min="0" step="1" ${deltaInf ? "disabled" : ""} style="flex:2">
                <label style="width:auto; margin-left:5px; font-size:11px"><input type="checkbox" id="popDeltaInf" ${deltaInf ? "checked" : ""}> ∞</label>
            </div>
            <div class="param-row">
                <label>ε</label>
                <input type="number" id="popEpsilon" value="${epsilonVal}" min="0" step="1" ${epsilonInf ? "disabled" : ""} style="flex:2">
                <label style="width:auto; margin-left:5px; font-size:11px"><input type="checkbox" id="popEpsilonInf" ${epsilonInf ? "checked" : ""}> ∞</label>
            </div>
            <div class="param-row">
                <label>ρ</label>
                <input type="number" id="popRho" value="${rhoVal}" min="0" step="0.1">
            </div>
            <div style="display:flex; gap:6px; margin-top:12px">
                <button type="button" class="btn btn-secondary btn-sm" id="popCancel" style="flex:1; padding:6px">Cancel</button>
                <button type="button" class="btn btn-primary btn-sm" id="popSave" style="flex:1; padding:6px">Apply</button>
            </div>
        `;

    this.canvasWrap.appendChild(popover);

    // Listeners for Infinite checkboxes
    const dCheck = document.getElementById("popDeltaInf");
    const dInput = document.getElementById("popDelta");
    dCheck.addEventListener("change", () => {
      dInput.disabled = dCheck.checked;
      if (dCheck.checked) dInput.value = "";
    });

    const eCheck = document.getElementById("popEpsilonInf");
    const eInput = document.getElementById("popEpsilon");
    eCheck.addEventListener("change", () => {
      eInput.disabled = eCheck.checked;
      if (eCheck.checked) eInput.value = "";
    });

    document.getElementById("popCancel").addEventListener("click", () => {
      this.closePopover();
    });

    document.getElementById("popSave").addEventListener("click", () => {
      const updated = {};
      updated.zeta = document.getElementById("popZeta").value;
      updated.eta = document.getElementById("popEta").value;

      const dInf = document.getElementById("popDeltaInf").checked;
      updated.delta = dInf
        ? Infinity
        : parseInt(document.getElementById("popDelta").value) || 0;

      const eInf = document.getElementById("popEpsilonInf").checked;
      updated.epsilon = eInf
        ? Infinity
        : parseInt(document.getElementById("popEpsilon").value) || 0;

      updated.rho = parseFloat(document.getElementById("popRho").value) || 0;

      edge.params = updated;
      this.updateQuery();
      this.closePopover();
      this.render();
      this.showToast("Updated operator parameters");
    });
  }

  closePopover() {
    const existing = document.getElementById("activePopover");
    if (existing) existing.remove();
  }

  showToast(message) {
    const container = document.getElementById("toastContainer");
    if (!container) return;

    const toast = document.createElement("div");
    toast.className = "toast";
    toast.textContent = message;

    container.appendChild(toast);

    setTimeout(() => {
      toast.classList.add("visible");
    }, 10);

    setTimeout(() => {
      toast.classList.remove("visible");
      setTimeout(() => toast.remove(), 300);
    }, 3000);
  }
}

// Instantiate on load
let builderInstance = null;
document.addEventListener("DOMContentLoaded", () => {
  builderInstance = new EventModelBuilder();
});
