/**
 * ISEQL Interval Query Engine
 * Implements Allen-style interval relations: SP, EF, Bef, LOJ, DJ
 * with parameters ζ, η, δ, ε, ρ (defaults from lecture slides).
 *
 * Also provides ISEQL Regex support:
 *   parseISEQLRegex  — parse compound regex expressions
 *   evaluateRegex    — execute regex ASTs against interval data
 *   generateRegexNotation — produce formal notation from AST
 *   buildRegexFromModel   — convert visual graph to regex string
 */

const DEFAULT_PARAMS = {
  zeta: "<=", // ζ
  eta: "<=", // η
  delta: Infinity,
  epsilon: Infinity,
  rho: 0,
};

const OP_ALIASES = {
  SP: "SP",
  EF: "EF",
  BEF: "Bef",
  BEFORE: "Before",
  LOJ: "LOJ",
  OVERLAPS: "Overlaps",
  DJ: "DJ",
  DURING: "During",
  MEETS: "Meets",
  EQUALS: "Equals",
  EQ: "Equals",
  STARTS: "Starts",
  FINISHES: "Finishes",
  AFTER: "After",
  METBY: "MetBy",
  "MET-BY": "MetBy",
  OVERLAPPEDBY: "OverlappedBy",
  "OVERLAPPED-BY": "OverlappedBy",
  CONTAINS: "Contains",
  STARTEDBY: "StartedBy",
  "STARTED-BY": "StartedBy",
  FINISHEDBY: "FinishedBy",
  "FINISHED-BY": "FinishedBy",
};

function parseTime(value) {
  if (value == null || value === "") return NaN;
  if (typeof value === "number") return value;
  const s = String(value).trim();
  if (/^\d+(\.\d+)?$/.test(s)) return parseFloat(s);
  const t = Date.parse(s.replace(" ", "T"));
  return Number.isNaN(t) ? NaN : t / 1000;
}

function compare(a, op, b) {
  switch (op) {
    case "<":
      return a < b;
    case "<=":
      return a <= b;
    case ">":
      return a > b;
    case ">=":
      return a >= b;
    case "=":
      return a === b;
    case "!=":
      return a !== b;
    default:
      return a <= b;
  }
}

function parseParamValue(raw) {
  const v = String(raw).trim();
  if (v === "∞" || v.toLowerCase() === "inf" || v.toLowerCase() === "infinity")
    return Infinity;
  if (/^[<>]=?$/.test(v)) return v;
  const n = parseFloat(v);
  return Number.isNaN(n) ? v : n;
}

function parseISEQLQuery(input) {
  const q = input.trim().replace(/\s+/g, " ");
  if (!q) throw new Error("Empty query");

  const cardMatch = q.match(
    /^(\w+)\s*\^\s*\(\s*([<>=!]+)\s*(\d+)\s*\)\s+(\w+)\s+(\w+)$/i,
  );
  if (cardMatch) {
    return {
      type: "join",
      left: cardMatch[1],
      right: cardMatch[5],
      operator: OP_ALIASES[cardMatch[4].toUpperCase()] || cardMatch[4],
      params: {},
      cardinality: { op: cardMatch[2], k: parseInt(cardMatch[3], 10) },
    };
  }

  const patterns = [
    /^(\w+)\s+(\w+)\s*\(([^)]+)\)\s+(\w+)$/i,
    /^(\w+)\s+(\w+)\s+(\w+)$/i,
  ];

  for (const pattern of patterns) {
    const m = q.match(pattern);
    if (!m) continue;
    if (m.length === 5) {
      const opKey = m[2].toUpperCase();
      const op = OP_ALIASES[opKey] || m[2];
      return {
        type: "join",
        left: m[1],
        right: m[4],
        operator: op,
        params: parseParamList(m[3]),
      };
    }
    if (m.length === 4) {
      const opKey = m[2].toUpperCase();
      const op = OP_ALIASES[opKey] || m[2];
      return {
        type: "join",
        left: m[1],
        right: m[3],
        operator: op,
        params: {},
      };
    }
  }

  throw new Error(`Could not parse ISEQL query: ${input}`);
}

function parseParamList(text) {
  const params = {};
  const parts = text
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);
  const map = {
    ζ: "zeta",
    zeta: "zeta",
    η: "eta",
    eta: "eta",
    δ: "delta",
    delta: "delta",
    ε: "epsilon",
    epsilon: "epsilon",
    ρ: "rho",
    rho: "rho",
  };
  const allowed = new Set(Object.keys(DEFAULT_PARAMS));
  for (const part of parts) {
    const m = part.match(/^([^\s:]+)\s*:\s*(.+)$/);
    if (!m) continue;
    const rawKey = m[1].trim();
    const canonical = map[rawKey] || rawKey.toLowerCase();
    if (!allowed.has(canonical)) continue;
    params[canonical] = parseParamValue(m[2]);
  }
  return params;
}

function intervalRow(row) {
  const ts = parseTime(row.ts_start);
  const te = parseTime(row.ts_end);
  return { ...row, Ts: ts, Te: te, duration: te - ts + 1 };
}

function mergeParams(custom, operator) {
  const p = { ...DEFAULT_PARAMS, ...custom };
  if (operator === "Bef" && custom.zeta === undefined) {
    p.zeta = p.delta === 0 ? "<=" : "<";
  }
  if (
    operator === "LOJ" &&
    custom.zeta === undefined &&
    custom.eta === undefined
  ) {
    p.zeta = "<";
    p.eta = "<";
  }
  return p;
}

function satisfiesSP(r, s, p) {
  const { zeta, delta, rho } = p;
  return (
    compare(r.Ts - rho, zeta, s.Ts) &&
    s.Ts < r.Te + rho &&
    s.Ts - r.Ts <= delta + rho
  );
}

function satisfiesEF(r, s, p) {
  const { eta, epsilon, rho } = p;
  return (
    r.Ts - rho < s.Te &&
    compare(s.Te, eta, r.Te + rho) &&
    r.Te - s.Te <= epsilon + rho
  );
}

function satisfiesBef(r, s, p) {
  const { zeta, delta, rho } = p;
  const c1 = compare(r.Te, zeta, s.Ts + rho);
  const gap = s.Ts - r.Te;
  if (delta === 0) return c1 && gap >= 0 - rho && gap <= 0 + rho;
  return c1 && gap <= delta + rho;
}

function satisfiesLOJ(r, s, p) {
  const { zeta, eta, delta, epsilon, rho } = p;
  return (
    compare(r.Ts - rho, zeta, s.Ts) &&
    s.Ts < r.Te + rho &&
    s.Ts - rho < r.Te &&
    compare(r.Te, eta, s.Te + rho) &&
    s.Ts - r.Ts <= delta + rho &&
    s.Te - r.Te <= epsilon + rho
  );
}

function satisfiesDJ(r, s, p) {
  const { zeta, eta, delta, epsilon, rho } = p;
  return (
    compare(s.Ts - rho, zeta, r.Ts) &&
    compare(r.Te, eta, s.Te + rho) &&
    r.Ts - s.Ts <= delta + rho &&
    s.Te - r.Te <= epsilon + rho
  );
}

function closeEnough(a, b, rho = 0) {
  return Math.abs(a - b) <= rho;
}

function strictlyBefore(a, b, rho = 0) {
  return a < b + rho && !closeEnough(a, b, rho);
}

function satisfiesBefore(r, s, p) {
  return strictlyBefore(r.Te, s.Ts, p.rho);
}

function satisfiesMeets(r, s, p) {
  return closeEnough(r.Te, s.Ts, p.rho);
}

function satisfiesEquals(r, s, p) {
  return closeEnough(r.Ts, s.Ts, p.rho) && closeEnough(r.Te, s.Te, p.rho);
}

function satisfiesStarts(r, s, p) {
  return closeEnough(r.Ts, s.Ts, p.rho) && strictlyBefore(r.Te, s.Te, p.rho);
}

function satisfiesFinishes(r, s, p) {
  return strictlyBefore(s.Ts, r.Ts, p.rho) && closeEnough(r.Te, s.Te, p.rho);
}

function satisfiesOverlaps(r, s, p) {
  return (
    strictlyBefore(r.Ts, s.Ts, p.rho) &&
    strictlyBefore(s.Ts, r.Te, p.rho) &&
    strictlyBefore(r.Te, s.Te, p.rho)
  );
}

function satisfiesDuring(r, s, p) {
  return strictlyBefore(s.Ts, r.Ts, p.rho) && strictlyBefore(r.Te, s.Te, p.rho);
}

function evaluatePair(r, s, operator, params) {
  const p = mergeParams(params || {}, operator);
  switch (operator) {
    case "SP":
      return satisfiesSP(r, s, p);
    case "EF":
      return satisfiesEF(r, s, p);
    case "Bef":
      return satisfiesBef(r, s, p);
    case "LOJ":
      return satisfiesLOJ(r, s, p);
    case "DJ":
      return satisfiesDJ(r, s, p);
    case "Before":
      return satisfiesBefore(r, s, p);
    case "Meets":
      return satisfiesMeets(r, s, p);
    case "Equals":
      return satisfiesEquals(r, s, p);
    case "Starts":
      return satisfiesStarts(r, s, p);
    case "Finishes":
      return satisfiesFinishes(r, s, p);
    case "Overlaps":
      return satisfiesOverlaps(r, s, p);
    case "During":
      return satisfiesDuring(r, s, p);
    case "After":
      return satisfiesBefore(s, r, p);
    case "MetBy":
      return satisfiesMeets(s, r, p);
    case "OverlappedBy":
      return satisfiesOverlaps(s, r, p);
    case "Contains":
      return satisfiesDuring(s, r, p);
    case "StartedBy":
      return satisfiesStarts(s, r, p);
    case "FinishedBy":
      return satisfiesFinishes(s, r, p);
    default:
      throw new Error(`Unknown operator: ${operator}`);
  }
}

function executeJoin(
  leftIntervals,
  rightIntervals,
  operator,
  params,
  cardinality,
) {
  const pairs = [];
  for (const r of leftIntervals) {
    for (const s of rightIntervals) {
      if (evaluatePair(r, s, operator, params)) {
        const leftName = r.pred || r.label || r.id;
        const rightName = s.pred || s.label || s.id;
        pairs.push({
          left: r,
          right: s,
          label: `<${leftName}[${r.ts_start},${r.ts_end}], ${rightName}[${s.ts_start},${s.ts_end}]>`,
        });
      }
    }
  }
  if (!cardinality) return pairs;
  const countByLeft = new Map();
  for (const p of pairs) {
    const key = p.left.id;
    countByLeft.set(key, (countByLeft.get(key) || 0) + 1);
  }
  const { op, k } = cardinality;
  return pairs.filter((p) => compare(countByLeft.get(p.left.id) || 0, op, k));
}

function formatResultSet(pairs, ast) {
  const labels = pairs.map((p) => p.label);
  const unique = [...new Set(labels)];
  return {
    ast,
    count: pairs.length,
    pairs,
    notation: `${ast.left} ${ast.operator}${formatParams(ast.params)} ${ast.right} = { ${unique.join(", ")} }`,
    explanation: describeQuery(ast),
  };
}

function formatParams(params) {
  if (!params || Object.keys(params).length === 0) return "";
  const greek = { zeta: "ζ", eta: "η", delta: "δ", epsilon: "ε", rho: "ρ" };
  const parts = [];
  for (const [k, v] of Object.entries(params)) {
    if (DEFAULT_PARAMS[k] === v || v === Infinity) continue;
    parts.push(`${greek[k] || k}: ${v}`);
  }
  return parts.length ? ` (${parts.join(", ")})` : "";
}

function describeQuery(ast) {
  const desc = {
    SP: "Start Preceding: r starts before/at s starts; δ bounds the start gap.",
    EF: "End Following: s ends before/at r ends; ε bounds the end gap.",
    Bef: "Parameterized Before: r ends before/at s starts; δ bounds the gap, δ=0 means MEETS.",
    LOJ: "Parameterized Left Overlap: r starts before/at s and ends before/at s; δ and ε bound both gaps.",
    DJ: "Parameterized During: r is contained within s; δ and ε bound start/end slack.",
    Before: "Allen BEFORE: r ends strictly before s starts.",
    Meets: "Allen MEETS: r ends exactly when s starts.",
    Equals: "Allen EQUALS: r and s share the same start and end.",
    Starts: "Allen STARTS: r and s start together, and r ends before s.",
    Finishes: "Allen FINISHES: r starts after s, and both end together.",
    Overlaps: "Allen OVERLAPS: r starts before s, then r ends inside s.",
    During: "Allen DURING: r starts after s starts and ends before s ends.",
    After: "Allen AFTER: inverse of BEFORE.",
    MetBy: "Allen MET-BY: inverse of MEETS.",
    OverlappedBy: "Allen OVERLAPPED-BY: inverse of OVERLAPS.",
    Contains: "Allen CONTAINS: inverse of DURING.",
    StartedBy: "Allen STARTED-BY: inverse of STARTS.",
    FinishedBy: "Allen FINISHED-BY: inverse of FINISHES.",
  };
  return desc[ast.operator] || "Interval join";
}

/* ================================================================
 * ISEQL Regex — compound interval-relation expressions
 * ================================================================ */

const KNOWN_OPERATORS = new Set([
  "SP",
  "EF",
  "Bef",
  "BEF",
  "BEFORE",
  "LOJ",
  "DJ",
  "DURING",
  "MEETS",
  "EQUALS",
  "EQ",
  "STARTS",
  "FINISHES",
  "OVERLAPS",
  "AFTER",
  "METBY",
  "OVERLAPPEDBY",
  "CONTAINS",
  "STARTEDBY",
  "FINISHEDBY",
]);

function tokenize(input) {
  const tokens = [];
  let i = 0;
  const src = input.trim();
  while (i < src.length) {
    if (/\s/.test(src[i])) {
      i++;
      continue;
    }
    if (src[i] === "·" || src[i] === "•" || src.charCodeAt(i) === 0xb7) {
      tokens.push({ type: "dot" });
      i++;
      continue;
    }
    if (src[i] === "(") {
      tokens.push({ type: "lparen" });
      i++;
      continue;
    }
    if (src[i] === ")") {
      tokens.push({ type: "rparen" });
      i++;
      continue;
    }
    if (src[i] === "|") {
      tokens.push({ type: "pipe" });
      i++;
      continue;
    }
    if (src[i] === "*") {
      tokens.push({ type: "star" });
      i++;
      continue;
    }
    if (src[i] === '"' || src[i] === "'") {
      const quote = src[i++];
      let word = "";
      while (i < src.length && src[i] !== quote) {
        if (src[i] === "\\" && i + 1 < src.length) {
          word += src[i + 1];
          i += 2;
        } else {
          word += src[i];
          i++;
        }
      }
      if (i < src.length) i++;
      tokens.push({ type: "event", value: word });
      continue;
    }
    if (/[A-Za-z_]/.test(src[i])) {
      let word = "";
      while (i < src.length && /[A-Za-z0-9_]/.test(src[i])) {
        word += src[i];
        i++;
      }
      const upperWord = word.toUpperCase();
      if (KNOWN_OPERATORS.has(word) || KNOWN_OPERATORS.has(upperWord)) {
        const opName = OP_ALIASES[upperWord] || word;
        let params = {};
        const ahead = src.substring(i).trimStart();
        if (ahead.startsWith("(")) {
          const absStart = i + src.substring(i).search(/\S/) + 1;
          let depth = 1,
            j = absStart;
          while (j < src.length && depth > 0) {
            if (src[j] === "(") depth++;
            if (src[j] === ")") depth--;
            j++;
          }
          params = parseParamList(src.substring(absStart, j - 1));
          i = j;
        }
        tokens.push({ type: "operator", name: opName, params });
      } else {
        tokens.push({ type: "event", value: word });
      }
      continue;
    }
    i++;
  }
  return tokens;
}

function parseISEQLRegex(input) {
  if (!input || !input.trim()) throw new Error("Empty regex expression");
  const tokens = tokenize(input);
  if (tokens.length === 0) throw new Error("Empty regex expression");
  let pos = 0;
  function peek() {
    return tokens[pos] || null;
  }
  function advance() {
    return tokens[pos++];
  }
  function expect(type) {
    const t = advance();
    if (!t || t.type !== type)
      throw new Error(
        `Expected ${type} but got ${t ? t.type : "end of input"}`,
      );
    return t;
  }
  function parseExpr() {
    return parseAlt();
  }
  function parseAlt() {
    let left = parseSeq();
    while (peek() && peek().type === "pipe") {
      advance();
      left = { type: "alternation", options: [left, parseSeq()] };
    }
    return left;
  }
  function parseSeq() {
    const steps = [];
    while (peek() && peek().type !== "pipe" && peek().type !== "rparen") {
      if (peek().type === "dot") {
        advance();
        continue;
      }
      steps.push(parseAtom());
    }
    if (steps.length === 0)
      throw new Error("Expected at least one element in sequence");
    return steps.length === 1 ? steps[0] : { type: "sequence", steps };
  }
  function parseAtom() {
    const t = peek();
    if (!t) throw new Error("Unexpected end of expression");
    if (t.type === "lparen") {
      advance();
      const inner = parseExpr();
      expect("rparen");
      if (peek() && peek().type === "star") {
        advance();
        return { type: "star", child: inner };
      }
      return inner;
    }
    if (t.type === "event") {
      advance();
      if (peek() && peek().type === "star") {
        advance();
        return { type: "star", child: { type: "event", predicate: t.value } };
      }
      return { type: "event", predicate: t.value };
    }
    if (t.type === "operator") {
      advance();
      return { type: "operator", name: t.name, params: t.params };
    }
    throw new Error(`Unexpected token: ${t.type}`);
  }
  const ast = parseExpr();
  if (pos < tokens.length)
    throw new Error(`Unexpected token at position ${pos}: ${tokens[pos].type}`);
  return ast;
}

function evaluateRegex(ast, relations, loadRelationFn) {
  if (typeof loadRelationFn !== "function")
    throw new Error("loadRelationFn is required");
  function evaluate(node) {
    if (node.type === "event") {
      const data = loadRelationFn(node.predicate);
      return data.map((iv) => ({
        intervals: [iv],
        pairs: [],
        lastInterval: iv,
      }));
    }
    if (node.type === "alternation") {
      const all = [];
      for (const opt of node.options) all.push(...evaluate(opt));
      return all;
    }
    if (node.type === "star") {
      const childTraces = evaluate(node.child);
      const result = [{ intervals: [], pairs: [], lastInterval: null }];
      result.push(...childTraces);
      return result;
    }
    if (node.type === "sequence") return evaluateSequence(node.steps);
    throw new Error(`Unknown AST node type: ${node.type}`);
  }
  function evaluateSequence(steps) {
    if (steps.length === 0) return [];
    let currentTraces = null;
    let pendingOp = null;
    for (const step of steps) {
      if (step.type === "operator") {
        pendingOp = step;
        continue;
      }
      const stepTraces = evaluate(step);
      if (currentTraces === null) {
        currentTraces = stepTraces;
        continue;
      }
      const opName = pendingOp ? pendingOp.name : "Bef";
      const opParams = pendingOp ? pendingOp.params : {};
      pendingOp = null;
      const nextTraces = [];
      for (const left of currentTraces) {
        if (!left.lastInterval) continue;
        for (const right of stepTraces) {
          if (!right.lastInterval) continue;
          if (
            evaluatePair(
              left.lastInterval,
              right.intervals[0],
              opName,
              opParams,
            )
          ) {
            nextTraces.push({
              intervals: [...left.intervals, ...right.intervals],
              pairs: [
                ...left.pairs,
                {
                  left: left.lastInterval,
                  right: right.intervals[0],
                  operator: opName,
                },
                ...right.pairs,
              ],
              lastInterval: right.lastInterval,
            });
          }
        }
      }
      currentTraces = nextTraces;
    }
    return currentTraces || [];
  }
  const traces = evaluate(ast);
  const matches = traces.map((t) => ({
    intervals: t.intervals,
    labels: t.intervals.map((iv) => iv.label || iv.pred || iv.id).join(" → "),
    pairs: t.pairs,
  }));
  const stepSummary = [];
  if (ast.type === "sequence") {
    for (const step of ast.steps) {
      if (step.type === "operator")
        stepSummary.push({ operator: step.name, params: step.params });
      else if (step.type === "event")
        stepSummary.push({ event: step.predicate });
    }
  }
  return { matches, matchCount: matches.length, steps: stepSummary };
}

function formatPredicate(pred) {
  if (!pred) return "";
  if (/^[A-Za-z_][A-Za-z0-9_]*$/.test(pred)) return pred;
  return `"${pred.replace(/"/g, '\\"')}"`;
}

function generateRegexNotation(ast) {
  if (!ast) return "";
  if (ast.type === "event") return formatPredicate(ast.predicate);
  if (ast.type === "operator") return ast.name + formatParams(ast.params);
  if (ast.type === "sequence")
    return ast.steps.map((s) => generateRegexNotation(s)).join(" · ");
  if (ast.type === "alternation")
    return `(${ast.options.map((o) => generateRegexNotation(o)).join(" | ")})`;
  if (ast.type === "star") {
    const inner = generateRegexNotation(ast.child);
    return ast.child.type === "sequence" || ast.child.type === "alternation"
      ? `(${inner})*`
      : `${inner}*`;
  }
  return String(ast);
}

function buildRegexFromModel(nodes, edges) {
  if (!nodes || nodes.length === 0)
    throw new Error("At least one node is required");
  if (!Array.isArray(nodes)) throw new Error("nodes must be an array");
  if (!Array.isArray(edges)) throw new Error("edges must be an array");

  const nodeMap = new Map();
  for (const n of nodes) nodeMap.set(n.id, n);

  const incoming = new Map();
  const outgoing = new Map();
  for (const n of nodes) {
    incoming.set(n.id, []);
    outgoing.set(n.id, []);
  }
  for (const e of edges) {
    if (!nodeMap.has(e.from) || !nodeMap.has(e.to)) continue;
    outgoing.get(e.from).push(e);
    incoming.get(e.to).push(e);
  }

  const roots = nodes.filter((n) => (incoming.get(n.id) || []).length === 0);
  if (roots.length === 0) roots.push(nodes[0]);

  function buildPaths(nodeId, visiting = new Set()) {
    const node = nodeMap.get(nodeId);
    if (!node) return [];

    const head = formatPredicate(node.predicate || node.relationSet || node.id);
    if (visiting.has(nodeId)) return [[head]];

    const nextVisiting = new Set(visiting);
    nextVisiting.add(nodeId);

    const outs = outgoing.get(nodeId) || [];
    if (outs.length === 0) return [[head]];

    const paths = [];
    for (const edge of outs) {
      const op = formatOperatorForRegex(edge.operator, edge.params);
      const childPaths = buildPaths(edge.to, nextVisiting);
      if (childPaths.length === 0) {
        paths.push([head]);
        continue;
      }
      for (const child of childPaths) {
        paths.push([head, op, ...child]);
      }
    }
    return paths;
  }

  const chains = [];
  for (const root of roots) {
    const paths = buildPaths(root.id);
    for (const p of paths) chains.push(p.join(" · "));
  }

  const unique = [...new Set(chains)].filter(Boolean);
  if (unique.length === 0) return formatPredicate(nodes[0].predicate || nodes[0].relationSet || nodes[0].id);
  return unique.length === 1 ? unique[0] : unique.map((c) => `(${c})`).join(" | ");
}

function formatOperatorForRegex(operator, params) {
  const opName = OP_ALIASES[operator.toUpperCase()] || operator;
  if (!params || Object.keys(params).length === 0) return opName;
  const greek = { zeta: "ζ", eta: "η", delta: "δ", epsilon: "ε", rho: "ρ" };
  const parts = [];
  for (const [k, v] of Object.entries(params)) {
    if (v === undefined || v === null || v === Infinity) continue;
    if (DEFAULT_PARAMS[k] === v) continue;
    parts.push(`${greek[k] || k}:${v}`);
  }
  return parts.length === 0 ? opName : `${opName}(${parts.join(", ")})`;
}

function sqlTimeExpr(alias, column) {
  const value = `${alias}.${column}`;
  return `(CASE WHEN ${value} NOT LIKE '%-%' THEN CAST(${value} AS REAL) ELSE strftime('%s', ${value}) END)`;
}

function generateSQLJoinCondition(alias1, alias2, operator, params) {
  const p = mergeParams(params || {}, operator);
  const delta = p.delta !== undefined ? p.delta : Infinity;
  const epsilon = p.epsilon !== undefined ? p.epsilon : Infinity;
  const rho = p.rho || 0;

  const r_start = sqlTimeExpr(alias1, "ts_start");
  const r_end = sqlTimeExpr(alias1, "ts_end");
  const s_start = sqlTimeExpr(alias2, "ts_start");
  const s_end = sqlTimeExpr(alias2, "ts_end");
  const eq = (a, b) => `ABS(${a} - ${b}) <= ${rho}`;
  const lt = (a, b) => `${a} < ${b}${rho ? ` + ${rho}` : ""} AND NOT (${eq(a, b)})`;

  switch (operator) {
    case "DJ":
    case "DURING": {
      let cond = `${r_start} >= ${s_start} AND ${r_end} <= ${s_end}`;
      if (delta !== Infinity)
        cond += ` AND (${r_start} - ${s_start}) <= ${delta}`;
      if (epsilon !== Infinity)
        cond += ` AND (${s_end} - ${r_end}) <= ${epsilon}`;
      return cond;
    }
    case "SP": {
      let cond = `${r_start} <= ${s_start} AND ${s_start} < ${r_end}`;
      if (delta !== Infinity)
        cond += ` AND (${s_start} - ${r_start}) <= ${delta}`;
      return cond;
    }
    case "EF": {
      let cond = `${r_start} < ${s_end} AND ${s_end} <= ${r_end}`;
      if (epsilon !== Infinity)
        cond += ` AND (${r_end} - ${s_end}) <= ${epsilon}`;
      return cond;
    }
    case "Bef":
    case "BEF":
    case "BEFORE": {
      const zeta = p.zeta || (delta === 0 ? "<=" : "<");
      let cond = `${r_end} ${zeta} ${s_start}`;
      if (delta !== Infinity)
        cond += ` AND (${s_start} - ${r_end}) <= ${delta}`;
      if (delta === 0) cond += ` AND (${s_start} - ${r_end}) >= 0`;
      return cond;
    }
    case "LOJ": {
      let cond = `${r_start} < ${s_start} AND ${s_start} < ${r_end} AND ${r_end} < ${s_end}`;
      if (delta !== Infinity)
        cond += ` AND (${s_start} - ${r_start}) <= ${delta}`;
      if (epsilon !== Infinity)
        cond += ` AND (${s_end} - ${r_end}) <= ${epsilon}`;
      return cond;
    }
    case "Before":
      return `(${lt(r_end, s_start)})`;
    case "Meets":
      return eq(r_end, s_start);
    case "Equals":
      return `${eq(r_start, s_start)} AND ${eq(r_end, s_end)}`;
    case "Starts":
      return `${eq(r_start, s_start)} AND (${lt(r_end, s_end)})`;
    case "Finishes":
      return `(${lt(s_start, r_start)}) AND ${eq(r_end, s_end)}`;
    case "Overlaps":
      return `(${lt(r_start, s_start)}) AND (${lt(s_start, r_end)}) AND (${lt(r_end, s_end)})`;
    case "During":
      return `(${lt(s_start, r_start)}) AND (${lt(r_end, s_end)})`;
    case "After":
      return `(${lt(s_end, r_start)})`;
    case "MetBy":
      return eq(s_end, r_start);
    case "OverlappedBy":
      return `(${lt(s_start, r_start)}) AND (${lt(r_start, s_end)}) AND (${lt(s_end, r_end)})`;
    case "Contains":
      return `(${lt(r_start, s_start)}) AND (${lt(s_end, r_end)})`;
    case "StartedBy":
      return `${eq(r_start, s_start)} AND (${lt(s_end, r_end)})`;
    case "FinishedBy":
      return `(${lt(r_start, s_start)}) AND ${eq(r_end, s_end)}`;
    default:
      throw new Error(`Unknown operator: ${operator}`);
  }
}

function sqlString(value) {
  return `'${String(value).replace(/'/g, "''")}'`;
}

function eventNameCondition(alias, eventName) {
  const value = sqlString(eventName);
  return `(${alias}.pred = ${value} OR ${alias}.label = ${value})`;
}

function generateSQLWhereClause(alias, node) {
  if (!node) return "1=1";
  if (node.type === "event") return eventNameCondition(alias, node.predicate);
  if (node.type === "alternation") {
    const opts = node.options.map((opt) => sqlString(opt.predicate)).join(", ");
    return `(${alias}.pred IN (${opts}) OR ${alias}.label IN (${opts}))`;
  }
  if (node.type === "star") {
    const child = node.child;
    if (child.type === "event") return `(${eventNameCondition(alias, child.predicate)} OR ${alias}.id IS NULL)`;
    return "1=1";
  }
  return "1=1";
}

function compileASTToSQL(ast) {
  if (!ast) return "";

  if (ast.type === "event") {
    return `SELECT * FROM intervals WHERE ${eventNameCondition("intervals", ast.predicate)};`;
  }

  if (ast.type === "join") {
    const cond = generateSQLJoinCondition("r", "s", ast.operator, ast.params);
    return `SELECT r.label AS r, r.ts_start AS r_start, r.ts_end AS r_end, s.label AS s, s.ts_start AS s_start, s.ts_end AS s_end FROM intervals r JOIN intervals s ON (${cond}) WHERE ${eventNameCondition("r", ast.left)} AND ${eventNameCondition("s", ast.right)};`;
  }

  if (ast.type === "sequence") {
    const events = [];
    const ops = [];
    for (const step of ast.steps) {
      if (step.type === "operator") ops.push(step);
      else events.push(step);
    }
    if (events.length === 0) return "";

    const selectParts = events.map((_, idx) => `t${idx}.label AS e${idx}`);
    let sql = `SELECT ${selectParts.join(", ")} FROM intervals t0`;

    for (let idx = 0; idx < events.length - 1; idx++) {
      const op = ops[idx] || { name: "Bef", params: {} };
      const cond = generateSQLJoinCondition(`t${idx}`, `t${idx + 1}`, op.name, op.params);
      sql += ` JOIN intervals t${idx + 1} ON (${cond})`;
    }

    const whereParts = events.map((event, idx) => generateSQLWhereClause(`t${idx}`, event));
    sql += ` WHERE ${whereParts.join(" AND ")};`;
    return sql;
  }

  if (ast.type === "alternation") {
    const parts = ast.options
      .map((opt) => compileASTToSQL(opt).replace(/;\s*$/, ""))
      .filter(Boolean);
    if (parts.length === 0) return "";
    return `${parts.join(" UNION ")};`;
  }

  if (ast.type === "star") return "";
  return "";
}

module.exports = {
  parseISEQLQuery,
  executeJoin,
  formatResultSet,
  intervalRow,
  parseISEQLRegex,
  evaluateRegex,
  generateRegexNotation,
  buildRegexFromModel,
  compileASTToSQL,
};
