/**
 * ISEQL Workbench API + SQLite
 * Run: npm install && npm start  →  http://localhost:3848
 */

const path = require("path");
const express = require("express");
const Database = require("better-sqlite3");
const {
  parseISEQLQuery,
  executeJoin,
  formatResultSet,
  intervalRow,
  parseISEQLRegex,
  evaluateRegex,
  generateRegexNotation,
  buildRegexFromModel,
  compileASTToSQL,
} = require("./iseql-engine");

const PORT = process.env.PORT || 3848;
const DB_PATH = path.join(__dirname, "iseql.db");
const EVENT_STREAM = "EVENT";

const app = express();
app.use(express.json());
app.use(express.static(__dirname));

const db = new Database(DB_PATH);

function initDb() {
  db.exec(`
        CREATE TABLE IF NOT EXISTS intervals (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            relation_set TEXT NOT NULL,
            label TEXT,
            pred TEXT,
            ts_start TEXT NOT NULL,
            ts_end TEXT NOT NULL,
            name TEXT,
            arg2 TEXT,
          notes TEXT
        );
        CREATE INDEX IF NOT EXISTS idx_intervals_set ON intervals(relation_set);
    `);

  // Migrate old 'arg1' column to 'name' if needed
  const cols = db.prepare("PRAGMA table_info(intervals)").all().map(c => c.name);
  if (cols.includes('arg1') && !cols.includes('name')) {
    db.exec('ALTER TABLE intervals RENAME COLUMN arg1 TO name');
  }

  const count = db.prepare("SELECT COUNT(*) AS c FROM intervals").get().c;
  const legacyCount = count
    ? db
        .prepare("SELECT COUNT(*) AS c FROM intervals WHERE relation_set != ? OR label != pred")
        .get(EVENT_STREAM).c
    : 0;
  if (count === 0 || legacyCount > 0) resetDatabase();
}

function resetDatabase() {
  db.exec("DELETE FROM intervals");
  seedDatabase();
}

function seedDatabase() {
  const insert = db.prepare(`
        INSERT INTO intervals (relation_set, label, pred, ts_start, ts_end, name, arg2, notes)
        VALUES (@relation_set, @label, @pred, @ts_start, @ts_end, @name, @arg2, @notes)
    `);

  const seed = db.transaction((rows) => {
    for (const row of rows) {
      insert.run({
        relation_set: EVENT_STREAM,
        label: row.event,
        pred: row.event,
        ts_start: String(row.start),
        ts_end: String(row.end),
        name: row.name || null,
        arg2: null,
        notes: row.notes || "Single event stream demo",
      });
    }
  });

  const rows = [
    // Dense a/b examples based on the original lecture shapes, but without R/S categories.
    ["a", 1, 5], ["a", 1, 10], ["a", 7, 11], ["a", 9, 10],
    ["b", 2, 2], ["b", 3, 12], ["b", 4, 5], ["b", 5, 6], ["b", 8, 9],

    // Exact Allen relation examples.
    ["c", 14, 18], ["d", 18, 22],       // c Meets d
    ["e", 24, 32], ["f", 24, 32],       // e Equals f
    ["g", 34, 38], ["h", 34, 44],       // g Starts h
    ["i", 48, 56], ["j", 42, 56],       // i Finishes j
    ["k", 58, 68], ["l", 64, 74],       // k Overlaps l
    ["m", 78, 84], ["n", 74, 90],       // m During n
    ["o", 94, 100], ["p", 106, 112],    // o Before p

    // More repeated event types for richer query results.
    ["a", 12, 18], ["a", 20, 26], ["a", 30, 36], ["a", 40, 48],
    ["b", 16, 24], ["b", 25, 34], ["b", 35, 44], ["b", 46, 54],
    ["q", 6, 13], ["q", 28, 33], ["q", 52, 59],
    ["r", 10, 16], ["r", 33, 39], ["r", 60, 70],
    ["s", 0, 3], ["s", 22, 27], ["s", 72, 80],
    ["t", 4, 9], ["t", 40, 46], ["t", 82, 88],
    ["u", 15, 15], ["u", 45, 45], ["u", 75, 75],
    ["v", 12, 20], ["w", 20, 28], ["x", 28, 36], ["y", 36, 44], ["z", 44, 52],
  ].map(([event, start, end]) => ({ event, start, end }));

  seed(rows);
  console.log(`Database seeded with ${rows.length} intervals in one EVENT stream.`);
}

function loadEvents(eventName) {
  return db
    .prepare(
      "SELECT * FROM intervals WHERE pred = ? OR label = ? ORDER BY CAST(ts_start AS REAL), id",
    )
    .all(eventName, eventName)
    .map(intervalRow);
}

function normalizeEventName(value) {
  const event = String(value || "").trim().toLowerCase();
  return event || "event";
}

app.get("/api/health", (req, res) => res.json({ ok: true, db: DB_PATH }));

app.get("/api/relations", (req, res) => {
  const count = db.prepare("SELECT COUNT(*) AS count FROM intervals").get().count;
  res.json([{ relation_set: EVENT_STREAM, count }]);
});

app.get("/api/intervals", (req, res) => {
  const event = req.query.event || req.query.set;
  const sql = event
    ? "SELECT * FROM intervals WHERE pred = ? OR label = ? ORDER BY CAST(ts_start AS REAL), id"
    : "SELECT * FROM intervals ORDER BY CAST(ts_start AS REAL), id";
  const rows = event
    ? db.prepare(sql).all(event, event)
    : db.prepare(sql).all();
  res.json(rows.map(intervalRow));
});

app.post("/api/intervals", (req, res) => {
  const { label, pred, ts_start, ts_end, name, notes } = req.body;
  if (!ts_start || !ts_end)
    return res.status(400).json({ error: "event, ts_start, ts_end required" });

  const event = normalizeEventName(pred || label);

  const info = db
    .prepare(
      `INSERT INTO intervals (relation_set, label, pred, ts_start, ts_end, name, arg2, notes) VALUES (?, ?, ?, ?, ?, ?, ?, ?)`,
    )
    .run(
      EVENT_STREAM,
      event,
      event,
      ts_start,
      ts_end,
      name || null,
      null,
      notes || null,
    );
  res
    .status(201)
    .json(
      intervalRow(
        db
          .prepare("SELECT * FROM intervals WHERE id = ?")
          .get(info.lastInsertRowid),
      ),
    );
});

app.put("/api/intervals/:id", (req, res) => {
  const id = req.params.id;
  const existing = db.prepare("SELECT * FROM intervals WHERE id = ?").get(id);
  if (!existing) return res.status(404).json({ error: "Not found" });
  const body = { ...existing, ...req.body };
  const event = normalizeEventName(body.pred || body.label);
  db.prepare(
    `UPDATE intervals SET relation_set = ?, label = ?, pred = ?, ts_start = ?, ts_end = ?, name = ?, arg2 = ?, notes = ? WHERE id = ?`,
  ).run(
    EVENT_STREAM,
    event,
    event,
    body.ts_start,
    body.ts_end,
    body.name,
    null,
    body.notes,
    id,
  );
  res.json(
    intervalRow(db.prepare("SELECT * FROM intervals WHERE id = ?").get(id)),
  );
});

app.delete("/api/intervals/:id", (req, res) => {
  const info = db
    .prepare("DELETE FROM intervals WHERE id = ?")
    .run(req.params.id);
  res.json({ deleted: info.changes > 0 });
});

app.post("/api/query", (req, res) => {
  try {
    const queryText = (req.body.query || "").trim();
    if (!queryText) return res.status(400).json({ error: "query required" });
    const ast = parseISEQLQuery(queryText);
    const left = loadEvents(ast.left);
    const right = loadEvents(ast.right);
    if (!left.length)
      return res.status(400).json({ error: `No events named "${ast.left}"` });
    if (!right.length)
      return res.status(400).json({ error: `No events named "${ast.right}"` });
    const pairs = executeJoin(
      left,
      right,
      ast.operator,
      ast.params,
      ast.cardinality,
    );
    const result = formatResultSet(pairs, ast);
    const sql = compileASTToSQL(ast);
    res.json({ ...result, sql });
  } catch (e) {
    res.status(400).json({ error: e.message });
  }
});

app.post("/api/reset-demo", (req, res) => {
  resetDatabase();
  res.json({ ok: true, message: "Demo event stream restored" });
});

app.post("/api/query-regex", (req, res) => {
  try {
    const queryText = (req.body.query || "").trim();
    if (!queryText) return res.status(400).json({ error: "query required" });
    const ast = parseISEQLRegex(queryText);
    const result = evaluateRegex(ast, null, loadEvents);
    res.json({
      ast,
      notation: generateRegexNotation(ast),
      sql: compileASTToSQL(ast),
      ...result,
    });
  } catch (e) {
    res.status(400).json({ error: e.message });
  }
});

app.post("/api/build-query", (req, res) => {
  try {
    const { nodes, edges } = req.body;
    if (!nodes || !edges)
      return res.status(400).json({ error: "nodes and edges required" });
    const query = buildRegexFromModel(nodes, edges);
    const ast = parseISEQLRegex(query);
    res.json({
      query,
      notation: generateRegexNotation(ast),
      ast,
      sql: compileASTToSQL(ast),
    });
  } catch (e) {
    res.status(400).json({ error: e.message });
  }
});

app.post("/api/query-sql", (req, res) => {
  try {
    const { sql } = req.body;
    if (!sql) return res.status(400).json({ error: "SQL query required" });
    if (!/^\s*SELECT/i.test(sql))
      return res
        .status(400)
        .json({ error: "Only SELECT queries are allowed for security" });
    res.json({ rows: db.prepare(sql).all() });
  } catch (e) {
    res.status(400).json({ error: e.message });
  }
});

app.get("/api/predicates", (req, res) => {
  const rows = db
    .prepare(
      "SELECT pred, COUNT(*) as count FROM intervals WHERE pred IS NOT NULL GROUP BY pred ORDER BY pred",
    )
    .all()
    .map((row) => ({ ...row, relation_set: EVENT_STREAM }));
  res.json(rows);
});

initDb();
app.listen(PORT, () =>
  console.log(`ISEQL Workbench: http://localhost:${PORT}`),
);
