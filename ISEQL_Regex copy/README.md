# ISEQL Interval Workbench

Web app for interval-event querying over one simplified event stream.

Each database row is one interval event:

```txt
(event, ts_start, ts_end, name, notes)
```

Internally the SQLite table still has compatibility columns, but the app enforces:

```txt
label === pred === event name
relation_set === EVENT
```

So `a DJ b` means: find all intervals named `a` that are during intervals named `b`.

## Run

```bash
npm install
npm start
```

Open **http://localhost:3848**

## Test examples

```bash
npm test
```

## Example queries

| Query | Meaning |
|---|---|
| `a DJ b` | `a` occurs during `b` |
| `a DJ (δ : 4) b` | during, with start slack bounded by `δ` |
| `a DJ (δ : 4, ε : 0) b` | during, with start and end slack bounded |
| `a Bef (δ : 0) b` | parameterized before constrained to MEETS |
| `c Meets d` | exact Allen MEETS |
| `e Equals f` | exact Allen EQUALS |
| `g Starts h` | exact Allen STARTS |
| `i Finishes j` | exact Allen FINISHES |
| `k Overlaps l` | exact Allen OVERLAPS |
| `m During n` | exact Allen DURING |

## Operators

Exact Allen relations supported:

```txt
Before, Meets, Equals, Starts, Finishes, Overlaps, During
After, MetBy, Contains, StartedBy, FinishedBy, OverlappedBy
```

Parameterized ISEQL operators supported:

```txt
SP, EF, Bef, LOJ, DJ
```

Parameters:

- `ζ`, `η` — comparison operators (`<`, `<=`)
- `δ` — left/start/before gap bound
- `ε` — right/end gap bound
- `ρ` — robustness/tolerance

## API

| Method | Path | Description |
|---|---|---|
| GET | `/api/health` | Server status |
| GET | `/api/relations` | Compatibility endpoint; returns the single `EVENT` stream count |
| GET | `/api/intervals` | All events, including computed `Ts` and `Te` |
| GET | `/api/intervals?event=a` | Events named `a` |
| POST | `/api/intervals` | Insert event interval |
| PUT | `/api/intervals/:id` | Update event interval |
| DELETE | `/api/intervals/:id` | Delete event interval |
| POST | `/api/query` | `{ "query": "a DJ b" }` |
| POST | `/api/query-regex` | `{ "query": "a · SP(δ:5) · b" }` |
| POST | `/api/reset-demo` | Restore single-stream demo data |

## Project files

| File | Role |
|---|---|
| `iseql-engine.js` | Parse ISEQL + evaluate interval joins + compile SQL |
| `server.js` | Express API + SQLite seed/query layer |
| `app.js` | UI: query console, timeline, CRUD |
| `event-model-builder.js` | Visual query builder |
| `index.html` / `styles.css` | Frontend |
| `scripts/verify-examples.js` | Smoke tests |
