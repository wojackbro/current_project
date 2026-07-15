/**
 * Smoke tests for the simplified single-stream event model.
 * Run: npm test
 */

const { parseISEQLQuery, executeJoin, intervalRow, parseISEQLRegex, compileASTToSQL } = require('../iseql-engine');

function rows(event, ranges, startId) {
    return ranges.map(([ts_start, ts_end], i) => intervalRow({
        id: startId + i,
        relation_set: 'EVENT',
        label: event,
        pred: event,
        ts_start: String(ts_start),
        ts_end: String(ts_end),
    }));
}

const DATA = {
    a: rows('a', [[1, 5], [1, 10], [7, 11], [9, 10]], 1),
    b: rows('b', [[2, 2], [3, 12], [4, 5], [5, 6], [8, 9]], 10),
    c: rows('c', [[14, 18]], 20),
    d: rows('d', [[18, 22]], 30),
    e: rows('e', [[24, 32]], 40),
    f: rows('f', [[24, 32]], 50),
    g: rows('g', [[34, 38]], 60),
    h: rows('h', [[34, 44]], 70),
    i: rows('i', [[48, 56]], 80),
    j: rows('j', [[42, 56]], 90),
    k: rows('k', [[58, 68]], 100),
    l: rows('l', [[64, 74]], 110),
    m: rows('m', [[78, 84]], 120),
    n: rows('n', [[74, 90]], 130),
    o: rows('o', [[94, 100]], 140),
    p: rows('p', [[106, 112]], 150),
};

const CASES = [
    ['a DJ b', 2],
    ['a DJ (δ : 4) b', 1],
    ['a DJ (δ : 4, ε : 0) b', 0],
    ['a Bef (δ : 3) b', 1],
    ['a Bef (δ : 0) b', 1],
    ['a Before b', 1],
    ['c Meets d', 1],
    ['e Equals f', 1],
    ['g Starts h', 1],
    ['i Finishes j', 1],
    ['k Overlaps l', 1],
    ['m During n', 1],
    ['p After o', 1],
    ['d MetBy c', 1],
    ['l OverlappedBy k', 1],
    ['n Contains m', 1],
    ['h StartedBy g', 1],
    ['j FinishedBy i', 1],
];

let failed = 0;

for (const [query, expectedCount] of CASES) {
    try {
        const ast = parseISEQLQuery(query);
        const left = DATA[ast.left];
        const right = DATA[ast.right];
        const pairs = executeJoin(left, right, ast.operator, ast.params, ast.cardinality);
        if (pairs.length === expectedCount) {
            console.log(`[PASS] ${query}`);
        } else {
            console.log(`[FAIL] ${query}`);
            console.log('  expected count:', expectedCount);
            console.log('  actual count:  ', pairs.length);
            failed++;
        }
    } catch (e) {
        console.log(`[FAIL] ${query} exception:`, e.message);
        failed++;
    }
}

console.log('\n--- Running SQL & regex parsing tests ---');

try {
    const ast = parseISEQLRegex('a · SP(δ:5) · b · Bef(δ:3) · q');
    if (ast.type === 'sequence' && ast.steps[0].predicate === 'a' && ast.steps[1].name === 'SP') {
        console.log('[PASS] Parameterized regex sequence tokenized correctly');
    } else {
        console.log('[FAIL] Parameterized regex sequence parsed incorrectly:', ast);
        failed++;
    }
} catch (e) {
    console.log('[FAIL] Parameterized regex sequence exception:', e.message);
    failed++;
}

try {
    const ast = parseISEQLQuery('a DJ (δ : 4, ε : 0) b');
    const sql = compileASTToSQL(ast);
    if (sql.includes('intervals r') && sql.includes('r.ts_start') && sql.includes('r.pred') && sql.includes('s.pred')) {
        console.log('[PASS] compileASTToSQL single-stream join compilation');
    } else {
        console.log('[FAIL] compileASTToSQL single-stream join compilation failed:', sql);
        failed++;
    }
} catch (e) {
    console.log('[FAIL] compileASTToSQL join exception:', e.message);
    failed++;
}

try {
    const ast = parseISEQLRegex('k · Overlaps · l');
    const sql = compileASTToSQL(ast);
    if (sql.includes('JOIN intervals t1') && sql.includes('t0.pred') && sql.includes('t1.pred')) {
        console.log('[PASS] compileASTToSQL regex sequence compilation');
    } else {
        console.log('[FAIL] compileASTToSQL regex sequence compilation failed:', sql);
        failed++;
    }
} catch (e) {
    console.log('[FAIL] compileASTToSQL regex sequence exception:', e.message);
    failed++;
}

process.exit(failed ? 1 : 0);
