/**
 * Evaluates a single column filter expression against a cell value.
 * Supports:
 *   - Numeric comparisons: "> 20", ">= 80", "< 70", "<= 12", "= 2026", "!= 0"
 *   - Numeric ranges: "10..20"
 *   - Case-insensitive substring match for text (or bare numbers like "2026")
 */
export function matchesColumnFilter(cellValue, rawQuery) {
  const query = String(rawQuery || "").trim();
  if (!query) return true;

  const isEmptyCell = cellValue === "" || cellValue === null || cellValue === undefined;
  const numVal = isEmptyCell ? Number.NaN : Number(cellValue);

  // Range: "min..max" (supports negatives, e.g. "-5..10")
  const rangeMatch = query.match(/^(-?\d+(?:\.\d+)?)\s*\.\.\s*(-?\d+(?:\.\d+)?)$/);
  if (rangeMatch) {
    if (Number.isNaN(numVal)) return false;
    const low = Number(rangeMatch[1]);
    const high = Number(rangeMatch[2]);
    return numVal >= Math.min(low, high) && numVal <= Math.max(low, high);
  }

  // Comparison operators: >=, <=, !=, >, <, =
  const cmpMatch = query.match(/^(>=|<=|!=|>|<|=)\s*(-?\d+(?:\.\d+)?)$/);
  if (cmpMatch) {
    if (Number.isNaN(numVal)) return false;
    const op = cmpMatch[1];
    const target = Number(cmpMatch[2]);
    if (op === ">") return numVal > target;
    if (op === ">=") return numVal >= target;
    if (op === "<") return numVal < target;
    if (op === "<=") return numVal <= target;
    if (op === "=") return numVal === target;
    if (op === "!=") return numVal !== target;
  }

  if (isEmptyCell) return false;
  return String(cellValue).toLowerCase().includes(query.toLowerCase());
}

/**
 * Apply all active column filters (Record<col, query>) to a row array.
 */
export function applyColumnFilters(rows, columnFilters) {
  const active = Object.entries(columnFilters || {}).filter(
    ([, q]) => String(q || "").trim() !== ""
  );
  if (active.length === 0) return rows;
  return rows.filter((row) =>
    active.every(([col, query]) => matchesColumnFilter(row[col], query))
  );
}
