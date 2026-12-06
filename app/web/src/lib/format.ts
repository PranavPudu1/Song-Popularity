/** Compact stream counts: 486M, 1.24B, 12.3M. */
export function streams(n: number): string {
  if (!Number.isFinite(n)) return "–";
  const abs = Math.abs(n);
  if (abs >= 1e9) return trim(n / 1e9, abs >= 1e10 ? 1 : 2) + "B";
  if (abs >= 1e8) return Math.round(n / 1e6) + "M";
  if (abs >= 1e7) return trim(n / 1e6, 1) + "M";
  if (abs >= 1e6) return trim(n / 1e6, 2) + "M";
  if (abs >= 1e3) return Math.round(n / 1e3) + "K";
  return String(Math.round(n));
}

function trim(v: number, digits: number): string {
  return v.toFixed(digits).replace(/\.?0+$/, "");
}

export function int(n: number): string {
  return Math.round(n).toLocaleString("en-US");
}

export function fixed(n: number | null | undefined, digits = 2): string {
  if (n === null || n === undefined || !Number.isFinite(n)) return "–";
  const s = n.toFixed(digits);
  if (Number(s) === 0) return s.replace("-", "");
  return s.startsWith("-") ? "−" + s.slice(1) : s;
}

export function pct(n: number | null | undefined, digits = 0): string {
  if (n === null || n === undefined || !Number.isFinite(n)) return "–";
  return (n * 100).toFixed(digits) + "%";
}

/** A multiplicative gap in plain words: 1.4× */
export function times(f: number): string {
  if (!Number.isFinite(f)) return "–";
  if (f >= 100) return Math.round(f) + "×";
  if (f >= 10) return f.toFixed(0) + "×";
  return f.toFixed(1) + "×";
}

/** actual / predicted → "1.8× too low" */
export function missLabel(actual: number, predicted: number): { factor: number; text: string; direction: "low" | "high" | "close" } {
  const ratio = actual / Math.max(predicted, 1);
  const factor = ratio >= 1 ? ratio : 1 / ratio;
  if (factor < 1.1) return { factor, text: "within 10% of the real count", direction: "close" };
  return ratio >= 1
    ? { factor, text: `${times(factor)} too low`, direction: "low" }
    : { factor, text: `${times(factor)} too high`, direction: "high" };
}

const MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"];
export const monthName = (m: number) => MONTHS[Math.max(1, Math.min(12, Math.round(m))) - 1];

export function ordinalPercent(p: number): string {
  return Math.round(p * 100) + "%";
}

/** Strip accents and case so "beyonce" finds "Beyoncé". */
export function fold(s: string): string {
  return s.normalize("NFD").replace(/[\u0300-\u036f]/g, "").toLowerCase();
}

export function signed(n: number, digits = 2): string {
  const s = Math.abs(n).toFixed(digits);
  return (n < 0 ? "−" : "+") + s;
}

/** "2023-07-14" → "July 14, 2023" */
export function longDate(iso: string): string {
  const [y, m, d] = iso.split("-").map(Number);
  return `${monthName(m)} ${d}, ${y}`;
}
