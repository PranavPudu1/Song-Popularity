import { useCallback, useEffect, useLayoutEffect, useRef, useState, type ReactNode, type RefObject } from "react";

/** Width of an element, kept current as the layout changes. */
export function useWidth<T extends HTMLElement>(): [RefObject<T | null>, number] {
  const ref = useRef<T | null>(null);
  const [width, setWidth] = useState(0);
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    setWidth(el.clientWidth);
    const ro = new ResizeObserver((entries) => {
      for (const e of entries) setWidth(Math.round(e.contentRect.width));
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);
  return [ref, width];
}

export const reducedMotion = () =>
  typeof window !== "undefined" && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

/** Ease a number toward its target. Interpolates in log space so 10M → 1B feels even. */
export function useAnimatedNumber(target: number, duration = 380, logSpace = true, startAt?: number): number {
  // With startAt, the first run counts up from there, slowly enough to watch. Later changes ease as usual.
  const initial = useRef(startAt !== undefined && !reducedMotion() ? startAt : target).current;
  const [value, setValue] = useState(initial);
  const from = useRef(initial);
  const current = useRef(initial);
  useEffect(() => {
    if (!Number.isFinite(target)) return;
    if (reducedMotion() || !Number.isFinite(current.current)) {
      current.current = target;
      setValue(target);
      return;
    }
    const opening = startAt !== undefined && current.current === initial && initial !== target;
    from.current = current.current;
    const start = performance.now();
    let raf = 0;
    const a = logSpace ? Math.log1p(Math.max(from.current, 0)) : from.current;
    const b = logSpace ? Math.log1p(Math.max(target, 0)) : target;
    const tick = (now: number) => {
      const t = Math.min(1, (now - start) / (opening ? 950 : duration));
      const e = 1 - Math.pow(1 - t, 3);
      const v = a + (b - a) * e;
      current.current = logSpace ? Math.expm1(v) : v;
      setValue(current.current);
      if (t < 1) raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
      // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [target, duration, logSpace]);
  return value;
}

export interface TipState {
  x: number;
  y: number;
  content: ReactNode;
}

/** One floating tooltip per chart. Values shown here are always also on the chart or in a table. */
export function useTooltip() {
  const [tip, setTip] = useState<TipState | null>(null);
  const show = useCallback((e: { clientX: number; clientY: number }, content: ReactNode) => {
    setTip({ x: e.clientX, y: e.clientY, content });
  }, []);
  const showAt = useCallback((x: number, y: number, content: ReactNode) => setTip({ x, y, content }), []);
  const hide = useCallback(() => setTip(null), []);
  const node = tip ? <TooltipBox tip={tip} /> : null;
  return { show, showAt, hide, node };
}

function TooltipBox({ tip }: { tip: TipState }) {
  const ref = useRef<HTMLDivElement | null>(null);
  const [pos, setPos] = useState({ left: tip.x + 14, top: tip.y + 14 });
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const r = el.getBoundingClientRect();
    let left = tip.x + 14;
    let top = tip.y + 14;
    if (left + r.width > window.innerWidth - 10) left = tip.x - r.width - 14;
    if (top + r.height > window.innerHeight - 10) top = tip.y - r.height - 14;
    setPos({ left: Math.max(8, left), top: Math.max(8, top) });
  }, [tip.x, tip.y, tip.content]);
  return (
    <div ref={ref} className="tooltip" role="status" style={pos}>
      {tip.content}
    </div>
  );
}

/** Current tab from the URL hash, so a tab can be linked and survives refresh. */
export function useHashRoute(valid: string[], fallback: string): [string, (next: string) => void] {
  const read = () => {
    const h = window.location.hash.replace(/^#\/?/, "");
    return valid.includes(h) ? h : fallback;
  };
  const [route, setRoute] = useState(read);
  useEffect(() => {
    const on = () => setRoute(read());
    window.addEventListener("hashchange", on);
    return () => window.removeEventListener("hashchange", on);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);
  const go = useCallback((next: string) => {
    window.location.hash = "/" + next;
    window.scrollTo({ top: 0 });
  }, []);
  return [route, go];
}
