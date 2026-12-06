import { useEffect, useState } from "react";

function hash(s: string): number {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return h >>> 0;
}

/**
 * Album art from the dataset's own URL. About a quarter of the songs have none, and the
 * demo must also work without Wi-Fi, so every cover can fall back to a generated tile.
 */
export function Cover({ title, src, size, radius = 10 }: { title: string; src: string | null; size: number; radius?: number }) {
  const [failed, setFailed] = useState(false);
  useEffect(() => setFailed(false), [src]);
  const style = { width: size, height: size, borderRadius: radius };

  if (src && !failed) {
    // The dataset links 640px art; ask the CDN for the 300px rendition when the tile is small.
    const url = size <= 150 ? src.replace("ab67616d0000b273", "ab67616d00001e02") : src;
    return <img className="cover" src={url} alt="" loading="lazy" decoding="async" style={style} onError={() => setFailed(true)} />;
  }

  const h = hash(title);
  const hue = 120 + (h % 110); // green through teal to blue: stays inside the theme
  const bars = [0, 1, 2, 3].map((i) => 28 + ((h >>> (i * 5)) % 52));
  return (
    <div
      className="cover cover-generated"
      aria-hidden="true"
      style={{
        ...style,
        background: `linear-gradient(140deg, hsl(${hue} 62% 30%), hsl(${(hue + 46) % 360} 58% 13%))`,
      }}
    >
      <svg viewBox="0 0 100 100" width="100%" height="100%">
        {bars.map((b, i) => (
          <rect key={i} x={26 + i * 13.5} y={76 - b} width={8} height={b} rx={4} fill="rgba(255,255,255,0.78)" />
        ))}
      </svg>
    </div>
  );
}
