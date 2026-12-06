import type { FeatureValues, Prediction, Report, Song } from "./types";

async function getJson<T>(url: string): Promise<T> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url} returned ${res.status}`);
  return (await res.json()) as T;
}

export const loadReport = () => getJson<Report>("/api/report");
export const loadSongs = () => getJson<Song[]>("/api/songs");

export async function predict(features: FeatureValues, songId: number | null, signal?: AbortSignal): Promise<Prediction> {
  const res = await fetch("/api/predict", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ features, song_id: songId }),
    signal,
  });
  if (!res.ok) throw new Error(`Prediction failed (${res.status})`);
  return (await res.json()) as Prediction;
}
