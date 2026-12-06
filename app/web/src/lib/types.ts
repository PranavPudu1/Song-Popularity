export type SetKey = "A" | "B";
export type SubsetKey = SetKey | "audio" | "release" | "platform";
export type GroupKey = "audio" | "release" | "spotify" | "apple" | "deezer" | "shazam";
export type FeatureValue = number | string | null;
export type FeatureValues = Record<string, FeatureValue>;

export interface Stat {
  mean: number | null;
  sd: number | null;
  folds: (number | null)[];
}

export interface CvModel {
  rmse_log: Stat;
  mse_log: Stat;
  mae_log: Stat;
  r2_log: Stat;
  pearson_log: Stat;
  spearman: Stat;
  mae_streams: Stat;
  within_2x: Stat;
  within_3x: Stat;
  n_clipped_negative: number;
  fold_params: Record<string, number | string | null>[];
}

export interface TestMetrics {
  n: number;
  rmse_log: number;
  mse_log: number;
  mae_log: number;
  r2_log: number;
  pearson_log: number | null;
  spearman: number | null;
  mae_streams: number;
  rmse_streams: number;
  within_2x: number;
  within_3x: number;
  typical_factor: number;
  params: Record<string, number | string | null>;
}

export interface FeatureMeta {
  name: string;
  label: string;
  unit: string;
  description: string;
  group: GroupKey;
  kind: "number" | "choice";
  scale?: "linear" | "log";
  min?: number;
  max?: number;
  typical: number | string;
  p10?: number;
  p90?: number;
  options?: string[];
  set?: SetKey;
}

export interface RangeSpec {
  x: number[];
  lo: number[];
  hi: number[];
  global_lo: number;
  global_hi: number;
  coverage_test: number;
  coverage_dev: number;
  median_width_factor_test: number;
}

export interface RankRow {
  feature: string;
  label: string;
  group: GroupKey;
  rmse_increase: number;
  rmse_without?: number;
}

export interface FamilyRow {
  family: string;
  n_features: number;
  rmse_without: number;
  rmse_increase: number;
}

export interface BiasRow {
  subgroup: string;
  n: number;
  mean_residual_log: number;
  factor: number;
  share_under: number;
  p_value: number | null;
}

export interface BoxRow {
  n: number;
  q1: number;
  median: number;
  q3: number;
  p10: number;
  p90: number;
  mean: number;
  decile?: number;
  period?: string;
  median_streams?: number;
}

export interface SongRow {
  id: number;
  track: string;
  artists: string;
  year: number;
  split: "dev" | "test";
  streams: number;
  pred_A: number;
  pred_B: number;
  ratio_A: number;
  ratio_B: number;
}

export interface CleaningStep {
  step: string;
  rows: number;
  note: string;
}

export interface Report {
  meta: {
    title: string;
    group: string;
    course: string;
    members: string[];
    dataset: { name: string; source: string; url: string };
    built_at: string;
    versions: Record<string, string>;
    random_state: number;
  };
  data: {
    n_songs: number;
    n_columns_raw: number;
    cleaning: {
      steps: CleaningStep[];
      raw_shape: [number, number];
      raw_missing: Record<string, number>;
      text_numeric: Record<string, number>;
      removed_invalid_target: { track_name: string; artists: string; raw_streams: string }[];
      duplicate_pairs: string[];
      missing_after: Record<string, number>;
      latest_release: string;
      year_range: [number, number];
    };
    groups: {
      n_components: number;
      largest_component: number;
      largest_component_share: number;
      n_individual_artists: number;
      method: string;
      n_groups: number;
      largest_groups: { group: string; songs: number }[];
      damaged_name_splits: { artist: string; songs: number; partitions: string[]; crosses_test: boolean }[];
    };
    split: {
      n_dev: number;
      n_test: number;
      groups_dev: number;
      groups_test: number;
      groups_in_both: number;
      individual_artists_in_both: number;
      test_songs_with_dev_artist: number;
    };
    fold_overlap: { fold: number; n_train: number; n_val: number; shared_groups: number; val_songs_with_train_artist: number }[];
    eda: {
      hist_raw: { edges: number[]; counts: number[] };
      hist_log10: { edges: number[]; counts: number[] };
      skew_raw: number;
      skew_log: number;
      streams_min: number;
      streams_max: number;
      streams_median: number;
      corr_with_target: { feature: string; label: string; group: GroupKey; spearman: number }[];
      corr_matrix: { features: string[]; labels: string[]; values: number[][] };
      platform_pairwise: { min: number; median: number; max: number };
      by_period: { period: string; n: number; median_streams: number }[];
      year_counts: { year: number; n: number }[];
      cover_missing: number;
    };
  };
  features: FeatureMeta[];
  typical: Record<string, number | string>;
  group_labels: Record<GroupKey, string>;
  feature_sets: Record<SubsetKey, { label: string; long: string; columns: string[] }>;
  models: {
    order: string[];
    chosen: Record<SetKey, string>;
    grids: Record<string, Record<string, (number | string)[]>>;
    final_params: Record<SetKey, Record<string, Record<string, number | string | null>>>;
  };
  cv: Record<SubsetKey, Record<string, CvModel>>;
  signal: {
    model: string;
    sets: { key: SubsetKey; label: string; detail: string; n_features: number; r2: Stat; rmse: Stat; within_2x: Stat; best_model: string }[];
  };
  test: {
    n: number;
    results: Record<SetKey, Record<string, TestMetrics>>;
    beats_linear_baseline: Record<SetKey, { mse: boolean; mae: boolean; r2: boolean; pearson: boolean }>;
  };
  ranges: Record<SetKey, RangeSpec>;
  ranking: Record<SetKey, { model: string; baseline_rmse: number; ablation: RankRow[]; ablation_family: FamilyRow[]; permutation: RankRow[] }>;
  bias: Record<SetKey, { cv: BiasRow[]; test: BiasRow[] }>;
  residual_boxes: Record<SetKey, { by_decile: BoxRow[]; by_period: BoxRow[] }>;
  biggest_hits: SongRow[];
  largest_errors: Record<SetKey, SongRow[]>;
  progress_report: Record<SetKey, Record<string, [number, number]>>;
}

export interface SongPred {
  streams: number;
  lo: number;
  hi: number;
}

export interface Song {
  id: number;
  track: string;
  artists: string;
  year: number;
  month: number;
  day: number;
  streams: number;
  split: "dev" | "test";
  fold: number | null;
  group: string;
  group_key: string;
  cover: string | null;
  features: FeatureValues;
  pred: Record<SetKey, SongPred>;
}

export interface Breakdown {
  group: GroupKey;
  label: string;
  factor: number;
}

export interface SetPrediction extends SongPred {
  percentile: number;
  breakdown: Breakdown[];
}

export interface Prediction {
  A: SetPrediction;
  B: SetPrediction;
  model: Record<SetKey, string>;
  source: "fold" | "final";
  nearest: { id: number; track: string; artists: string; streams: number; cover: string | null }[];
}
