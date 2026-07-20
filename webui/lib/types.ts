export type Metrics = {
  baseline: { name: string; search_sim: number; heldout_sim: number; heldout_min: number };
  final: {
    search_sim: number; search_min: number;
    heldout_sim: number; heldout_min: number; nat_pen: number;
  };
  improvement_pct: number;
  ranking: { name: string; sim: number; nat: number }[];
  blend: { weights: Record<string, number>; sim_mean: number };
  convergence: number[];
  pca_cumvar: number;
  ceiling: {
    self_sim_mean: number; self_sim_min: number;
    intra_pairwise_mean: number; intra_pairwise_min: number;
  };
  ab: { idx: number; text: string; baseline_sim: number; final_sim: number }[];
  demo: { idx: number; text: string; file: string }[];
  reference_clips: string[];
};
