export type BeanClass = 'Defect' | 'Peaberry' | 'Premium';

export type InspectMode = 'single';
export type UsedMode = 'single';
export type AppRoute = 'inspector' | 'benchmark' | 'history';

export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  is_mock: boolean;
  model_name: string;
  classes: BeanClass[];
}

export interface SampleItem {
  id: string;
  name: string;
  filename: string;
  url: string;
  mode_hint?: InspectMode;
  description?: string;
  expected_class?: BeanClass | 'Mixed';
}

export interface GroupedFeatures {
  color: Record<string, number>;
  texture: Record<string, number>;
  shape: Record<string, number>;
}

export interface BeanResult {
  bean_index: number;
  bbox: [number, number, number, number]; // [x, y, w, h]
  predicted_class: BeanClass;
  confidence: number;
  probabilities: Record<BeanClass, number>;
  features: GroupedFeatures | Record<string, number>;
}

export interface InspectionVisuals {
  original_url: string;
  lab_url: string;
  mask_url: string;
  overlay_url: string;
}

export interface InspectionResult {
  id: number | string;
  created_at: string;
  filename: string;
  mode_requested: InspectMode;
  mode_used: UsedMode;
  model_name: string;
  is_mock: boolean;
  inference_ms: number;
  total_beans: number;
  counts: Record<BeanClass, number>;
  percentages: Record<BeanClass, number>;
  visuals: InspectionVisuals;
  beans: BeanResult[];
  source?: 'api' | 'local-preview';
}

export interface PerClassMetrics {
  precision: number;
  recall: number;
  f1: number;
  support: number;
}

export interface BenchmarkModel {
  name: string;
  variant: string;
  uses_pca: boolean;
  n_features: number;
  cv_accuracy: number;
  val_accuracy: number;
  test_accuracy: number;
  macro_precision: number;
  macro_recall: number;
  macro_f1: number;
  roc_auc: number;
  best_params: Record<string, string | number | boolean | null>;
  confusion_matrix: number[][];
  per_class: Record<BeanClass, PerClassMetrics>;
}

export interface AblationRow {
  group: string;
  n_features: number;
  best_model: string;
  test_accuracy: number;
  macro_f1: number;
}

export interface MdiFeatureImportance {
  feature: string;
  group: 'Color' | 'Texture' | 'Shape' | string;
  importance: number;
}

export interface BenchmarkReport {
  is_mock: boolean;
  dataset_summary: {
    name: string;
    classes: BeanClass[];
    total_samples: number;
    per_class: Record<BeanClass, number>;
    split: {
      train: number;
      val: number;
      test: number;
    };
  };
  winner: {
    name: string;
    uses_pca: boolean;
    test_accuracy: number;
    macro_f1: number;
  };
  models: BenchmarkModel[];
  ablation: AblationRow[];
  mdi_feature_importance: MdiFeatureImportance[];
  note?: string | null;
  source?: 'api' | 'local-preview';
}

export interface HistorySummary {
  id: number | string;
  created_at: string;
  filename: string;
  mode_requested: InspectMode;
  mode_used: UsedMode;
  total_beans: number;
  defect_count: number;
  peaberry_count: number;
  premium_count: number;
  model_name: string;
  inference_ms: number;
  overlay_path?: string;
  source?: 'api' | 'local-preview';
}
