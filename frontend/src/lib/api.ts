export type Meta = { age: number; sex: string; smoking: string; alcohol: string; betel: string; toluidine_blue?: string; salivary_biomarker?: string }

export type Prediction = {
  probability: number
  probability_uncalibrated?: number
  uncertainty?: number
  member_probabilities?: number[]
  ensemble_range?: [number, number]
  decision?: 'refer' | 'routine' | 'indeterminate'
  thresholds?: { screen: number; balanced: number; target_sensitivity?: number }
  attention_probability?: number | null
  label: 'Benign' | 'OPMD'
  risk_band: string
  image_only_probability: number
  metadata_probability: number
  cavity_coverage: number
  images: { input: string; segmentation: string; mask: string; roi: string; gradcam: string; lesion?: string; attention?: string; occlusion?: string }
  conformal_set?: ('Benign' | 'OPMD')[] | null
  conformal_level?: number | null
  encoders?: { name: string; probability: number; heads: number }[]
  tta?: string[]
  model_version?: number
  occlusion_peak?: number | null
  metadata_contributions: { feature: string; value: number; contribution: number }[]
  metadata_bias: number
  timings_ms: Record<string, number>
  recommendation: string
  quality: Quality
}

export type Quality = {
  status: 'good' | 'enhanced' | 'poor' | 'unusable'
  score: number; score_after: number
  issues: string[]; fixes: string[]; message: string
}

export type Sample = Omit<Meta, 'age'> & { age: number | null; id: string; label: string; lesion: string; model_prob: number }

export type Report = {
  accuracy: number; precision: number; recall: number; f1: number; mcc: number; auc?: number
  confusion: number[][]; roc?: number[][]
  per_class: Record<string, { precision: number; recall: number; f1: number; support: number }>
}

export type CI = Record<string, [number, number]>
export type Calib = { ece: number; brier: number; nll: number; curve: { conf: number; acc: number; n: number }[] }
export type OpPoint = { name: string; threshold: number; sensitivity: number; specificity: number; ppv: number; npv: number }
export type Reliability = {
  imbalance: { results: { key: string; name: string; val_mcc: number; test_mcc: number; test_mcc_sd: number; test_f1: number; test_balanced_acc: number }[]; chosen: string }
  ensemble: { members: number; loss: string; temperature: number; thresholds: { screen: number; balanced: number }; test: Report; ci95: CI; member_mcc: number[] }
  single?: { test: Report; ci95: CI; calibration: Calib }
  calibration: { before: Calib; after: Calib }
  operating_points: OpPoint[]
  uncertainty: { selective: { coverage: number; accuracy: number; mcc: number; n: number }[]; indeterminate_rate: number; accuracy_confident: number; accuracy_indeterminate: number; error_auc: number | null }
}
export type CV = { k: number; config?: string; out_of_fold_by_site?: { site: string; n: number; opmd: number; auc: number | null; mcc: number | null; accuracy: number }[]; leave_one_site_out?: { fold: string; n: number; accuracy: number; f1: number; mcc: number; auc: number }[]; folds: { fold: string; n: number; accuracy: number; f1: number; mcc: number; auc: number }[]; summary: Record<string, { mean: number; sd: number; ci95: [number, number] }> }
export type External = {
  name: string; images: number; patients: number; opmd: number
  ensemble: { test: Report; ci95: CI; calibration: Calib; operating_points: OpPoint[]; indeterminate_rate: number; mean_uncertainty: number }
  single?: { test: Report; ece: number }
  attention?: { test: Report }
  localisation?: { lesions: number; pointing_gradcam: number; pointing_attention: number | null; random_baseline: number; centre_baseline: number }
  internal_reference?: { accuracy: number; f1: number; mcc: number; auc: number; ece: number }
}

export type Candidate = { combo: string[]; name: string; val_auc: number; val_mcc: number; test_auc: number; test_mcc: number; test_acc: number; test_f1: number; score: number }
export type Advanced = {
  candidates: Candidate[]; chosen: string; selection: string; members: number
  tta: { views: string[]; test_auc_with: number; test_auc_without: number; test_mcc_with: number; test_mcc_without: number }
  conformal: { alpha: number; target_coverage: number; coverage: number; coverage_opmd: number; coverage_benign: number; singleton_rate: number; both_rate: number; empty_rate: number; singleton_accuracy: number | null }
  by_site: { site: string; n: number; opmd: number; accuracy: number; auc: number | null; mcc: number | null; sensitivity: number; specificity: number }[]
  robustness?: { condition: string; clean: Report; degraded: Report }
}
export type LeakageAudit = { threshold_bits: number; duplicate_pairs: number; cross_split_pairs_in_naive_split: number; label_conflicts: number; patients_before: number; groups_after: number }

export type Metrics = {
  version?: number
  advanced?: Advanced
  reliability?: Reliability
  cross_validation?: CV
  external?: External
  clinical_markers?: { results: { name: string; meta_only_mcc: number; meta_only_auc: number; fusion_mcc: number; fusion_auc: number }[]; availability: Record<string, number>; simulated: boolean } | null
  attention?: { attention: Record<string, number>; gap: Record<string, number>; seeds: number; train_images: number } | null
  dataset: { name: string; synthetic: boolean; images: number; patients: number; splits: Record<string, { images: number; opmd: number }>; sites?: string[]; leakage_audit?: LeakageAudit }
  encoder: { name: string; pretrained: boolean; feature_dim: number }
  segmentation: { history: { epoch: number; train_loss: number; train_dice: number; val_loss: number; val_dice: number }[]; best_val_dice: number | null; test_dice: number | null; test_loss: number | null; disabled?: boolean }
  classifier: { test: Report; history: { epoch: number; train_loss: number; val_f1: number; val_mcc: number; val_acc: number }[] }
  ablations: (Report & { name: string; key: string })[]
  train_seconds: number
  trained_at: string
}

export async function predict(file: Blob, meta: Meta): Promise<Prediction> {
  const fd = new FormData()
  fd.append('image', file, 'image.png')
  Object.entries(meta).forEach(([k, v]) => { if (v !== undefined && v !== '' && v !== 'Unknown' && !(k === 'age' && !v)) fd.append(k, String(v)) })
  const r = await fetch('/api/predict', { method: 'POST', body: fd })
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail ?? `HTTP ${r.status}`)
  return r.json()
}

export const getMetrics = (): Promise<Metrics> => fetch('/api/metrics').then((r) => (r.ok ? r.json() : Promise.reject(r.status)))
export const getSamples = (): Promise<Sample[]> => fetch('/api/samples').then((r) => (r.ok ? r.json() : []))
export const getHealth = () => fetch('/api/health').then((r) => r.json()).catch(() => null)

/** Server-rendered PDF of a result the browser already holds (the server stores nothing). */
export async function downloadReport(result: Prediction, meta: Meta, caseId: string, note?: string) {
  const r = await fetch('/api/report', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ result, meta, case_id: caseId, note }) })
  if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail ?? `HTTP ${r.status}`)
  const url = URL.createObjectURL(await r.blob())
  const a = document.createElement('a'); a.href = url; a.download = `omni-oral-${caseId}.pdf`; document.body.appendChild(a); a.click(); a.remove()
  setTimeout(() => URL.revokeObjectURL(url), 4000)
}
