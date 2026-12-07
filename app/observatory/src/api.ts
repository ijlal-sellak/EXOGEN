export interface Target { name: string; tic: number | null; ra: number; dec: number; source: string; source_url: string }
export interface Observations {
  target: Target;
  status: 'available' | 'no_tess_observations' | 'no_compatible_product';
  sectors: number[];
  compatible_sectors: number[];
  products: {sector: number; author: string; cadence_seconds: number; filename: string}[];
  automatic_sector: number | null;
}
export type ObservationLookup =
  {query: string; state: 'loading'} |
  {query: string; state: 'error'; error: string} |
  {query: string; state: 'ready'; data: Observations};
export interface Health { backend: string; engine: string; gemini: string; demo: string | null }
export interface Candidate { period_days: number; duration_hours: number; depth_ppm: number; depth_snr: number; observed_events: number }
export type Data = Record<string, unknown>;
export interface Evidence {
  evidence_id: string; tool: string; status: string; measurements: Data; units: Record<string,string>;
  uncertainty?: string; interpretation: string; limitations?: string[];
}
export interface Activity extends Data { event: string; elapsed_seconds: number; tool?: string; mode?: string; evidence_id?: string }
export interface Hypothesis { hypothesis: string; title: string; qualitative_assessment: string;
  supporting_evidence: string[]; contradictory_evidence: string[]; missing_evidence: string[]; follow_up: string[] }
export interface Session {
  research_id: string; target: string; objective: string; tic_id: number | null; sector: number | null;
  provider: string; elapsed_seconds: number; tool_calls: number; llm_calls: number; blind_assessment?: string;
  stopping_reason?: string; current_action?: {tool: string};
  initial_plan?: {focus: string; experiments: string[]}; plan_revisions?: {experiments: string[]}[];
  detection?: Candidate; blind_evidence: Evidence[]; hypotheses: Hypothesis[];
  unresolved_questions: string[]; benchmark?: Data;
}
export interface Summary { id: string; target: string; created_at: string; provider: string; assessment: string;
  runtime: number; tool_calls: number; status: string; mode: string; tic: number | null; sector: number | null }
export interface ArchiveEntry { summary: Summary; report: Session; activity: Activity[]; artifacts: string[] }
export interface Job { id: string; status: string; can_resume: boolean; error?: string;
  stopping_reason?: string | null; assessment?: string | null }
export interface JobEvent { job: Job; session: Session }
export interface Config {
  target: string; objective: string; sector: number | null; provider: string; max_runtime: number;
  max_tool_calls: number; max_iterations: number; reference: boolean; reuse_demo_photometry: boolean;
}

export const defaultConfig: Config = {
  target:'WASP-18', objective:'Investigate the transit signal and evaluate competing scientific explanations.',
  sector:null, provider:'deterministic', max_runtime:180, max_tool_calls:15, max_iterations:18,
  reference:false, reuse_demo_photometry:false
};
export const defaultTarget: Target = {
  name:'WASP-18', tic:100100827, ra:24.3544617, dec:-45.67779,
  source:'STScI JWST proposal 1541 (SIMBAD, J2000)',
  source_url:'https://www.stsci.edu/jwst-program-info/download/jwst/pdf/1541/'
};

export async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch('/api' + path, init);
  if (!response.ok) {
    const body = await response.json().catch(() => null) as {detail?: unknown} | null;
    throw new Error(typeof body?.detail === 'string' ? body.detail : 'Request failed (' + response.status + ').');
  }
  return response.json() as Promise<T>;
}
export const post = <T,>(path: string, data?: unknown) => api<T>(path, {method:'POST',
  ...(data === undefined ? {} : {headers:{'Content-Type':'application/json'}, body:JSON.stringify(data)})});
export const title = (value?: string | null) => value ? value.replaceAll('_',' ').replace(/^./, letter => letter.toUpperCase()) : 'Unavailable';
export const numeric = (value: unknown, options?: Intl.NumberFormatOptions) =>
  typeof value === 'number' && Number.isFinite(value) ? value.toLocaleString('en-US', options) : 'Unavailable';
export const fixed = (value: unknown, places: number) =>
  typeof value === 'number' && Number.isFinite(value) ? value.toFixed(places) : 'Unavailable';
export const terminal = (job?: Job | null) => !!job && ['completed','cancelled','failed'].includes(job.status);
export const jobLabel = (job?: Job | null) => title(job?.stopping_reason ?? job?.status);
export const artifact = (id: string, name: string) => '/api/sessions/' + id + '/artifacts/' + encodeURIComponent(name);
export const message = (error: unknown) => error instanceof Error ? error.message : 'Request failed.';
