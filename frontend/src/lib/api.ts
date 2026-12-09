import {
  deleteMockHistory,
  getMockBenchmark,
  getMockHealth,
  getMockHistory,
  getMockHistoryDetail,
  getMockSamples,
  runMockInspection,
} from './mockPreview';
import type {
  BenchmarkReport,
  HealthResponse,
  HistorySummary,
  InspectionResult,
  SampleItem,
} from './types';

export type DataSourceMode = 'auto' | 'local-preview';

const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL ?? '').trim().replace(/\/+$/, '');

export function apiUrl(path: string): string {
  if (!path) return path;
  if (/^(https?:)?\/\//i.test(path) || path.startsWith('data:') || path.startsWith('blob:')) {
    return path;
  }
  const normalized = path.startsWith('/') ? path : `/${path}`;
  return API_BASE_URL ? `${API_BASE_URL}${normalized}` : normalized;
}

let preferredMode: DataSourceMode = 'auto';

export function getPreferredDataMode(): DataSourceMode {
  return preferredMode;
}

export function setPreferredDataMode(mode: DataSourceMode): void {
  preferredMode = mode;
}

async function fetchJsonWithTimeout<T>(url: string, init?: RequestInit, timeoutMs = 4500): Promise<T> {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    const response = await fetch(url, { ...init, signal: controller.signal });
    if (!response.ok) {
      const detail = await response.text().catch(() => '');
      throw new Error(`HTTP ${response.status}${detail ? `: ${detail}` : ''}`);
    }
    return (await response.json()) as T;
  } finally {
    window.clearTimeout(timer);
  }
}

function normalizeVisuals(raw: Record<string, unknown> | undefined) {
  if (!raw) {
    return { original_url: '', lab_url: '', mask_url: '', overlay_url: '' };
  }
  const pick = (...keys: string[]): string => {
    for (const k of keys) {
      const v = raw[k];
      if (typeof v === 'string' && v.length > 0) return v;
    }
    return '';
  };
  return {
    original_url: apiUrl(pick('original_url', 'original', 'original_path')),
    lab_url: apiUrl(pick('lab_url', 'lab', 'lab_path')),
    mask_url: apiUrl(pick('mask_url', 'mask', 'mask_path')),
    overlay_url: apiUrl(pick('overlay_url', 'overlay', 'overlay_path')),
  };
}

function normalizeInspection(raw: Record<string, unknown>): InspectionResult {
  const visuals = normalizeVisuals((raw.visuals as Record<string, unknown> | undefined) ?? raw);
  return {
    ...(raw as unknown as InspectionResult),
    visuals,
    source: 'api',
  };
}

export async function fetchHealth(): Promise<{ data: HealthResponse; backendReachable: boolean }> {
  if (preferredMode === 'local-preview') {
    return { data: getMockHealth(), backendReachable: false };
  }
  try {
    const data = await fetchJsonWithTimeout<HealthResponse>(apiUrl('/api/health'), undefined, 2500);
    return { data, backendReachable: true };
  } catch {
    return { data: getMockHealth(), backendReachable: false };
  }
}

export async function fetchSamples(): Promise<{ items: SampleItem[]; source: 'api' | 'local-preview' }> {
  if (preferredMode === 'local-preview') {
    return { items: getMockSamples(), source: 'local-preview' };
  }
  try {
    const raw = await fetchJsonWithTimeout<SampleItem[] | { samples: SampleItem[] }>(
      apiUrl('/api/samples'),
      undefined,
      2500,
    );
    const items = (Array.isArray(raw) ? raw : raw.samples ?? []).map((item) => ({
      ...item,
      url: apiUrl(item.url),
    }));
    if (items.length === 0) {
      return { items: getMockSamples(), source: 'local-preview' };
    }
    return { items, source: 'api' };
  } catch {
    return { items: getMockSamples(), source: 'local-preview' };
  }
}

export async function inspectCoffeeImage(params: {
  file?: File;
  sampleId?: string;
}): Promise<InspectionResult> {
  if (preferredMode === 'local-preview') {
    return runMockInspection({ ...params, mode: 'single' });
  }

  const formData = new FormData();
  if (params.file) {
    formData.append('file', params.file);
  }
  if (params.sampleId) {
    formData.append('sample_id', params.sampleId);
  }
  formData.append('mode', 'single');

  try {
    const raw = await fetchJsonWithTimeout<Record<string, unknown>>(
      apiUrl('/api/inspect'),
      { method: 'POST', body: formData },
      15000,
    );
    return normalizeInspection(raw);
  } catch (err) {
    // Only auto-fallback on network / proxy unreachable (502/503/504/TypeError/Abort),
    // not on explicit 400 validation errors from a live FastAPI backend.
    const message = err instanceof Error ? err.message : '';
    if (message.startsWith('HTTP 4')) {
      throw err;
    }
    return runMockInspection({ ...params, mode: 'single' });
  }
}

export async function fetchBenchmark(): Promise<BenchmarkReport> {
  if (preferredMode === 'local-preview') {
    return getMockBenchmark();
  }
  try {
    const data = await fetchJsonWithTimeout<BenchmarkReport>(apiUrl('/api/benchmark'), undefined, 3500);
    return { ...data, source: 'api' };
  } catch {
    return getMockBenchmark();
  }
}

export async function fetchHistory(filters?: {
  mode?: string;
  label?: string;
  limit?: number;
  offset?: number;
}): Promise<{ items: HistorySummary[]; source: 'api' | 'local-preview' }> {
  if (preferredMode === 'local-preview') {
    return { items: getMockHistory(filters), source: 'local-preview' };
  }

  const searchParams = new URLSearchParams();
  if (filters?.mode && filters.mode !== 'all') searchParams.set('mode', filters.mode);
  if (filters?.label && filters.label !== 'all') searchParams.set('label', filters.label);
  if (filters?.limit) searchParams.set('limit', String(filters.limit));
  if (filters?.offset) searchParams.set('offset', String(filters.offset));
  const query = searchParams.toString();

  try {
    const raw = await fetchJsonWithTimeout<HistorySummary[] | { items: HistorySummary[] }>(
      apiUrl(`/api/history${query ? `?${query}` : ''}`),
      undefined,
      3000,
    );
    const items = (Array.isArray(raw) ? raw : raw.items ?? []).map((row) => ({
      ...row,
      overlay_path: row.overlay_path ? apiUrl(row.overlay_path) : row.overlay_path,
      source: 'api' as const,
    }));
    return { items, source: 'api' };
  } catch {
    return { items: getMockHistory(filters), source: 'local-preview' };
  }
}

export async function fetchHistoryDetail(id: string | number): Promise<InspectionResult> {
  if (preferredMode === 'local-preview' || String(id).startsWith('local-') || String(id).startsWith('seed-')) {
    const mock = getMockHistoryDetail(id);
    if (!mock) throw new Error('Detail riwayat lokal tidak ditemukan.');
    return mock;
  }

  try {
    const raw = await fetchJsonWithTimeout<Record<string, unknown>>(
      apiUrl(`/api/history/${id}`),
      undefined,
      4000,
    );
    return normalizeInspection(raw);
  } catch (err) {
    const mock = getMockHistoryDetail(id);
    if (mock) return mock;
    throw err;
  }
}

export async function deleteHistoryRecord(id: string | number): Promise<void> {
  if (preferredMode === 'local-preview' || String(id).startsWith('local-') || String(id).startsWith('seed-')) {
    deleteMockHistory(id);
    return;
  }
  try {
    const res = await fetch(apiUrl(`/api/history/${id}`), { method: 'DELETE' });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
  } catch {
    deleteMockHistory(id);
  }
}
