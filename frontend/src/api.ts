export type BehaviorCode = 'B01' | 'B02' | 'B03' | 'B04';
export type RawSignal = 'YES' | 'NO' | 'UNKNOWN';
export type TemporalState = 'NORMAL' | 'SUSPECTED' | 'CONFIRMED' | 'UNKNOWN';
export type Phase = 'idle' | 'starting' | 'running' | 'stopping' | 'error';
export type Command = 'start' | 'stop' | 'calibrate';

export interface BehaviorStatus {
  behavior_code: BehaviorCode;
  raw_signal: RawSignal;
  raw_reason: string;
  temporal_state: TemporalState;
  temporal_reason: string;
  yes_duration_seconds: number;
  event_id: string | null;
}

export interface Persistence {
  ready: boolean;
  degraded: boolean;
  pending: number;
  lost_events: number;
  last_error: string | null;
}

interface AudioStatus {
  intent: { intent_id: string; event_id: string; behavior: BehaviorCode };
  state: 'queued' | 'playing' | 'completed' | 'muted' | 'dropped' | 'failed';
  reason: string | null;
}

export interface Snapshot {
  phase: Phase;
  source: string | null;
  error: string | null;
  calibrated: boolean;
  elapsed_seconds: number;
  confirmed_events: number;
  completed_events: number;
  alert_intents: number;
  raw_frame_sequence: number | null;
  behaviors: BehaviorStatus[];
  audio: { enabled: boolean; queued: number; active: AudioStatus | null; latest: AudioStatus | null };
  persistence: Persistence;
}

interface Health {
  status: string;
  monitoring_phase: Phase;
  persistence: Persistence;
}

export interface HistoryEvent {
  id: string;
  behavior_code: BehaviorCode;
  started_at: string;
  ended_at: string;
  duration_ms: number;
}

export class ApiError extends Error {
  constructor(readonly status: number, readonly detail?: string) {
    super(detail ?? `HTTP ${status}`);
  }
}

async function request<T>(path: string, signal: AbortSignal, method = 'GET') {
  const response = await fetch(`/api${path}`, {
    method, signal, cache: 'no-store', headers: { Accept: 'application/json' },
  });
  if (!response.ok) {
    const error: { detail?: unknown } | undefined = await response.json().catch(() => undefined);
    throw new ApiError(response.status, typeof error?.detail === 'string' ? error.detail : undefined);
  }
  return { status: response.status, data: (await response.json()) as T };
}

export const api = {
  health: (signal: AbortSignal) => request<Health>('/health', signal),
  status: (signal: AbortSignal) => request<Snapshot>('/monitoring/status', signal),
  command: (command: Command, signal: AbortSignal) =>
    request<Snapshot>(`/monitoring/${command}`, signal, 'POST'),
  history: (signal: AbortSignal) => request<{ items: HistoryEvent[] }>('/events?limit=50', signal),
};
