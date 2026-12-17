import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import type { BehaviorStatus, Snapshot } from './api';
import { driverState } from './presentation';
import { cameraAvailable, createMonitoring } from './useMonitoring';
import type { MonitoringView } from './useMonitoring';

const persistence = { ready: true, degraded: false, pending: 0, lost_events: 0, last_error: null };
const behavior: BehaviorStatus = {
  behavior_code: 'B01', raw_signal: 'NO', raw_reason: 'test', temporal_state: 'NORMAL',
  temporal_reason: 'test', event_id: null, yes_duration_seconds: 0,
};
const normal = (['B01', 'B02', 'B03', 'B04'] as const).map((behavior_code) => ({ ...behavior, behavior_code }));

function snapshot(phase: Snapshot['phase'] = 'running'): Snapshot {
  return {
    phase, source: 'live', error: null, calibrated: false, elapsed_seconds: 1, confirmed_events: 0,
    completed_events: 0, alert_intents: 0, raw_frame_sequence: phase === 'running' ? 2 : null,
    behaviors: normal, audio: { enabled: false, queued: 0, active: null, latest: null }, persistence,
  };
}

describe('monitoring lifecycle', () => {
  beforeEach(() => vi.useFakeTimers());
  afterEach(() => vi.useRealTimers());

  function setup() {
    const current = vi.fn<(view: MonitoringView) => void>();
    const transport = {
      health: vi.fn(async () => ({ status: 200, data: { status: 'ok', monitoring_phase: 'running' as const, persistence } })),
      status: vi.fn(async (_signal: AbortSignal) => ({ status: 200, data: snapshot() })),
      command: vi.fn(async () => ({ status: 200, data: snapshot('idle') })),
      history: vi.fn(async () => ({ status: 200, data: { items: [] } })),
    };
    return {
      transport, latest: () => current.mock.lastCall?.[0], monitor: createMonitoring(current, transport), current,
    };
  }

  it('keeps exactly one status request pending', async () => {
    const { transport, monitor } = setup();
    transport.status.mockImplementationOnce(() => new Promise(() => {}));
    monitor.poll();
    await vi.advanceTimersByTimeAsync(0);
    monitor.poll();
    await vi.advanceTimersByTimeAsync(1500);
    expect(transport.status).toHaveBeenCalledTimes(1);
    monitor.dispose();
  });

  it('discards a stale read that arrives after stop and pauses polling during the transition', async () => {
    let resolve!: (response: { status: number; data: Snapshot }) => void;
    const { transport, monitor, latest, current } = setup();
    monitor.poll();
    await vi.advanceTimersByTimeAsync(0);
    transport.status.mockImplementationOnce(() => new Promise((done) => { resolve = done; }));
    await vi.advanceTimersByTimeAsync(1000);
    const read = transport.status.mock.calls[1][0];
    transport.status.mockResolvedValue({ status: 200, data: snapshot('idle') });
    const stopping = monitor.send('stop');
    void monitor.send('start');
    await vi.advanceTimersByTimeAsync(1100);
    expect(read.aborted).toBe(true);
    expect(latest()?.snapshot?.phase).toBe('idle');
    expect(transport.command).toHaveBeenCalledTimes(1);
    expect(transport.status).toHaveBeenCalledTimes(2);
    const sinceStop = current.mock.calls.length;
    resolve({ status: 200, data: snapshot() });
    await stopping;
    expect(current.mock.calls.slice(sinceStop).every(([view]) => view.snapshot?.phase === 'idle')).toBe(true);
    expect(transport.status).toHaveBeenCalledTimes(3);
    monitor.dispose();
  });

  it('clears stale snapshot and rechecks health after disconnection', async () => {
    const { monitor, transport, latest } = setup();
    monitor.poll();
    await vi.advanceTimersByTimeAsync(0);
    expect(cameraAvailable(latest()!)).toBe(true);
    transport.status.mockRejectedValueOnce(new TypeError('network lost'));
    await vi.advanceTimersByTimeAsync(1000);
    expect(latest()).toMatchObject({ connection: 'disconnected', snapshot: null });
    expect(cameraAvailable(latest()!)).toBe(false);
    await vi.advanceTimersByTimeAsync(1000);
    expect(transport.health).toHaveBeenCalledTimes(2);
    expect(latest()?.connection).toBe('connected');
    monitor.dispose();
  });

  it('reports accepted calibration separately from its actual result', async () => {
    const { monitor, transport, latest } = setup();
    monitor.poll();
    await vi.advanceTimersByTimeAsync(0);
    transport.command.mockResolvedValue({ status: 202, data: snapshot() });
    await monitor.send('calibrate');
    expect(latest()?.notice).toContain('Đã gửi yêu cầu hiệu chỉnh');
    expect(latest()?.snapshot?.calibrated).toBe(false);
    monitor.dispose();
  });

  it('does not open an MJPEG reader while stopping or without a recent frame', () => {
    const view: MonitoringView = { connection: 'connected', snapshot: snapshot(),
      pending: 'stop', notice: null, commandError: null };
    expect(cameraAvailable(view)).toBe(false);
    expect(cameraAvailable({ ...view, pending: null, snapshot: { ...snapshot(), raw_frame_sequence: null } })).toBe(false);
  });
});

describe('temporal presentation', () => {
  it('treats missing evidence and UNKNOWN as distinct from NORMAL', () => {
    expect(driverState(null)).toBe('UNKNOWN');
    expect(driverState({ ...snapshot(), raw_frame_sequence: null })).toBe('UNKNOWN');
    expect(driverState({ ...snapshot(), behaviors: [{ ...behavior, temporal_state: 'UNKNOWN' }, ...normal.slice(1)] }))
      .toBe('UNKNOWN');
    expect(driverState(snapshot())).toBe('NORMAL');
  });

  it('uses confirmed temporal events over suspected events and raw YES alone', () => {
    const state = snapshot();
    expect(driverState({ ...state, behaviors: [{ ...behavior, raw_signal: 'YES' }, ...normal.slice(1)] }))
      .toBe('NORMAL');
    expect(driverState({ ...state, behaviors: [
      { ...behavior, temporal_state: 'SUSPECTED' },
      { ...normal[1], temporal_state: 'CONFIRMED' },
      ...normal.slice(2),
    ] })).toBe('CONFIRMED');
  });
});
