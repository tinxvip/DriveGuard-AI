import { afterEach, describe, expect, it, vi } from 'vitest';
import { api, ApiError } from './api';

afterEach(() => vi.unstubAllGlobals());

describe('M05 REST contract', () => {
  it('uses the approved paths and sends commands as POST', async () => {
    const fetcher = vi.fn(async () => Response.json({}, { status: 202 }));
    vi.stubGlobal('fetch', fetcher);
    const { signal } = new AbortController();

    await api.health(signal);
    await api.status(signal);
    for (const command of ['start', 'stop', 'calibrate'] as const) await api.command(command, signal);
    await api.history(signal);

    expect(fetcher.mock.calls).toEqual([
      ['/api/health', expect.objectContaining({ method: 'GET', signal })],
      ['/api/monitoring/status', expect.objectContaining({ method: 'GET', signal })],
      ['/api/monitoring/start', expect.objectContaining({ method: 'POST', signal })],
      ['/api/monitoring/stop', expect.objectContaining({ method: 'POST', signal })],
      ['/api/monitoring/calibrate', expect.objectContaining({ method: 'POST', signal })],
      ['/api/events?limit=50', expect.objectContaining({ method: 'GET', signal })],
    ]);
  });

  it('reports unavailable history with the server status', async () => {
    vi.stubGlobal('fetch', async () => Response.json({ detail: 'Event history unavailable' }, { status: 503 }));
    const error = api.history(new AbortController().signal);
    await expect(error).rejects.toBeInstanceOf(ApiError);
    await expect(error).rejects.toMatchObject({ status: 503, detail: 'Event history unavailable' });
  });
});
