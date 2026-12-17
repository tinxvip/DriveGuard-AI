import { afterEach, describe, expect, it, vi } from 'vitest';
import { openPreview, readMjpeg } from './mjpeg';

const encode = (text: string) => new TextEncoder().encode(text);
const part = (bytes: string) => `--frame\r\nContent-Type: image/jpeg\r\nContent-Length: ${bytes.length}\r\n\r\n${bytes}\r\n`;
function stream(...chunks: string[]) {
  return new ReadableStream<Uint8Array>({
    start(controller) {
      for (const chunk of chunks) controller.enqueue(encode(chunk));
      controller.close();
    },
  });
}

afterEach(() => {
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

describe('MJPEG preview', () => {
  it('handles parts and JPEG payloads split across chunks, then exits at the closing boundary', async () => {
    const sequence = part('image1') + part('image2') + '--frame--\r\n';
    const frames: string[] = [];
    await readMjpeg(stream(sequence.slice(0, 20), sequence.slice(20, 62), sequence.slice(62)), (image) => {
      frames.push(new TextDecoder().decode(image));
    });
    expect(frames).toEqual(['image1', 'image2']);
  });

  it('rejects oversized payload declarations and invalid delimiters', async () => {
    await expect(readMjpeg(stream(part('foo').replace('Length: 3', 'Length: 99999999')), vi.fn()))
      .rejects.toThrow('Invalid MJPEG part');
    await expect(readMjpeg(stream(part('foo').slice(0, -2) + 'xx'), vi.fn()))
      .rejects.toThrow('Invalid MJPEG delimiter');
  });

  it('retries temporary HTTP 503 and an ended stream with a bounded budget', async () => {
    vi.useFakeTimers();
    let attempt = 0;
    const fetcher = vi.fn(async () => ++attempt === 2
      ? new Response(stream(part('frame') + '--frame--\r\n'))
      : new Response(null, { status: 503 }));
    vi.stubGlobal('fetch', fetcher);
    const state = vi.fn();
    const jpeg = vi.fn();
    const close = openPreview(state, jpeg);
    await vi.advanceTimersByTimeAsync(10_000);
    expect(jpeg).toHaveBeenCalledTimes(1);
    expect(state).toHaveBeenCalledWith('live');
    expect(state).toHaveBeenLastCalledWith('unavailable');
    expect(fetcher).toHaveBeenCalledTimes(5);
    close();
  });

  it('cancels a pending retry when the stream is no longer needed', async () => {
    vi.useFakeTimers();
    const fetcher = vi.fn(async () => new Response(null, { status: 503 }));
    vi.stubGlobal('fetch', fetcher);
    const state = vi.fn();
    const close = openPreview(state, vi.fn());
    await vi.advanceTimersByTimeAsync(0);
    expect(state).toHaveBeenLastCalledWith('retrying');
    close();
    await vi.advanceTimersByTimeAsync(10_000);
    expect(fetcher).toHaveBeenCalledTimes(1);
  });

  it('aborts a stream that never supplies a frame and retries after the watchdog', async () => {
    vi.useFakeTimers();
    const fetcher = vi.fn((_url: string, options: RequestInit) => new Promise<Response>((_resolve, reject) => {
      options.signal?.addEventListener('abort', () => reject(new DOMException('Aborted', 'AbortError')));
    }));
    vi.stubGlobal('fetch', fetcher);
    const state = vi.fn();
    const close = openPreview(state, vi.fn());
    await vi.advanceTimersByTimeAsync(2999);
    expect(fetcher.mock.calls[0][1].signal?.aborted).toBe(false);
    await vi.advanceTimersByTimeAsync(1);
    expect(fetcher.mock.calls[0][1].signal?.aborted).toBe(true);
    expect(state).toHaveBeenLastCalledWith('retrying');
    await vi.advanceTimersByTimeAsync(350);
    expect(fetcher).toHaveBeenCalledTimes(2);
    close();
  });
});
