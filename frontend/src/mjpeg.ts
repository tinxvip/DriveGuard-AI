const HEADER_LIMIT = 1024;
const JPEG_LIMIT = 4 * 1024 * 1024;
const headerEnd = '\r\n\r\n';
const retryDelays = [350, 750, 1500, 3000];

/** Consume the backend's length-delimited parts without retaining a frame queue. */
export async function readMjpeg(
  stream: ReadableStream<Uint8Array>,
  onJpeg: (bytes: Uint8Array<ArrayBuffer>) => void,
) {
  const reader = stream.getReader();
  let buffer = new Uint8Array(0);
  let length = 0;
  const decoder = new TextDecoder();

  try {
    while (true) {
      const { done, value } = await reader.read();
      if (done) return;
      const joined = new Uint8Array(buffer.length + value.length);
      joined.set(buffer);
      joined.set(value, buffer.length);
      buffer = joined;

      while (buffer.length) {
        if (!length) {
          const header = decoder.decode(buffer.subarray(0, HEADER_LIMIT));
          const offset = header.indexOf(headerEnd);
          if (header.startsWith('--frame--\r\n')) return;
          if (offset < 0) {
            if (buffer.length >= HEADER_LIMIT) throw new Error('MJPEG header exceeds limit');
            break;
          }
          const match = /^--frame\r\nContent-Type: image\/jpeg\r\nContent-Length: (\d+)$/i
            .exec(header.slice(0, offset));
          length = Number(match?.[1]);
          if (!Number.isSafeInteger(length) || length < 1 || length > JPEG_LIMIT) {
            throw new Error('Invalid MJPEG part');
          }
          buffer = buffer.subarray(offset + headerEnd.length);
        }
        if (buffer.length < length + 2) break;
        if (buffer[length] !== 13 || buffer[length + 1] !== 10) throw new Error('Invalid MJPEG delimiter');
        onJpeg(buffer.slice(0, length));
        buffer = buffer.subarray(length + 2);
        length = 0;
      }
    }
  } finally {
    await reader.cancel().catch(() => undefined);
    reader.releaseLock();
  }
}

export type PreviewState = 'connecting' | 'live' | 'retrying' | 'unavailable';

export function openPreview(onState: (state: PreviewState) => void, onJpeg: (bytes: Uint8Array<ArrayBuffer>) => void) {
  let stopped = false;
  let controller: AbortController | undefined;
  let retry: ReturnType<typeof setTimeout> | undefined;
  let failures = 0;

  async function connect() {
    const attempt = new AbortController();
    controller = attempt;
    let watchdog: ReturnType<typeof setTimeout> | undefined;
    let liveSince: number | undefined;
    function armWatchdog() {
      clearTimeout(watchdog);
      watchdog = setTimeout(() => attempt.abort(), 3000);
    }
    armWatchdog();
    try {
      const response = await fetch('/api/video/stream', { signal: attempt.signal, cache: 'no-store' });
      if (!response.ok || !response.body) return;
      await readMjpeg(response.body, (frame) => {
        if (stopped || attempt.signal.aborted) return;
        armWatchdog();
        if (liveSince === undefined) {
          liveSince = performance.now();
          onState('live');
        } else if (performance.now() - liveSince >= 3000) {
          failures = 0;
        }
        onJpeg(frame);
      });
    } catch {
      // HTTP failures, interrupted reads and the no-frame watchdog all use the retry budget.
    } finally {
      attempt.abort();
      if (watchdog !== undefined) clearTimeout(watchdog);
      if (!stopped) {
        const delay = retryDelays[failures++];
        if (delay === undefined) onState('unavailable');
        else {
          onState('retrying');
          retry = setTimeout(() => void connect(), delay);
        }
      }
    }
  }

  onState('connecting');
  void connect();
  return () => {
    stopped = true;
    clearTimeout(retry);
    controller?.abort();
  };
}
