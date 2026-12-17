import { useEffect, useRef, useState } from 'react';
import { api, ApiError } from './api';
import type { Command, Snapshot } from './api';

export interface MonitoringView {
  connection: 'loading' | 'connected' | 'disconnected';
  snapshot: Snapshot | null;
  pending: Command | null;
  notice: string | null;
  commandError: string | null;
}

const initialView: MonitoringView = {
  connection: 'loading', snapshot: null, pending: null, notice: null, commandError: null,
};

const commandName = { start: 'Bắt đầu', stop: 'Dừng', calibrate: 'Hiệu chỉnh' };

function commandError(command: Command, error: unknown) {
  if (error instanceof ApiError && error.status === 409) {
    return `${commandName[command]} chưa khả dụng ở trạng thái giám sát hiện tại.`;
  }
  if (error instanceof ApiError && error.status === 503 && error.detail) {
    return `${commandName[command]} thất bại. ${error.detail}`;
  }
  return `Chưa xác nhận được yêu cầu ${commandName[command].toLowerCase()}. Hãy kiểm tra trạng thái mới nhất.`;
}

export function createMonitoring(onChange: (view: MonitoringView) => void, transport = api) {
  let view = initialView;
  let revision = 0;
  let stopped = false;
  let timer: ReturnType<typeof setTimeout> | undefined;
  let polling: Promise<void> | null = null;
  let read: AbortController | null = null;
  let action: AbortController | null = null;

  function update(patch: Partial<MonitoringView>) {
    if (stopped) return;
    view = { ...view, ...patch };
    onChange(view);
  }

  function poll() {
    if (stopped || action || polling) return;
    clearTimeout(timer);
    const generation = revision;
    const controller = new AbortController();
    read = controller;
    const timeout = setTimeout(() => controller.abort(), 4000);
    polling = (async () => {
      if (view.connection !== 'connected') await transport.health(controller.signal);
      const { data } = await transport.status(controller.signal);
      if (generation === revision) update({ connection: 'connected', snapshot: data });
    })().catch(() => {
      if (generation === revision) update({ connection: 'disconnected', snapshot: null });
    }).finally(() => {
      clearTimeout(timeout);
      read = null;
      polling = null;
      if (!stopped && !action) timer = setTimeout(poll, 1000);
    });
  }

  async function send(command: Command) {
    if (stopped || action || view.connection !== 'connected') return;
    clearTimeout(timer);
    revision += 1;
    read?.abort();
    const controller = new AbortController();
    action = controller;
    update({ pending: command, commandError: null, notice: null });
    const timeout = setTimeout(() => controller.abort(), 8000);
    try {
      const { status, data } = await transport.command(command, controller.signal);
      const notice = command === 'calibrate'
        ? 'Đã gửi yêu cầu hiệu chỉnh. Hãy nhìn thẳng và xem trạng thái hiệu chỉnh bên dưới.'
        : status === 202 && command === 'start' ? 'Đã gửi yêu cầu mở camera.'
        : status === 202 ? 'Backend đang hoàn tất việc dừng phiên.' : null;
      update({ snapshot: data, notice });
    } catch (error) {
      update({ commandError: commandError(command, error) });
    } finally {
      clearTimeout(timeout);
      // Keep reads paused until the previous read settles, including its abort.
      await polling;
      action = null;
      update({ pending: null });
      poll();
    }
  }

  return {
    poll,
    send,
    dispose() {
      stopped = true;
      clearTimeout(timer);
      read?.abort();
      action?.abort();
    },
  };
}

export function useMonitoring() {
  const [view, setView] = useState(initialView);
  const controller = useRef<ReturnType<typeof createMonitoring>>(null);
  useEffect(() => {
    const monitor = createMonitoring(setView);
    controller.current = monitor;
    monitor.poll();
    return () => {
      monitor.dispose();
      controller.current = null;
    };
  }, []);
  return {
    ...view,
    send: (command: Command) => controller.current?.send(command),
    refresh: () => controller.current?.poll(),
  };
}

export function cameraAvailable(view: MonitoringView) {
  const state = view.snapshot;
  return view.connection === 'connected' && view.pending !== 'stop' && state?.phase === 'running'
    && state.raw_frame_sequence !== null;
}
