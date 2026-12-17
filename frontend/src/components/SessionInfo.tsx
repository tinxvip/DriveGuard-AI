import type { Command } from '../api';
import { audioLabel, duration, phaseLabels } from '../presentation';
import type { MonitoringView } from '../useMonitoring';

export function SessionInfo({ view, send }: { view: MonitoringView; send: (command: Command) => void }) {
  const { snapshot, connection, pending, notice, commandError } = view;
  const phase = snapshot?.phase;
  const connected = connection === 'connected';
  const running = connected && phase === 'running';
  const cameraHasFrame = running && snapshot !== null && snapshot.raw_frame_sequence !== null;
  const canStart = connected && !pending && (phase === 'idle' || phase === 'error');
  const canStop = connected && !pending && (phase === 'running' || phase === 'starting' || phase === 'error');
  const canCalibrate = cameraHasFrame && !pending;
  return (
    <section className="panel session-panel" aria-labelledby="session-title">
      <div className="session-main">
        <div>
          <h2 id="session-title">Thông tin phiên giám sát</h2>
          <p className="session-status">
            {phase ? phaseLabels[phase] : 'Chưa có dữ liệu phiên'}
            {snapshot && phase !== 'idle' && <> <span aria-hidden="true">·</span> {duration(snapshot.elapsed_seconds)}</>}
          </p>
        </div>
        <div className="controls">
          <button className="button primary" disabled={!canStart} onClick={() => send('start')}>
            {pending === 'start' ? 'Đang gửi…' : 'Bắt đầu giám sát'}
          </button>
          <button className="button danger" disabled={!canStop} onClick={() => send('stop')}>
            {pending === 'stop' ? 'Đang dừng…' : 'Dừng giám sát'}
          </button>
          <button className="button" disabled={!canCalibrate} onClick={() => send('calibrate')}>
            {pending === 'calibrate' ? 'Đang gửi…' : 'Hiệu chỉnh'}
          </button>
        </div>
      </div>
      {snapshot && (
        <div className="session-meta">
          <span>Hiệu chỉnh <strong>{snapshot.calibrated ? 'Đã hiệu chỉnh' : 'Chưa hiệu chỉnh'}</strong></span>
          <span>Âm thanh <strong>{audioLabel(snapshot.audio)}</strong></span>
          <span>Sự kiện đã xác nhận <strong>{snapshot.confirmed_events}</strong></span>
        </div>
      )}
      {snapshot?.error && <p className="message error" role="alert">{snapshot.error}</p>}
      {snapshot?.persistence.degraded && (
        <p className="message warning" role="status">
          Lịch sử có thể bị thiếu. Sự kiện không lưu được: {snapshot.persistence.lost_events}.
          {snapshot.persistence.last_error && <> {snapshot.persistence.last_error}</>}
        </p>
      )}
      {notice && <p className="message" role="status">{notice}</p>}
      {commandError && <p className="message error" role="alert">{commandError}</p>}
    </section>
  );
}
