import type { BehaviorCode, Command } from '../api';
import { BehaviorCard } from '../components/BehaviorCard';
import { CameraPreview } from '../components/CameraPreview';
import { SessionInfo } from '../components/SessionInfo';
import { driverState, temporalLabels } from '../presentation';
import { cameraAvailable } from '../useMonitoring';
import type { MonitoringView } from '../useMonitoring';

const codes: BehaviorCode[] = ['B01', 'B02', 'B03', 'B04'];
const driverDetail = {
  NORMAL: 'Không có cảnh báo',
  SUSPECTED: 'Đang xác nhận theo thời gian',
  CONFIRMED: 'Có hành vi đã xác nhận',
  UNKNOWN: 'Chưa thể xác định trạng thái tài xế',
};

function cameraMessage(view: MonitoringView) {
  if (view.connection === 'disconnected') return 'Mất kết nối backend';
  if (view.connection === 'loading') return 'Đang kết nối backend';
  if (view.pending === 'stop' || view.snapshot?.phase === 'stopping') return 'Đang dừng camera';
  if (view.pending === 'start' || view.snapshot?.phase === 'starting') return 'Đang mở camera';
  if (view.snapshot?.phase === 'running') return 'Đang chờ khung hình từ camera';
  if (view.snapshot?.phase === 'error') return 'Camera hoặc giám sát không khả dụng';
  return 'Camera chưa hoạt động';
}

export function Monitoring({ view, send }: { view: MonitoringView; send: (command: Command) => void }) {
  const snapshot = view.snapshot;
  const state = driverState(snapshot);
  return (
    <>
      <div className="monitoring-grid">
        <CameraPreview available={cameraAvailable(view)} message={cameraMessage(view)} />
        <section className="panel behavior-panel" aria-labelledby="driver-title">
          <h2 id="driver-title">Trạng thái tài xế</h2>
          <div className={`driver-summary ${state.toLowerCase()}`}>
            <strong>{temporalLabels[state]}</strong>
            <span>{driverDetail[state]}</span>
          </div>
          <ul className="behavior-list">
            {codes.map((code) => (
              <BehaviorCard key={code} code={code} status={snapshot?.behaviors.find((item) =>
                item.behavior_code === code)} />
            ))}
          </ul>
        </section>
      </div>
      <SessionInfo view={view} send={send} />
    </>
  );
}
