import type { Snapshot } from '../api';
import { duration, phaseLabels } from '../presentation';

export function Statistics({ snapshot }: { snapshot: Snapshot | null }) {
  if (!snapshot) {
    return <section className="panel empty-state" role="status">Chưa nhận được số liệu phiên từ backend.</section>;
  }
  return (
    <section className="panel data-panel" aria-labelledby="statistics-title">
      <div className="panel-heading">
        <h2 id="statistics-title">Phiên giám sát</h2>
        <span className="muted">{phaseLabels[snapshot.phase]}</span>
      </div>
      <dl className="metrics">
        <div><dt>Thời gian giám sát</dt><dd>{duration(snapshot.elapsed_seconds)}</dd></div>
        <div><dt>Sự kiện đã xác nhận</dt><dd>{snapshot.confirmed_events}</dd></div>
        <div><dt>Sự kiện đã kết thúc</dt><dd>{snapshot.completed_events}</dd></div>
        <div><dt>Yêu cầu cảnh báo</dt><dd>{snapshot.alert_intents}</dd></div>
      </dl>
    </section>
  );
}
