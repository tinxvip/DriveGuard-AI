import type { Snapshot } from '../api';
import { audioLabel, phaseLabels } from '../presentation';

function persistenceLabel(snapshot: Snapshot) {
  if (snapshot.persistence.degraded) return 'Có thể thiếu sự kiện';
  return snapshot.persistence.ready ? 'Sẵn sàng' : 'Chưa sẵn sàng';
}

const sourceLabels: Record<string, string> = {
  live: 'Đang nhận khung hình',
  waiting: 'Đang chờ khung hình',
  recovering: 'Đang khôi phục camera',
  failed: 'Nguồn camera lỗi',
  reset: 'Đang cập nhật nguồn',
  closed: 'Đã đóng camera',
};

export function Settings({ snapshot }: { snapshot: Snapshot | null }) {
  const source = snapshot?.source;
  return (
    <div className="settings">
      <section className="panel data-panel" aria-labelledby="system-title">
        <h2 id="system-title">Thông tin hệ thống</h2>
        <dl className="settings-list">
          <div><dt>Địa chỉ backend cục bộ</dt><dd>127.0.0.1:8000</dd></div>
          <div><dt>Giám sát</dt><dd>{snapshot ? phaseLabels[snapshot.phase] : 'Chưa có dữ liệu'}</dd></div>
          <div><dt>Nguồn camera</dt><dd>{source ? sourceLabels[source] ?? source : '—'}</dd></div>
          <div><dt>Âm thanh tại backend</dt><dd>{snapshot ? audioLabel(snapshot.audio) : '—'}</dd></div>
          <div><dt>Lưu lịch sử</dt><dd>{snapshot ? persistenceLabel(snapshot) : '—'}</dd></div>
          {snapshot?.persistence.degraded && (
            <div><dt>Sự kiện không lưu được</dt><dd>{snapshot.persistence.lost_events}</dd></div>
          )}
        </dl>
      </section>
      <section className="panel data-panel" aria-labelledby="defaults-title">
        <h2 id="defaults-title">Cấu hình mặc định đã nghiệm thu</h2>
        <dl className="settings-list">
          <div><dt>Ngưỡng xác nhận B01 / B02</dt><dd>2 / 2 giây</dd></div>
          <div><dt>Ngưỡng xác nhận B03 / B04</dt><dd>3 / 1,5 giây</dd></div>
          <div><dt>Khoảng nhắc lại theo hành vi</dt><dd>5 giây</dd></div>
          <div><dt>Nhịp YOLO khi giám sát</dt><dd>Mỗi 2 frame xử lý</dd></div>
        </dl>
      </section>
    </div>
  );
}
