import { useEffect, useState } from 'react';
import { api, ApiError } from '../api';
import type { HistoryEvent } from '../api';
import { behaviors, localTime } from '../presentation';

const seconds = new Intl.NumberFormat('vi-VN', { maximumFractionDigits: 3 });

type Result = { items: HistoryEvent[] } | { error: string } | null;

export function History() {
  const [result, setResult] = useState<Result>(null);
  const [reload, setReload] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    let active = true;
    const timeout = setTimeout(() => controller.abort(), 4000);
    void api.history(controller.signal).then(({ data }) => {
      if (active) setResult(data);
    }).catch((error: unknown) => {
      if (active) setResult({
        error: error instanceof ApiError && error.status === 503
          ? 'Backend hiện không đọc được lịch sử.'
          : 'Chưa tải được lịch sử. Hãy kiểm tra kết nối backend.',
      });
    }).finally(() => clearTimeout(timeout));
    return () => {
      active = false;
      clearTimeout(timeout);
      controller.abort();
    };
  }, [reload]);

  function refresh() {
    setResult(null);
    setReload((value) => value + 1);
  }

  return (
    <section className="panel data-panel" aria-labelledby="history-title">
      <div className="panel-heading">
        <h2 id="history-title">Sự kiện gần đây</h2>
        <button className="button" onClick={refresh} disabled={result === null}>
          {result && 'error' in result ? 'Thử lại' : 'Làm mới'}
        </button>
      </div>
      {result === null ? <p className="empty-state" role="status">Đang tải lịch sử…</p>
        : 'error' in result ? <p className="empty-state error" role="alert">{result.error}</p>
        : result.items.length === 0 ? <p className="empty-state">Chưa có sự kiện đã hoàn tất.</p>
        : (
          <div className="table-scroll">
            <table>
              <caption className="sr-only">Tối đa 50 sự kiện hoàn tất gần nhất theo giờ địa phương</caption>
              <thead><tr><th scope="col">Hành vi</th><th scope="col">Bắt đầu</th>
                <th scope="col">Kết thúc</th><th scope="col">Thời lượng</th></tr></thead>
              <tbody>
                {result.items.map((item) => (
                  <tr key={item.id}>
                    <td><span className="behavior-code">{item.behavior_code}</span> {behaviors[item.behavior_code]}</td>
                    <td><time dateTime={item.started_at}>{localTime(item.started_at)}</time></td>
                    <td><time dateTime={item.ended_at}>{localTime(item.ended_at)}</time></td>
                    <td>{seconds.format(item.duration_ms / 1000)} s</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
    </section>
  );
}
