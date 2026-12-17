import type { MouseEvent, ReactNode } from 'react';
import type { MonitoringView } from '../useMonitoring';

export const pages = {
  '/monitoring': { name: 'Giám sát', title: 'Giám sát trực tiếp', description: 'Camera · Nhận diện hành vi · Cảnh báo' },
  '/history': { name: 'Lịch sử', title: 'Lịch sử sự kiện', description: 'Các sự kiện đã xác nhận và kết thúc' },
  '/statistics': { name: 'Thống kê', title: 'Thống kê phiên', description: 'Số liệu của phiên giám sát hiện tại' },
  '/settings': { name: 'Cài đặt', title: 'Cài đặt', description: 'Thông tin hệ thống và cấu hình mặc định' },
} as const;

export type Page = keyof typeof pages;
const routes = Object.keys(pages) as Page[];

export function currentPage(): Page {
  const path = location.pathname.replace(/\/$/, '');
  return routes.find((route) => route === path) ?? '/monitoring';
}

const connectionLabels = {
  loading: 'Đang kết nối',
  connected: 'Đã kết nối backend',
  disconnected: 'Mất kết nối backend',
};

interface Props {
  page: Page;
  connection: MonitoringView['connection'];
  navigate: (page: Page) => void;
  refresh: () => void;
  children: ReactNode;
}

export function AppLayout({ page, connection, navigate, refresh, children }: Props) {
  function follow(event: MouseEvent<HTMLAnchorElement>, route: Page) {
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey || event.button !== 0) return;
    event.preventDefault();
    navigate(route);
  }

  return (
    <>
      <a className="skip-link" href="#main">Đến nội dung chính</a>
      <aside className="sidebar">
        <a className="brand" href="/monitoring" onClick={(event) => follow(event, '/monitoring')}>
          <span className="brand-mark" aria-hidden="true">D</span>
          <span>DriveGuard<small>AI / MONITOR</small></span>
        </a>
        <nav aria-label="Điều hướng chính">
          {routes.map((route, index) => (
            <a key={route} href={route} aria-current={page === route ? 'page' : undefined}
              onClick={(event) => follow(event, route)}>
              <span className="nav-index" aria-hidden="true">0{index + 1}</span>
              {pages[route].name}
            </a>
          ))}
        </nav>
        <div className="sidebar-footer">DriveGuard AI</div>
      </aside>
      <main className="workspace" id="main" tabIndex={-1}>
        <header className="page-header">
          <div>
            <h1>{pages[page].title}</h1>
            <p>{pages[page].description}</p>
          </div>
          <span className={`connection ${connection}`} role="status">
            <i />{connectionLabels[connection]}
          </span>
        </header>
        {connection === 'disconnected' && (
          <div className="connection-message">
            <span>Chưa nhận được dữ liệu từ backend. Đang tự thử kết nối lại.</span>
            <button className="button" onClick={refresh}>Thử lại</button>
          </div>
        )}
        {children}
      </main>
    </>
  );
}
