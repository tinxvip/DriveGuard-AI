import { useEffect, useState } from 'react';
import { AppLayout, currentPage } from './components/AppLayout';
import type { Page } from './components/AppLayout';
import { History } from './pages/History';
import { Monitoring } from './pages/Monitoring';
import { Settings } from './pages/Settings';
import { Statistics } from './pages/Statistics';
import { useMonitoring } from './useMonitoring';

export function App() {
  const [page, setPage] = useState(currentPage);
  const view = useMonitoring();

  useEffect(() => {
    const changed = () => setPage(currentPage());
    addEventListener('popstate', changed);
    return () => removeEventListener('popstate', changed);
  }, []);

  function navigate(next: Page) {
    if (location.pathname !== next) history.pushState(null, '', next);
    setPage(next);
    document.getElementById('main')?.focus();
    window.scrollTo(0, 0);
  }

  return (
    <AppLayout page={page} connection={view.connection} navigate={navigate} refresh={view.refresh}>
      {page === '/monitoring' && <Monitoring view={view} send={view.send} />}
      {page === '/history' && <History />}
      {page === '/statistics' && <Statistics snapshot={view.snapshot} />}
      {page === '/settings' && <Settings snapshot={view.snapshot} />}
    </AppLayout>
  );
}
