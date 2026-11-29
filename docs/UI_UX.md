# UI/UX
Automotive Safety Dashboard, dark fixed, Vietnamese, desktop >=1280x720. Sidebar 224px, main padding 24px, grid gap 16px, radius 8–12px. Inter (system fallback), heading 28px, section 20px, body 14px, metrics 32px. Colors: background #0B1120, sidebar #111827, surface #1E293B, border #334155, text #F8FAFC, muted #94A3B8, primary #3B82F6, normal #22C55E, suspected #F59E0B, warning #EF4444. Icon + text, not color alone.
## Monitoring /monitoring (default)
Header status, 3–4 metrics (FPS, session time, events, state). Main 2:1 grid: camera 4:3 with overlays and Start/Stop/sound, right four behavior statuses; alert banner, recent events below. Idle placeholder; loading; normal; suspected; confirmed; unknown; error. Stop always accessible while running. No fake FPS.
## History /history
Date range and behavior filters, table time/type/duration/alert_count, pagination, detail dialog, delete confirmation, empty/error states.
## Analytics /analytics
Date filter, total events, monitoring duration, most frequent behavior, bar by type, line by day, donut share. Empty state if no data.
## Settings /settings
Four toggles and threshold inputs, cooldown, sound, camera index, Save and Reset confirmation; show validation errors. Camera index change only when stopped.
Components: AppLayout, Sidebar, Header, CameraPreview, CameraControls, BehaviorStatus, AlertBanner, EventTable, EventFilter, EventDetail, charts, DetectionSettings, AlertSettings, MetricCard, StatusBadge, LoadingState, ErrorState, EmptyState. Use keyboard focus, accessible labels, contrast, no heavy animations. Prototype is reference only; no mock data in final runtime. No Figma required.
