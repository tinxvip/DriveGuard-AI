# UI/UX
Automotive Safety Dashboard, dark fixed, Vietnamese, desktop >=1280x720. Sidebar 224px, main padding 24px, grid gap 16px, radius 8–12px. Inter (system fallback), heading 28px, section 20px, body 14px, metrics 32px. Colors: background #0B1120, sidebar #111827, surface #1E293B, border #334155, text #F8FAFC, muted #94A3B8, primary #3B82F6, normal #22C55E, suspected #F59E0B, warning #EF4444. Icon + text, not color alone.
## Monitoring /monitoring (default)
Header hiển thị trạng thái, thời gian phiên và số event. Bố cục chính 2:1 với camera 4:3 và Start/Stop bên trái, bốn trạng thái hành vi và banner cảnh báo bên phải. Hiển thị trạng thái audio và cảnh báo riêng khi lịch sử có thể thiếu. Có placeholder khi idle, loading và mất nguồn. Stop luôn truy cập được khi đang chạy. Chỉ hiển thị FPS khi có số đo thực.
## History /history
Danh sách event hoàn tất mới nhất trước, gồm thời gian, hành vi và duration. Có trạng thái rỗng hoặc lỗi đọc lịch sử. Bộ lọc nâng cao, xóa lịch sử, Analytics và Settings chờ phạm vi riêng.

Components: AppLayout, Sidebar, Header, CameraPreview, CameraControls, BehaviorStatus, AlertBanner, EventTable, MetricCard, StatusBadge, LoadingState, ErrorState, EmptyState. Use keyboard focus, accessible labels, contrast, no heavy animations. Prototype is reference only; no mock data in final runtime. No Figma required.
