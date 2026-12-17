import type { BehaviorCode, Phase, Snapshot, TemporalState } from './api';

export const behaviors: Record<BehaviorCode, string> = {
  B01: 'Sử dụng điện thoại',
  B02: 'Nghe điện thoại',
  B03: 'Không nhìn đường',
  B04: 'Buồn ngủ',
};

export const temporalLabels: Record<TemporalState, string> = {
  NORMAL: 'Bình thường',
  SUSPECTED: 'Đang theo dõi',
  CONFIRMED: 'Đã xác nhận',
  UNKNOWN: 'Chưa đủ dữ liệu',
};

export const phaseLabels: Record<Phase, string> = {
  idle: 'Chưa giám sát', starting: 'Đang mở camera', running: 'Đang giám sát',
  stopping: 'Đang dừng', error: 'Giám sát gặp lỗi',
};

export function driverState(snapshot: Snapshot | null): TemporalState {
  const states = snapshot?.behaviors.map((behavior) => behavior.temporal_state) ?? [];
  if (snapshot?.phase !== 'running' || snapshot.raw_frame_sequence === null) return 'UNKNOWN';
  if (states.includes('CONFIRMED')) return 'CONFIRMED';
  if (states.includes('SUSPECTED')) return 'SUSPECTED';
  return states.length === 4 && states.every((state) => state === 'NORMAL') ? 'NORMAL' : 'UNKNOWN';
}

const audioLabels = {
  queued: 'Đang chờ phát', playing: 'Đang phát', completed: 'Đã phát',
  muted: 'Đã tắt tiếng', dropped: 'Đã bỏ qua', failed: 'Phát thất bại',
};

export function audioLabel(audio: Snapshot['audio']) {
  const recent = audio.active ?? audio.latest;
  return recent ? audioLabels[recent.state] : audio.enabled ? 'Sẵn sàng' : 'Đã tắt tiếng';
}

export function duration(seconds: number) {
  const value = Math.floor(seconds);
  return [Math.floor(value / 3600), Math.floor(value / 60) % 60, value % 60]
    .map((part) => String(part).padStart(2, '0')).join(':');
}

export function localTime(timestamp: string) {
  return new Intl.DateTimeFormat('vi-VN', { dateStyle: 'short', timeStyle: 'medium' })
    .format(new Date(timestamp));
}
