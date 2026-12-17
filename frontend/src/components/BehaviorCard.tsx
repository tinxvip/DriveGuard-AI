import type { BehaviorCode, BehaviorStatus } from '../api';
import { behaviors, temporalLabels } from '../presentation';

export function BehaviorCard({ code, status }: { code: BehaviorCode; status?: BehaviorStatus }) {
  const state = status?.temporal_state ?? 'UNKNOWN';
  const raw = status?.raw_signal ?? 'UNKNOWN';
  return (
    <li className="behavior-card">
      <div className="behavior-name">
        <span className="behavior-code">{code}</span>
        <span>{behaviors[code]}</span>
      </div>
      <div className="behavior-detail">
        <span className={`state-text ${state.toLowerCase()}`} title={status?.temporal_reason}>
          {temporalLabels[state]}
          {status && status.yes_duration_seconds > 0 && ` · ${status.yes_duration_seconds.toFixed(1)} s`}
        </span>
        <span className={`raw raw-${raw.toLowerCase()}`} title={status?.raw_reason}>
          <span className="sr-only">Tín hiệu thô </span>{raw}
        </span>
      </div>
      {status?.event_id && <span className="event-id" title={status.event_id}>Sự kiện {status.event_id}</span>}
    </li>
  );
}
