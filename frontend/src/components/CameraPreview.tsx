import { useEffect, useRef, useState } from 'react';
import { openPreview } from '../mjpeg';
import type { PreviewState } from '../mjpeg';

const labels: Record<PreviewState, string> = {
  connecting: 'Đang chờ khung hình',
  live: 'Đang phát trực tiếp',
  retrying: 'Đang kết nối lại camera',
  unavailable: 'Chưa nhận được hình ảnh',
};

function LiveCamera() {
  const image = useRef<HTMLImageElement>(null);
  const [state, setState] = useState<PreviewState>('connecting');
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    const element = image.current;
    if (!element) return;
    let currentUrl: string | undefined;
    function clearFrame() {
      if (currentUrl) URL.revokeObjectURL(currentUrl);
      currentUrl = undefined;
      element?.removeAttribute('src');
    }
    const close = openPreview((next) => {
      if (next !== 'live') clearFrame();
      setState(next);
    }, (bytes) => {
      const previous = currentUrl;
      currentUrl = URL.createObjectURL(new Blob([bytes], { type: 'image/jpeg' }));
      element.src = currentUrl;
      if (previous) URL.revokeObjectURL(previous);
    });
    return () => {
      close();
      clearFrame();
    };
  }, [attempt]);

  return (
    <>
      <img ref={image} alt="Hình ảnh trực tiếp từ camera tài xế" hidden={state !== 'live'} />
      {state !== 'live' && (
        <div className="camera-empty" role="status">
          <strong>{labels[state]}</strong>
          {state === 'unavailable' && (
            <button className="button" onClick={() => setAttempt(attempt + 1)}>Thử lại camera</button>
          )}
        </div>
      )}
    </>
  );
}

export function CameraPreview({ available, message }: { available: boolean; message: string }) {
  return (
    <section className="panel camera-panel" aria-labelledby="camera-title">
      <div className="panel-heading">
        <h2 id="camera-title">Camera tài xế</h2>
        <span className="camera-tag"><i /> {available ? 'Luồng camera' : 'Chưa có hình ảnh'}</span>
      </div>
      <div className="camera-stage">
        {available ? <LiveCamera /> : <div className="camera-empty"><strong>{message}</strong></div>}
      </div>
    </section>
  );
}
