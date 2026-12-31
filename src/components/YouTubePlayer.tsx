import { useLayoutEffect, useRef } from 'react';
import { connectYouTube, type YouTubeHandlers } from '../engine/youtube';

type Props = YouTubeHandlers & { videoId: string };

export function YouTubePlayer(props: Props) {
  const host = useRef<HTMLDivElement>(null);
  const latest = useRef(props);
  const { videoId } = props;

  useLayoutEffect(() => { latest.current = props; }, [props]);

  useLayoutEffect(() => {
    // The API owns the iframe. React only owns its container.
    return connectYouTube(host.current!, videoId, () => latest.current);
  }, [videoId]);

  return (
    <div className="youtube-player" style={{ position: 'relative', width: '100%', minWidth: 200, minHeight: 200 }}>
      <div ref={host} style={{ position: 'absolute', inset: 0 }} />
    </div>
  );
}
