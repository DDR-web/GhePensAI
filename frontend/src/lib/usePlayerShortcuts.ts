import { useEffect } from 'react';

interface PlayerShortcutsOptions {
  enabled: boolean;
  isReady: boolean;
  onTogglePlay: () => void;
  onToggleMute: () => void;
  onSeekBy: (deltaSec: number) => void;
  onVolumeBy: (delta: number) => void;
}

/**
 * Global YouTube-style keyboard shortcuts for GhePensAI Studio players:
 *   - Space / K       : Play / Pause
 *   - M               : Mute / Unmute
 *   - ArrowRight / ←  : Seek +5s / -5s
 *   - ArrowUp / ↓     : Volume +5% / -5%
 */
export function usePlayerShortcuts({
  enabled,
  isReady,
  onTogglePlay,
  onToggleMute,
  onSeekBy,
  onVolumeBy,
}: PlayerShortcutsOptions): void {
  useEffect(() => {
    if (!enabled || !isReady) return;

    const handleKeyDown = (e: KeyboardEvent) => {
      if (e.ctrlKey || e.metaKey || e.altKey) return;

      const target = e.target as HTMLElement | null;
      if (target) {
        const tag = target.tagName;
        if (
          tag === 'INPUT' ||
          tag === 'TEXTAREA' ||
          tag === 'SELECT' ||
          target.isContentEditable
        ) {
          return;
        }
      }

      const keyLower = e.key.toLowerCase();

      if (e.code === 'Space' || e.key === ' ' || keyLower === 'k') {
        e.preventDefault();
        onTogglePlay();
        return;
      }

      if (keyLower === 'm') {
        e.preventDefault();
        onToggleMute();
        return;
      }

      if (e.key === 'ArrowRight') {
        e.preventDefault();
        onSeekBy(5);
        return;
      }

      if (e.key === 'ArrowLeft') {
        e.preventDefault();
        onSeekBy(-5);
        return;
      }

      if (e.key === 'ArrowUp') {
        e.preventDefault();
        onVolumeBy(0.05);
        return;
      }

      if (e.key === 'ArrowDown') {
        e.preventDefault();
        onVolumeBy(-0.05);
      }
    };

    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, [enabled, isReady, onTogglePlay, onToggleMute, onSeekBy, onVolumeBy]);
}
