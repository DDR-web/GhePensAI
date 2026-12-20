import { useEffect } from 'react';

interface PlayerShortcutsOptions {
  enabled: boolean;
  isReady: boolean;
  onTogglePlay: () => void;
  onToggleMute: () => void;
  onSeekBy: (deltaSec: number) => void;
  onVolumeBy: (delta: number) => void;
}

const NON_TEXT_INPUT_TYPES = new Set([
  'range',
  'checkbox',
  'radio',
  'button',
  'submit',
  'reset',
  'file',
]);

/**
 * Global YouTube-style keyboard shortcuts for GhePensAI Studio players (capture phase):
 *   - Space / K       : Play / Pause
 *   - M               : Mute / Unmute
 *   - ArrowRight / ←  : Seek +5s / -5s
 *   - ArrowUp / ↓     : Volume +5% / -5%
 *
 * Ignores ONLY real text-entry inputs (textarea, contentEditable, text inputs),
 * so clicking a seekbar/volume slider or Play button never breaks keyboard shortcuts.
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

    const consume = (e: KeyboardEvent) => {
      e.preventDefault();
      e.stopPropagation();
      const active = document.activeElement;
      if (
        active instanceof HTMLElement &&
        (active.tagName === 'BUTTON' || active.tagName === 'INPUT' || active.tagName === 'SELECT')
      ) {
        active.blur();
      }
    };

    const handleKeyDown = (e: KeyboardEvent) => {
      if (document.querySelector("dialog[open]")) return;
      if (e.ctrlKey || e.metaKey || e.altKey) return;

      const target = e.target as HTMLElement | null;
      if (target) {
        const tag = target.tagName;
        if (tag === 'TEXTAREA' || target.isContentEditable) return;
        if (tag === 'INPUT') {
          const inputType = ((target as HTMLInputElement).type || 'text').toLowerCase();
          if (!NON_TEXT_INPUT_TYPES.has(inputType)) {
            return;
          }
        }
      }

      const keyLower = e.key.toLowerCase();

      if (e.code === 'Space' || e.key === ' ' || e.code === 'KeyK' || keyLower === 'k') {
        consume(e);
        onTogglePlay();
        return;
      }

      if (e.code === 'KeyM' || keyLower === 'm') {
        consume(e);
        onToggleMute();
        return;
      }

      if (e.code === 'ArrowRight' || e.key === 'ArrowRight') {
        consume(e);
        onSeekBy(5);
        return;
      }

      if (e.code === 'ArrowLeft' || e.key === 'ArrowLeft') {
        consume(e);
        onSeekBy(-5);
        return;
      }

      if (e.code === 'ArrowUp' || e.key === 'ArrowUp') {
        consume(e);
        onVolumeBy(0.05);
        return;
      }

      if (e.code === 'ArrowDown' || e.key === 'ArrowDown') {
        consume(e);
        onVolumeBy(-0.05);
      }
    };

    window.addEventListener('keydown', handleKeyDown, { capture: true });
    return () => window.removeEventListener('keydown', handleKeyDown, { capture: true });
  }, [enabled, isReady, onTogglePlay, onToggleMute, onSeekBy, onVolumeBy]);
}
