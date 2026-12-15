/**
 * Xbox-style gamepad reading and stick-to-stage mapping (browser standard layout).
 * Left stick drives horizontal/vertical stage-plane axes, right stick vertical drives the third/scan axis,
 * LB toggles arming, RB cycles speed, B halts.
 */
import type { SpecimenAxis } from './types';

export type JogVector = Record<SpecimenAxis, number>;
export type JogSpeed = 'slow' | 'med' | 'fast';

export interface StageAxisMapping {
  h: SpecimenAxis;
  v: SpecimenAxis;
  w: SpecimenAxis;
}

export const JOG_SPEEDS: readonly { id: JogSpeed; label: string; scale: number }[] = [
  { id: 'slow', label: 'Slow', scale: 1 / 30 },
  { id: 'med', label: 'Med', scale: 1 / 3 },
  { id: 'fast', label: 'Fast', scale: 1 }
];

const DEAD_ZONE = 0.12;
const LINEAR_SHARE = 0.25;
const SEND_INTERVAL_MS = 50;
const BUTTON_B = 1;
const BUTTON_LB = 4;
const BUTTON_RB = 5;

function curve(mag: number): number {
  const m = Math.min(1, Math.max(0, (mag - DEAD_ZONE) / (1 - DEAD_ZONE)));
  return LINEAR_SHARE * m + (1 - LINEAR_SHARE) * m ** 3;
}

/** Map raw standard-layout axes to specimen stage velocities in [-1, 1] matching the stage view axes. */
export function jogVector(
  axes: readonly number[],
  mapping: StageAxisMapping = { h: 'x', v: 'y', w: 'z' },
  speedScale = 1
): JogVector {
  const lx = axes[0] ?? 0;
  const ly = axes[1] ?? 0;
  const mag = Math.hypot(lx, ly);
  const scale = mag > DEAD_ZONE ? (curve(mag) / mag) * speedScale : 0;
  const rz = axes[3] ?? 0;
  const out: JogVector = { x: 0, y: 0, z: 0 };
  out[mapping.h] = lx * scale;
  out[mapping.v] = -ly * scale;
  out[mapping.w] = -Math.sign(rz) * curve(Math.abs(rz)) * speedScale;
  return out;
}

export interface GamepadJogOptions {
  isArmed: () => boolean;
  axes: () => StageAxisMapping;
  speedScale: () => number;
  send: (velocity: JogVector) => void;
  onToggle: () => void;
  onCycleSpeed: () => void;
  onHalt: () => void;
  onState: (name: string | null, driving: boolean) => void;
}

/** Poll a connected gamepad on requestAnimationFrame; returns a cleanup function for $effect. */
export function startGamepadJog(opts: GamepadJogOptions): () => void {
  if (typeof navigator === 'undefined' || !('getGamepads' in navigator)) return () => {};

  const held = new Set<number>();
  let frame = 0;
  let sentAt = 0;
  let driving = false;
  let lastName: string | null = null;

  const sync = (name: string | null, isDriving: boolean) => {
    if (name !== lastName || isDriving !== driving) {
      lastName = name;
      driving = isDriving;
      opts.onState(name, isDriving);
    }
  };

  const stop = () => {
    if (!driving) return;
    opts.send({ x: 0, y: 0, z: 0 });
    sentAt = 0;
    sync(lastName, false);
  };

  const pressed = (pad: Gamepad, idx: number) => {
    const down = pad.buttons[idx]?.pressed ?? false;
    const was = held.has(idx);
    if (down) held.add(idx);
    else held.delete(idx);
    return down && !was;
  };

  const loop = (now: number) => {
    frame = requestAnimationFrame(loop);
    const pads = navigator.getGamepads();
    const pad = pads.find((p) => p?.connected && p.mapping === 'standard') ?? pads.find((p) => p?.connected) ?? null;
    if (!pad) {
      stop();
      sync(null, false);
      return;
    }
    sync(pad.id, driving);
    if (pressed(pad, BUTTON_LB)) opts.onToggle();
    if (pressed(pad, BUTTON_RB)) opts.onCycleSpeed();
    if (pressed(pad, BUTTON_B)) {
      stop();
      opts.onHalt();
    }
    const v = jogVector(pad.axes, opts.axes(), opts.speedScale());
    if (!opts.isArmed() || document.hidden || !document.hasFocus() || (v.x === 0 && v.y === 0 && v.z === 0)) {
      stop();
      return;
    }
    if (!driving || now - sentAt >= SEND_INTERVAL_MS) {
      opts.send(v);
      sentAt = now;
      sync(pad.id, true);
    }
  };

  const listeners = new AbortController();
  const { signal } = listeners;
  window.addEventListener('blur', stop, { signal });
  window.addEventListener('gamepaddisconnected', stop, { signal });
  document.addEventListener('visibilitychange', stop, { signal });
  frame = requestAnimationFrame(loop);

  return () => {
    stop();
    cancelAnimationFrame(frame);
    listeners.abort();
  };
}
