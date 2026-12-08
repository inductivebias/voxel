/** Device values and labels as text. */
import {
  AxisHandle,
  CameraHandle,
  type DeviceHandle,
  type DeviceRole,
  DiscreteAxisHandle,
  findDeviceConfig,
  type HALConfig,
  LaserHandle,
  NumericModel,
  type Prop,
  SignalGeneratorHandle,
  stageAxisLabel
} from '$lib/core/model';
import { numberDisplay } from '@voxel/kit';
import { displayName, trimFloat } from '@voxel/kit/format';

interface ValueFormat {
  step?: number | null;
  decimals?: number;
  units?: string;
}

/** A device value as text. A number shows as a number box shows it, and a boolean as On or Off. */
export function formatPropValue(value: unknown, { step = null, decimals, units }: ValueFormat = {}): string {
  if (value == null || Number.isNaN(value)) return '—';
  const withUnits = (text: string) => (units ? `${text} ${units}` : text);
  const number = (n: number) => numberDisplay({ step, min: null, max: null }, { decimals }).text(n);
  if (typeof value === 'number') return withUnits(number(value));
  if (typeof value === 'boolean') return value ? 'On' : 'Off';
  if (typeof value !== 'object') return String(value);
  if ('w' in value && 'h' in value) {
    const roi = value as { x: number; y: number; w: number; h: number };
    return `${roi.w}×${roi.h} @ (${roi.x}, ${roi.y})`;
  }
  if ('y' in value && 'x' in value) {
    const point = value as { y: number; x: number };
    return withUnits(`${number(point.y)} × ${number(point.x)}`);
  }
  return Object.entries(value)
    .map(([key, item]) => `${key}: ${formatPropValue(item)}`)
    .join(', ');
}

export function propStep(prop: Prop | undefined): number | null {
  return prop?.model instanceof NumericModel ? prop.model.step : null;
}

/** Whether a value needs a tree view: an array, or an object with nested or many fields. */
export function isStructuredValue(value: unknown): boolean {
  if (value == null || typeof value !== 'object') return false;
  if (Array.isArray(value)) return true;
  const entries = Object.entries(value);
  return entries.length > 2 || entries.some(([, item]) => typeof item === 'object' && item !== null);
}

export function deviceReading(device: DeviceHandle): string | null {
  if (device instanceof CameraHandle) {
    const info = streaming(device) ? device.streamInfo : undefined;
    return info ? `${trimFloat(info.frame_rate_fps, 1)} fps, ${trimFloat(info.data_rate_mbs, 1)} MB/s` : 'Idle';
  }
  if (device instanceof LaserHandle) {
    if (device.outputEnabled?.value !== true) return 'Off';
    const power = device.outputPower?.value;
    return typeof power === 'number' ? `${trimFloat(power, 1)} mW` : 'On';
  }
  if (device instanceof DiscreteAxisHandle) {
    const state = device.state;
    if (!state) return null;
    const label = (slot: number | null) => device.labelAt(slot) ?? (slot == null ? null : `Slot ${slot}`);
    return state.is_moving ? `Moving to ${label(state.target) ?? 'a new slot'}` : label(state.position);
  }
  if (device instanceof AxisHandle) {
    const position = device.position?.value;
    if (typeof position !== 'number') return null;
    const units = device.getProp('position')?.units;
    return units ? `${trimFloat(position, 1)} ${units}` : trimFloat(position, 1);
  }
  if (device instanceof SignalGeneratorHandle) {
    return { fresh: 'Idle', ready: 'Ready', running: 'Running' }[device.state];
  }
  return null;
}

const ROLE_LABELS: Record<DeviceRole, string> = {
  camera: 'Camera',
  laser: 'Laser',
  filter: 'Filter wheel',
  aux: 'Auxiliary',
  stage: 'Stage',
  routing: 'Route selector',
  waveform: 'Signal generator',
  other: 'Device'
};

export interface DeviceStatusBadge {
  label: string;
  tone: 'neutral' | 'success' | 'warning' | 'danger';
}

export function deviceStatus(device?: DeviceHandle): DeviceStatusBadge {
  if (!device || !device.connected) return { label: 'Disconnected', tone: 'danger' };
  if (device.isSimulated) return { label: 'Simulated', tone: 'warning' };
  if (device instanceof LaserHandle) {
    return device.outputEnabled?.value === true
      ? { label: 'Connected', tone: 'success' }
      : { label: 'Idle', tone: 'neutral' };
  }
  if (device instanceof CameraHandle) {
    return streaming(device) ? { label: 'Connected', tone: 'success' } : { label: 'Idle', tone: 'neutral' };
  }
  return { label: 'Connected', tone: 'success' };
}

const DRIVER_BRANDS: Record<string, string> = {
  ObisSource: 'Coherent OBIS',
  ObisController: 'Coherent OBIS Controller',
  LuxxSource: 'Omicron LuxX',
  StradusSource: 'Vortran Stradus',
  MpbVflSource: 'MPB Communications',
  MpbVfl: 'MPB Communications',
  GenesisMXSource: 'Coherent Genesis MX',
  Kinetix: 'Teledyne',
  PCOCamera: 'PCO',
  VieworksCamera: 'Euresys eGrabber',
  XimeaCamera: 'XIMEA',
  ZaberLinearAxis: 'Zaber',
  ZaberHub: 'Zaber Controller',
  NewportXpsAxis: 'Newport XPS',
  NewportXpsHub: 'Newport XPS Controller',
  MMCLinearAxis: 'Micronix MMC',
  TigerLinearAxis: 'ASI Stage',
  TigerHub: 'ASI Tiger Controller',
  FW212C: 'Thorlabs FW212C',
  NiDaqmx: 'NI-DAQmx',
  NiSignalGenerator: 'NI-DAQmx Signal Generator',
  NiPositionRecorder: 'NI-DAQmx Position Recorder'
};

function stringProp(device: DeviceHandle | undefined, name: string): string | null {
  const val = device?.getProp(name)?.value;
  return typeof val === 'string' && val.trim().length > 0 ? val.trim() : null;
}

/** Human-readable hardware name + model number (e.g. "Coherent OBIS LX 488-150"). */
export function hardwareLabel(hal: HALConfig, deviceId: string, device?: DeviceHandle): string | null {
  const cls = driverClass(hal, deviceId);
  const brand = (cls ? DRIVER_BRANDS[cls] : undefined) ?? cls;
  if (!brand) return null;

  const model =
    stringProp(device, 'model') ??
    stringProp(device, 'identity') ??
    stringProp(device, 'peripheral_name') ??
    stringProp(device, 'device_name');

  if (!model) return brand;
  if (model.toLowerCase().includes(brand.toLowerCase())) return model;
  return `${brand} ${model}`;
}

export function roleLabel(hal: HALConfig, deviceId: string, role: DeviceRole, device?: DeviceHandle): string {
  if (role === 'stage') {
    const axis = (['x', 'y', 'z'] as const).find((candidate) => hal.stage[candidate] === deviceId);
    return axis ? `Stage ${stageAxisLabel(hal.stage.labels, axis)}` : ROLE_LABELS.stage;
  }
  if (role !== 'other') return ROLE_LABELS[role];
  const hw = hardwareLabel(hal, deviceId, device);
  if (hw) return hw;
  const type = device?.interface?.type;
  if (type && type !== 'generic') return displayName(type);
  return ROLE_LABELS.other;
}

export function processLabel(nodeId: string | null): string {
  return nodeId === null ? 'Primary' : displayName(nodeId);
}

export function processDetail(hal: HALConfig, nodeId: string | null): string {
  if (nodeId === null) return 'main process';
  const node = hal.nodes[nodeId];
  return [node?.kind, node?.address].filter(Boolean).join(', ');
}

export function entryCount(value: unknown): string {
  if (Array.isArray(value)) return `${value.length} ${value.length === 1 ? 'item' : 'items'}`;
  const count = Object.keys(value ?? {}).length;
  return `${count} ${count === 1 ? 'entry' : 'entries'}`;
}

export function propertyHint(prop: Prop): string {
  return prop.info.desc ? `${prop.info.desc}\n${prop.info.name}` : prop.info.name;
}

function driverClass(hal: HALConfig, deviceId: string): string | null {
  return findDeviceConfig(hal, deviceId)?.target.split('.').at(-1) ?? null;
}

function streaming(camera: CameraHandle): boolean {
  return camera.mode === 'PREVIEW' || camera.mode === 'ACQUISITION';
}
