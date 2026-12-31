import type { ColormapCatalog, PreviewViewport } from '$lib/core/model/types';
import { fittedDrawBounds } from '$lib/core/utils/vec';
import { getWebGPUDevice } from '$lib/core/utils/wgpu';

import PREVIEW_SHADER from './preview.wgsl?raw';
import type { DecodedPreviewFrame, PreviewSourceHeader } from './protocol';

const PREVIEW_UNIFORM_FLOATS = 40;
const PREVIEW_UNIFORM_BYTES = PREVIEW_UNIFORM_FLOATS * Float32Array.BYTES_PER_ELEMENT;
const EPSILON = 1e-6;
const BLACK = '#000000';
const WHITE = '#ffffff';

interface PreviewShaderUniforms {
  canvasWidth: number;
  canvasHeight: number;
  drawX: number;
  drawY: number;
  drawWidth: number;
  drawHeight: number;
  viewportX: number;
  viewportY: number;
  viewportWidth: number;
  viewportHeight: number;
  channelOffsetX: number;
  channelOffsetY: number;
  channelScaleX: number;
  channelScaleY: number;
  rotationQuarterTurns: number;
  maxValue: number;
  overviewRect: [number, number, number, number];
  overviewSize: [number, number];
  hasOverview: boolean;
  detailRect: [number, number, number, number];
  detailSize: [number, number];
  hasDetail: boolean;
  levelsMin: number;
  levelsMax: number;
  fineInv: [number, number, number, number];
}

function packPreviewUniforms(value: PreviewShaderUniforms): Float32Array {
  return new Float32Array([
    value.canvasWidth,
    value.canvasHeight,
    value.drawX,
    value.drawY,
    value.drawWidth,
    value.drawHeight,
    value.viewportX,
    value.viewportY,
    value.viewportWidth,
    value.viewportHeight,
    value.channelOffsetX,
    value.channelOffsetY,
    value.channelScaleX,
    value.channelScaleY,
    value.rotationQuarterTurns,
    value.maxValue,
    ...value.overviewRect,
    value.overviewSize[0],
    value.overviewSize[1],
    value.hasOverview ? 1 : 0,
    0,
    ...value.detailRect,
    value.detailSize[0],
    value.detailSize[1],
    value.hasDetail ? 1 : 0,
    0,
    value.levelsMin,
    value.levelsMax,
    0,
    0,
    ...value.fineInv
  ]);
}

export function isFullViewport(viewport: PreviewViewport): boolean {
  return viewport.x === 0 && viewport.y === 0 && viewport.w === 1 && viewport.h === 1;
}

function toSensorViewport(viewport: PreviewViewport, rotationDeg: number): PreviewViewport {
  switch (((Math.round(rotationDeg / 90) % 4) + 4) % 4) {
    case 1:
      return { x: viewport.y, y: 1 - viewport.x - viewport.w, w: viewport.h, h: viewport.w };
    case 2:
      return { x: 1 - viewport.x - viewport.w, y: 1 - viewport.y - viewport.h, w: viewport.w, h: viewport.h };
    case 3:
      return { x: 1 - viewport.y - viewport.h, y: viewport.x, w: viewport.h, h: viewport.w };
    default:
      return viewport;
  }
}

/** The part of the shown image that a normalized sensor rectangle covers, after the channel's rotation. */
export function toDisplayViewport(sensorRect: PreviewViewport, rotationDeg: number): PreviewViewport {
  return toSensorViewport(sensorRect, -rotationDeg);
}

function scaleChannelViewport(
  viewport: PreviewViewport,
  scaleX = 1,
  scaleY = 1,
  offsetX = (1 - scaleX) / 2,
  offsetY = (1 - scaleY) / 2
): PreviewViewport | null {
  if (scaleX <= 0 || scaleY <= 0) return null;
  const left = Math.max(0, (viewport.x - offsetX) / scaleX);
  const top = Math.max(0, (viewport.y - offsetY) / scaleY);
  const right = Math.min(1, (viewport.x + viewport.w - offsetX) / scaleX);
  const bottom = Math.min(1, (viewport.y + viewport.h - offsetY) / scaleY);
  if (right <= left || bottom <= top) return null;
  return { x: left, y: top, w: right - left, h: bottom - top };
}

/** Whether a cached viewport frame can completely cover the currently requested normalized viewport. */
export function viewportFrameCovers(
  header: PreviewSourceHeader | null | undefined,
  viewport: PreviewViewport,
  rotationDeg = 0,
  scaleX = 1,
  scaleY = 1,
  offsetX = (1 - scaleX) / 2,
  offsetY = (1 - scaleY) / 2
): boolean {
  if (!header || header.layer !== 'viewport' || isFullViewport(viewport)) return false;
  const scaledViewport = scaleChannelViewport(viewport, scaleX, scaleY, offsetX, offsetY);
  if (!scaledViewport || isFullViewport(scaledViewport)) return false;
  const sensorViewport = toSensorViewport(scaledViewport, rotationDeg);
  const rect = header.source_rect_px;
  const left = rect.x / header.sensor_width;
  const top = rect.y / header.sensor_height;
  const right = (rect.x + rect.width) / header.sensor_width;
  const bottom = (rect.y + rect.height) / header.sensor_height;
  return (
    left <= sensorViewport.x + EPSILON &&
    top <= sensorViewport.y + EPSILON &&
    right + EPSILON >= sensorViewport.x + sensorViewport.w &&
    bottom + EPSILON >= sensorViewport.y + sensorViewport.h
  );
}

function normalizeColormapStops(stops: string[]): string[] {
  if (stops.length === 0) return [BLACK, WHITE];
  return stops.length === 1 ? [BLACK, stops[0]] : stops;
}

export function resolveColormapStops(colormap: string | null, catalog: ColormapCatalog): string[] {
  if (!colormap) return [BLACK, WHITE];
  if (colormap.startsWith('#')) return [BLACK, colormap];
  for (const group of catalog) {
    const stops = group.colormaps[colormap];
    if (stops) return normalizeColormapStops(stops);
  }
  return [BLACK, WHITE];
}

/** Highest-intensity color for labels and markers; null when the colormap cannot be resolved. */
export function resolveColormapColor(colormap: string | null, catalog: ColormapCatalog): string | null {
  if (!colormap) return null;
  if (colormap.startsWith('#')) return colormap;
  for (const group of catalog) {
    const stops = group.colormaps[colormap];
    if (stops?.length) return stops[stops.length - 1];
  }
  return null;
}

export function colormapGradient(stops: string[]): string {
  return `linear-gradient(to right, ${normalizeColormapStops(stops).join(', ')})`;
}

export interface PreviewRenderChannel {
  name?: string;
  label?: string | null;
  visible: boolean;
  rotationDeg: number;
  scale?: number;
  sensorWidth: number;
  sensorHeight: number;
  /** Unrotated physical display width (e.g. sample-space µm); falls back to `sensorWidth` when unset. */
  displayWidth?: number;
  /** Unrotated physical display height (e.g. sample-space µm); falls back to `sensorHeight` when unset. */
  displayHeight?: number;
  /** Unrotated physical centre offset (µm) along +col (right) and +row (down) in the shared display plane. */
  displayOffsetX?: number;
  displayOffsetY?: number;
  /** Clockwise fine in-plane rotation (degrees) relative to the reference camera. */
  fineRotationDeg?: number;
  levelsMin: number;
  levelsMax: number;
  resolvedColormap: string | null;
}

export function normalizeChannelScale(scale: number | undefined): number {
  return typeof scale === 'number' && Number.isFinite(scale) && scale > 0 ? scale : 1;
}

export interface PreviewPixelSample {
  channelName: string;
  label: string;
  color: string | null;
  sensorX: number;
  sensorY: number;
  value: number;
}

export function samplePlanePixel(
  header: PreviewSourceHeader,
  bytes: Uint8Array,
  sensorX: number,
  sensorY: number
): number | null {
  const [rx, ry, rw, rh] = normalizedRect(header);
  if (sensorX < rx || sensorX >= rx + rw || sensorY < ry || sensorY >= ry + rh) return null;
  const uvX = Math.max(0, Math.min(0.999999, (sensorX - rx) / rw));
  const uvY = Math.max(0, Math.min(0.999999, (sensorY - ry) / rh));
  const px = Math.min(Math.floor(uvX * header.width), header.width - 1);
  const py = Math.min(Math.floor(uvY * header.height), header.height - 1);
  const idx = py * header.width + px;
  const pixels = header.width * header.height;
  return bytes[idx] | (bytes[pixels + idx] << 8);
}

interface TexturePlanes {
  low: GPUTexture;
  high: GPUTexture;
  bytes: Uint8Array;
  header: PreviewSourceHeader;
  deliveryStreamId: string;
  deliverySeq: number;
}

interface GpuChannel {
  overview?: TexturePlanes;
  viewport?: TexturePlanes;
  uniform: GPUBuffer;
  lut: GPUTexture;
  lutKey: string;
  bindGroup?: GPUBindGroup;
  bindingRevision: number;
  boundRevision: number;
}

interface Resources {
  device: GPUDevice;
  format: GPUTextureFormat;
  pipeline: GPURenderPipeline;
  sampler: GPUSampler;
  fallback: GPUTexture;
}

const FULL_VIEWPORT: PreviewViewport = { x: 0, y: 0, w: 1, h: 1 };

/** Shared raw-frame GPU storage and renderer. Individual canvases only own their WebGPU context. */
export class PreviewGpuRenderer {
  readonly #channels = new Map<string, GpuChannel>();
  readonly #contexts = new WeakMap<HTMLCanvasElement, { context: GPUCanvasContext; device: GPUDevice }>();
  readonly #errorHandler: (message: string) => void;
  #resourcesPromise: Promise<Resources>;
  #generation = 0;

  constructor(errorHandler: (message: string) => void) {
    this.#errorHandler = errorHandler;
    this.#resourcesPromise = this.#createResources();
  }

  async upload(frame: DecodedPreviewFrame): Promise<boolean> {
    const generation = this.#generation;
    const resources = await this.#resourcesPromise;
    if (generation !== this.#generation) return false;
    const stored = this.#channel(resources, frame.delivery.channel_id);
    const layer = frame.source.layer;
    const existing = stored[layer];
    if (
      existing?.deliveryStreamId === frame.delivery.delivery_cursor.stream_id &&
      existing.deliverySeq >= frame.delivery.delivery_cursor.seq
    ) {
      return false;
    }
    const planes = this.#uploadPlanes(resources.device, frame);
    this.#destroyPlanes(stored[layer]);
    stored[layer] = planes;
    stored.bindingRevision++;
    return true;
  }

  clear(): void {
    this.#generation++;
    for (const channel of this.#channels.values()) {
      this.#destroyPlanes(channel.overview);
      this.#destroyPlanes(channel.viewport);
      channel.uniform.destroy();
      channel.lut.destroy();
    }
    this.#channels.clear();
  }

  dispose(): void {
    this.clear();
  }

  async render(
    canvas: HTMLCanvasElement,
    channels: readonly PreviewRenderChannel[],
    viewport: PreviewViewport,
    catalog: ColormapCatalog
  ): Promise<void> {
    await this.#render(canvas, channels, viewport, catalog);
  }

  async renderChannel(
    canvas: HTMLCanvasElement,
    channels: readonly PreviewRenderChannel[],
    viewport: PreviewViewport,
    catalog: ColormapCatalog,
    channelName: string
  ): Promise<void> {
    await this.#render(canvas, channels, viewport, catalog, channelName);
  }

  async renderFull(
    canvas: HTMLCanvasElement,
    channels: readonly PreviewRenderChannel[],
    catalog: ColormapCatalog,
    channelName?: string
  ): Promise<void> {
    await this.#render(canvas, channels, FULL_VIEWPORT, catalog, channelName);
  }

  samplePixel(
    normX: number,
    normY: number,
    canvasAspect: number,
    channels: readonly PreviewRenderChannel[],
    viewport: PreviewViewport,
    catalog: ColormapCatalog,
    channelName?: string
  ): PreviewPixelSample[] {
    if (!Number.isFinite(canvasAspect) || canvasAspect <= 0) return [];
    const visible = channels.filter((channel) => channel.visible && channel.name && this.#channels.has(channel.name));
    const box = channelBoundingBox(visible);
    const { maxW, maxH } = box;
    if (maxW <= 0 || maxH <= 0) return [];

    const bounds = fittedDrawBounds(canvasAspect, viewport, maxW / maxH);
    const u = (normX - bounds.x) / bounds.w;
    const v = (normY - bounds.y) / bounds.h;
    if (u < 0 || u >= 1 || v < 0 || v >= 1) return [];

    const boundingX = viewport.x + u * viewport.w;
    const boundingY = viewport.y + v * viewport.h;
    const samples: PreviewPixelSample[] = [];

    for (const channel of visible) {
      const name = channel.name!;
      if (channelName !== undefined && name !== channelName) continue;
      const stored = this.#channels.get(name);
      if (!stored) continue;
      const rotation = normalizedQuarterTurns(channel.rotationDeg);
      const { offsetX, offsetY, scaleX, scaleY, fineInv } = channelPlacement(channel, box);
      const cx = (boundingX - offsetX) / scaleX - 0.5;
      const cy = (boundingY - offsetY) / scaleY - 0.5;
      const channelX = fineInv[0] * cx + fineInv[1] * cy + 0.5;
      const channelY = fineInv[2] * cx + fineInv[3] * cy + 0.5;
      if (channelX < 0 || channelX >= 1 || channelY < 0 || channelY >= 1) continue;

      const [sensorX, sensorY] = toSensorPoint(channelX, channelY, rotation);
      const detail = viewportFrameCovers(
        stored.viewport?.header,
        viewport,
        channel.rotationDeg,
        scaleX,
        scaleY,
        offsetX,
        offsetY
      )
        ? stored.viewport
        : undefined;
      const overview = stored.overview;
      const value =
        (detail ? samplePlanePixel(detail.header, detail.bytes, sensorX, sensorY) : null) ??
        (overview ? samplePlanePixel(overview.header, overview.bytes, sensorX, sensorY) : null);
      if (value === null) continue;

      samples.push({
        channelName: name,
        label: channel.label ?? name,
        color: resolveColormapColor(channel.resolvedColormap, catalog),
        sensorX: Math.min(Math.floor(sensorX * channel.sensorWidth), channel.sensorWidth - 1),
        sensorY: Math.min(Math.floor(sensorY * channel.sensorHeight), channel.sensorHeight - 1),
        value
      });
    }
    return samples;
  }

  async #render(
    canvas: HTMLCanvasElement,
    channels: readonly PreviewRenderChannel[],
    viewport: PreviewViewport,
    catalog: ColormapCatalog,
    channelName?: string
  ): Promise<void> {
    if (canvas.width <= 0 || canvas.height <= 0) return;
    const resources = await this.#resourcesPromise;
    const visible = channels.filter((channel) => channel.visible && channel.name && this.#channels.has(channel.name));
    const context = this.#context(canvas, resources);
    const encoder = resources.device.createCommandEncoder({ label: 'preview-render' });
    const pass = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: context.getCurrentTexture().createView(),
          clearValue: { r: 0, g: 0, b: 0, a: 0 },
          loadOp: 'clear',
          storeOp: 'store'
        }
      ]
    });
    pass.setPipeline(resources.pipeline);

    const box = channelBoundingBox(visible);
    const { maxW, maxH } = box;
    if (maxW > 0 && maxH > 0) {
      const bounds = fittedDrawBounds(canvas.width / canvas.height, viewport, maxW / maxH);
      const drawWidth = bounds.w * canvas.width;
      const drawHeight = bounds.h * canvas.height;
      const drawX = bounds.x * canvas.width;
      const drawY = bounds.y * canvas.height;

      for (const channel of visible) {
        const name = channel.name!;
        if (channelName !== undefined && name !== channelName) continue;
        const stored = this.#channels.get(name)!;
        this.#updateLut(resources, stored, channel.resolvedColormap, catalog);
        const bindGroup = this.#bindGroup(resources, stored);
        const rotation = normalizedQuarterTurns(channel.rotationDeg);
        const { offsetX, offsetY, scaleX, scaleY, fineInv } = channelPlacement(channel, box);
        const overview = stored.overview;
        const detail = viewportFrameCovers(
          stored.viewport?.header,
          viewport,
          channel.rotationDeg,
          scaleX,
          scaleY,
          offsetX,
          offsetY
        )
          ? stored.viewport
          : undefined;
        const validBits = overview?.header.valid_bits ?? detail?.header.valid_bits ?? 16;

        const uniforms = packPreviewUniforms({
          canvasWidth: canvas.width,
          canvasHeight: canvas.height,
          drawX,
          drawY,
          drawWidth,
          drawHeight,
          viewportX: viewport.x,
          viewportY: viewport.y,
          viewportWidth: viewport.w,
          viewportHeight: viewport.h,
          channelOffsetX: offsetX,
          channelOffsetY: offsetY,
          channelScaleX: scaleX,
          channelScaleY: scaleY,
          rotationQuarterTurns: rotation,
          maxValue: 2 ** validBits - 1,
          overviewRect: normalizedRect(overview?.header),
          overviewSize: [overview?.header.width ?? 1, overview?.header.height ?? 1],
          hasOverview: overview !== undefined,
          detailRect: normalizedRect(detail?.header),
          detailSize: [detail?.header.width ?? 1, detail?.header.height ?? 1],
          hasDetail: detail !== undefined,
          levelsMin: channel.levelsMin,
          levelsMax: channel.levelsMax,
          fineInv
        });
        resources.device.queue.writeBuffer(stored.uniform, 0, uniforms.buffer as ArrayBuffer);
        pass.setBindGroup(0, bindGroup);
        pass.draw(3);
      }
    }
    pass.end();
    resources.device.queue.submit([encoder.finish()]);
    await resources.device.queue.onSubmittedWorkDone();
  }

  async #createResources(): Promise<Resources> {
    const device = await getWebGPUDevice(() => {
      this.clear();
      this.#resourcesPromise = this.#createResources();
      this.#errorHandler('The WebGPU device was lost; preview resources are being recreated.');
    });
    const format = navigator.gpu.getPreferredCanvasFormat();
    const module = device.createShaderModule({ label: 'raw-preview-shader', code: PREVIEW_SHADER });
    const pipeline = device.createRenderPipeline({
      label: 'raw-preview-pipeline',
      layout: 'auto',
      vertex: { module, entryPoint: 'vertex_main' },
      fragment: {
        module,
        entryPoint: 'fragment_main',
        targets: [
          {
            format,
            blend: {
              color: { srcFactor: 'one', dstFactor: 'one', operation: 'add' },
              alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' }
            }
          }
        ]
      },
      primitive: { topology: 'triangle-list' }
    });
    const sampler = device.createSampler({ magFilter: 'linear', minFilter: 'linear' });
    const fallback = device.createTexture({
      label: 'preview-fallback',
      size: [1, 1],
      format: 'r8uint',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST
    });
    return { device, format, pipeline, sampler, fallback };
  }

  #context(canvas: HTMLCanvasElement, resources: Resources): GPUCanvasContext {
    const existing = this.#contexts.get(canvas);
    if (existing && existing.device === resources.device) {
      return existing.context;
    }
    const context = existing?.context ?? canvas.getContext('webgpu');
    if (!context) throw new Error('Unable to create a WebGPU canvas context.');
    context.configure({
      device: resources.device,
      format: resources.format,
      alphaMode: 'premultiplied',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC
    });
    this.#contexts.set(canvas, { context, device: resources.device });
    return context;
  }

  #channel(resources: Resources, name: string): GpuChannel {
    const existing = this.#channels.get(name);
    if (existing) return existing;
    const channel: GpuChannel = {
      uniform: resources.device.createBuffer({
        label: `preview-uniform-${name}`,
        size: PREVIEW_UNIFORM_BYTES,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST
      }),
      lut: createLutTexture(resources.device, ['#000000', '#ffffff']),
      lutKey: '',
      bindingRevision: 0,
      boundRevision: -1
    };
    this.#channels.set(name, channel);
    return channel;
  }

  #uploadPlanes(device: GPUDevice, frame: DecodedPreviewFrame): TexturePlanes {
    const { source: header, shuffled } = frame;
    const pixels = header.width * header.height;
    const bytes = new Uint8Array(shuffled);
    if (bytes.byteLength !== pixels * 2) throw new Error('Decoded preview plane length does not match its header.');
    const create = (label: string) =>
      device.createTexture({
        label,
        size: [header.width, header.height],
        format: 'r8uint',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST
      });
    const low = create(`preview-${header.layer}-low`);
    const high = create(`preview-${header.layer}-high`);
    const layout = { bytesPerRow: header.width, rowsPerImage: header.height };
    device.queue.writeTexture({ texture: low }, bytes.subarray(0, pixels), layout, [header.width, header.height]);
    device.queue.writeTexture({ texture: high }, bytes.subarray(pixels), layout, [header.width, header.height]);
    return {
      low,
      high,
      bytes,
      header,
      deliveryStreamId: frame.delivery.delivery_cursor.stream_id,
      deliverySeq: frame.delivery.delivery_cursor.seq
    };
  }

  #bindGroup(resources: Resources, channel: GpuChannel): GPUBindGroup {
    if (channel.bindGroup && channel.boundRevision === channel.bindingRevision) return channel.bindGroup;
    const overview = channel.overview;
    const detail = channel.viewport;
    channel.bindGroup = resources.device.createBindGroup({
      layout: resources.pipeline.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: channel.uniform } },
        { binding: 1, resource: (overview?.low ?? resources.fallback).createView() },
        { binding: 2, resource: (overview?.high ?? resources.fallback).createView() },
        { binding: 3, resource: (detail?.low ?? resources.fallback).createView() },
        { binding: 4, resource: (detail?.high ?? resources.fallback).createView() },
        { binding: 5, resource: channel.lut.createView() },
        { binding: 6, resource: resources.sampler }
      ]
    });
    channel.boundRevision = channel.bindingRevision;
    return channel.bindGroup;
  }

  #updateLut(resources: Resources, channel: GpuChannel, colormap: string | null, catalog: ColormapCatalog): void {
    const stops = resolveColormapStops(colormap, catalog);
    const key = stops.join(',');
    if (key === channel.lutKey) return;
    const previous = channel.lut;
    channel.lut = createLutTexture(resources.device, stops);
    channel.lutKey = key;
    channel.bindingRevision++;
    previous.destroy();
  }

  #destroyPlanes(planes?: TexturePlanes): void {
    planes?.low.destroy();
    planes?.high.destroy();
  }
}

function normalizedQuarterTurns(degrees: number): number {
  return ((Math.round(degrees / 90) % 4) + 4) % 4;
}

function toSensorPoint(stageX: number, stageY: number, rotationQuarterTurns: number): [number, number] {
  switch (rotationQuarterTurns) {
    case 1:
      return [stageY, 1 - stageX];
    case 2:
      return [1 - stageX, 1 - stageY];
    case 3:
      return [1 - stageY, stageX];
    default:
      return [stageX, stageY];
  }
}

function normalizedRect(header?: PreviewSourceHeader): [number, number, number, number] {
  if (!header) return [0, 0, 1, 1];
  const rect = header.source_rect_px;
  return [
    rect.x / header.sensor_width,
    rect.y / header.sensor_height,
    rect.width / header.sensor_width,
    rect.height / header.sensor_height
  ];
}

/** Whether every active visible channel provides physical display dimensions for consistent box sizing. */
function useDisplayDimensions(
  channels: readonly Pick<
    PreviewRenderChannel,
    'visible' | 'sensorWidth' | 'sensorHeight' | 'displayWidth' | 'displayHeight'
  >[]
): boolean {
  let hasAny = false;
  for (const ch of channels) {
    if (!ch.visible) continue;
    const hasDisplay = (ch.displayWidth ?? 0) > 0 && (ch.displayHeight ?? 0) > 0;
    const hasSensor = ch.sensorWidth > 0 && ch.sensorHeight > 0;
    if (!hasDisplay && !hasSensor) continue;
    if (!hasDisplay) return false;
    hasAny = true;
  }
  return hasAny;
}

/** Unrotated width/height used to place a channel inside the shared bounding box. */
export function channelBoxSize(
  channel: Pick<PreviewRenderChannel, 'sensorWidth' | 'sensorHeight' | 'displayWidth' | 'displayHeight'>,
  useDisplay: boolean
): { width: number; height: number } {
  if (useDisplay && (channel.displayWidth ?? 0) > 0 && (channel.displayHeight ?? 0) > 0) {
    return { width: channel.displayWidth!, height: channel.displayHeight! };
  }
  return { width: channel.sensorWidth, height: channel.sensorHeight };
}

function rotateDisplayOffset(dx: number, dy: number, rotationDeg: number): { x: number; y: number } {
  switch (normalizedQuarterTurns(rotationDeg)) {
    case 1:
      return { x: -dy, y: dx };
    case 2:
      return { x: -dx, y: -dy };
    case 3:
      return { x: dy, y: -dx };
    default:
      return { x: dx, y: dy };
  }
}

function fineInverseMatrix(fineRotationDeg: number | undefined, aspect: number): [number, number, number, number] {
  if (!fineRotationDeg || !Number.isFinite(fineRotationDeg) || Math.abs(fineRotationDeg) < 1e-6 || aspect <= 0) {
    return [1, 0, 0, 1];
  }
  const rad = (fineRotationDeg * Math.PI) / 180;
  const c = Math.cos(rad);
  const s = Math.sin(rad);
  return [c, s / aspect, -s * aspect, c];
}

export interface ChannelBoundingBox {
  minX: number;
  minY: number;
  maxW: number;
  maxH: number;
  physical: boolean;
}

/** Bounding-box extents across visible channels in stage orientation, including any calibrated offsets. */
export function channelBoundingBox(
  channels: readonly Pick<
    PreviewRenderChannel,
    | 'visible'
    | 'rotationDeg'
    | 'sensorWidth'
    | 'sensorHeight'
    | 'displayWidth'
    | 'displayHeight'
    | 'displayOffsetX'
    | 'displayOffsetY'
    | 'fineRotationDeg'
  >[]
): ChannelBoundingBox {
  const physical = useDisplayDimensions(channels);
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const channel of channels) {
    if (!channel.visible) continue;
    const { width, height } = channelBoxSize(channel, physical);
    if (width <= 0 || height <= 0) continue;
    const swapped = normalizedQuarterTurns(channel.rotationDeg) % 2 !== 0;
    const rw = swapped ? height : width;
    const rh = swapped ? width : height;
    const rad = ((channel.fineRotationDeg ?? 0) * Math.PI) / 180;
    const c = Math.abs(Math.cos(rad));
    const s = Math.abs(Math.sin(rad));
    const envW = physical ? c * rw + s * rh : rw;
    const envH = physical ? s * rw + c * rh : rh;
    const ctr = physical
      ? rotateDisplayOffset(channel.displayOffsetX ?? 0, channel.displayOffsetY ?? 0, channel.rotationDeg)
      : { x: 0, y: 0 };
    minX = Math.min(minX, ctr.x - envW / 2);
    maxX = Math.max(maxX, ctr.x + envW / 2);
    minY = Math.min(minY, ctr.y - envH / 2);
    maxY = Math.max(maxY, ctr.y + envH / 2);
  }
  if (!Number.isFinite(minX)) return { minX: 0, minY: 0, maxW: 0, maxH: 0, physical };
  return { minX, minY, maxW: maxX - minX, maxH: maxY - minY, physical };
}

/** Normalized placement and inverse fine-rotation matrix of one channel inside `box`. */
export function channelPlacement(
  channel: Pick<
    PreviewRenderChannel,
    | 'rotationDeg'
    | 'scale'
    | 'sensorWidth'
    | 'sensorHeight'
    | 'displayWidth'
    | 'displayHeight'
    | 'displayOffsetX'
    | 'displayOffsetY'
    | 'fineRotationDeg'
  >,
  box: ChannelBoundingBox
): { offsetX: number; offsetY: number; scaleX: number; scaleY: number; fineInv: [number, number, number, number] } {
  const swapped = normalizedQuarterTurns(channel.rotationDeg) % 2 !== 0;
  const scale = normalizeChannelScale(channel.scale);
  const { width, height } = channelBoxSize(channel, box.physical);
  const rw = swapped ? height : width;
  const rh = swapped ? width : height;
  const scaleX = (rw / box.maxW) * scale;
  const scaleY = (rh / box.maxH) * scale;
  const ctr = box.physical
    ? rotateDisplayOffset(channel.displayOffsetX ?? 0, channel.displayOffsetY ?? 0, channel.rotationDeg)
    : { x: 0, y: 0 };
  const offsetX = (ctr.x - box.minX) / box.maxW - scaleX / 2;
  const offsetY = (ctr.y - box.minY) / box.maxH - scaleY / 2;
  const fineInv = box.physical ? fineInverseMatrix(channel.fineRotationDeg, rh > 0 ? rw / rh : 1) : [1, 0, 0, 1];
  return { offsetX, offsetY, scaleX, scaleY, fineInv: fineInv as [number, number, number, number] };
}

function createLutTexture(device: GPUDevice, stops: string[]): GPUTexture {
  const width = 256;
  const bytes = new Uint8Array(width * 4);
  const colors = stops.length > 0 ? stops.map(parseHex) : [parseHex('#000000'), parseHex('#ffffff')];
  for (let index = 0; index < width; index++) {
    const position = (index / (width - 1)) * (colors.length - 1);
    const left = Math.floor(position);
    const right = Math.min(colors.length - 1, left + 1);
    const amount = position - left;
    const offset = index * 4;
    for (let component = 0; component < 3; component++) {
      bytes[offset + component] = Math.round(
        colors[left][component] * (1 - amount) + colors[right][component] * amount
      );
    }
    bytes[offset + 3] = 255;
  }
  const texture = device.createTexture({
    label: 'preview-colormap',
    size: [width, 1],
    format: 'rgba8unorm',
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST
  });
  device.queue.writeTexture({ texture }, bytes, { bytesPerRow: width * 4 }, [width, 1]);
  return texture;
}

function parseHex(value: string): [number, number, number] {
  const hex = value.replace('#', '');
  if (hex.length === 3) {
    return [0, 1, 2].map((index) => parseInt(hex[index] + hex[index], 16)) as [number, number, number];
  }
  if (hex.length >= 6) {
    return [parseInt(hex.slice(0, 2), 16), parseInt(hex.slice(2, 4), 16), parseInt(hex.slice(4, 6), 16)];
  }
  return [255, 255, 255];
}
