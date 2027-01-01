/**
 * Svelte contexts of the station window. Station-scoped contexts are provided once by the station layout;
 * instrument-scoped contexts are provided by the instrument layouts. Each getter throws if no ancestor provided it.
 */
import { useEventListener } from 'runed';
import { createContext, onDestroy, untrack } from 'svelte';

import {
  calibratedPreviewAlignment,
  effectiveFrameAreaUm,
  type Instrument,
  resolveInstrumentView,
  Station
} from '$lib/core/model';
import { issues } from '$lib/features/issues';
import { gpuBinSignalScale } from '$lib/features/preview/levels';
import { channelCameraKey, PreviewSession } from '$lib/features/preview/session.svelte';
import { RegionSelection } from '$lib/features/stage/region.svelte';

// Station

/** Preview session of the open instrument, or null when none is open. */
export interface PreviewContext {
  current: PreviewSession | null;
}

const [getVoxelStation, setVoxelStation] = createContext<Station>();
const [getPreviewContext, setPreviewContext] = createContext<PreviewContext>();
const [getRegionSelection, setRegionSelection] = createContext<RegionSelection>();

export { getPreviewContext, getRegionSelection, getVoxelStation };

/**
 * Creates the station with its preview session and stage region, and provides them to descendants. The preview
 * session follows the open instrument. The caller starts the station with `initialize()`.
 */
export function provideStationContext(): Station {
  const app = setVoxelStation(new Station());
  const previews = $state<PreviewContext>({ current: null });
  setPreviewContext(previews);
  const region = setRegionSelection(new RegionSelection());
  issues.connect(app, () => previews.current);

  $effect(() => {
    const scope = app.instrument?.sessionId ?? null;
    untrack(() => region.setScope(scope));
  });

  $effect(() => {
    const instrument = app.instrument;
    if (!instrument) {
      previews.current = null;
      return;
    }
    const session = untrack(
      () =>
        new PreviewSession({
          client: app.client,
          instrumentId: instrument.id,
          stationId: instrument.stationId,
          sessionId: instrument.sessionId,
          websocketUrl: app.discovery.realtime.preview_websocket_url,
          protocolVersion: app.discovery.realtime.preview_protocol_version,
          detection: instrument.hal.detection,
          initialStatus: instrument.status,
          initialStateCursor: app.stateCursor,
          catalog: app.discovery.colormaps
        })
    );
    previews.current = session;
    return () => {
      if (previews.current === session) previews.current = null;
      session.dispose();
    };
  });

  $effect(() => {
    const instrument = app.instrument;
    const session = previews.current;
    if (!instrument || !session) return;
    const status = instrument.status;
    const cursor = app.stateCursor;
    untrack(() => session.applyInstrumentStatus(status, cursor));
  });

  // Keep each preview channel's physical display aspect ratio synced with live camera ROI and optics
  // so rectangular GPU binning (gpu_bin_x != gpu_bin_y) and multi-camera overlays render at true scale.
  $effect(() => {
    const instrument = app.instrument;
    const session = previews.current;
    if (!instrument || !session) return;
    const detection = instrument.hal.detection;
    const activeIds = session.channels.filter((ch) => ch.name).map((ch) => channelCameraKey(ch));
    const usePhysical =
      activeIds.length > 0 &&
      activeIds.every((id) => {
        const cam = instrument.cameras.get(id);
        return Boolean(effectiveFrameAreaUm(cam?.frameAreaUm, cam?.pixelSizeUm, detection[id]));
      });
    const alignments = usePhysical
      ? calibratedPreviewAlignment(activeIds, detection, (id) => {
          const cam = instrument.cameras.get(id);
          return { roi: cam?.roi.value ?? null, sensorSizePx: cam?.sensorSizePx ?? null };
        })
      : null;
    const geometries = new Map<
      string,
      {
        width: number;
        height: number;
        offsetX: number;
        offsetY: number;
        fineRotationDeg: number;
        rotationDeg?: number;
        signalScale: number;
      }
    >();
    for (const id of activeIds) {
      const cam = instrument.cameras.get(id);
      const det = detection[id];
      const signalScale = gpuBinSignalScale(
        cam?.getProp('gpu_bin_mode')?.value,
        cam?.getProp('gpu_bin_x')?.value,
        cam?.getProp('gpu_bin_y')?.value
      );
      const sampleArea = usePhysical ? effectiveFrameAreaUm(cam?.frameAreaUm, cam?.pixelSizeUm, det) : null;
      const align = alignments?.get(id);
      if (sampleArea) {
        geometries.set(id, {
          width: sampleArea.x,
          height: sampleArea.y,
          offsetX: align?.offsetXUm ?? 0,
          offsetY: align?.offsetYUm ?? 0,
          fineRotationDeg: align?.fineRotationDeg ?? 0,
          rotationDeg: det?.rotation_deg,
          signalScale
        });
      } else {
        const px = cam?.frameSizePx ?? cam?.sensorSizePx;
        geometries.set(id, {
          width: px && px.x > 0 ? px.x : 0,
          height: px && px.y > 0 ? px.y : 0,
          offsetX: 0,
          offsetY: 0,
          fineRotationDeg: 0,
          rotationDeg: det?.rotation_deg,
          signalScale
        });
      }
    }
    untrack(() => session.syncChannelGeometry((id) => geometries.get(id) ?? null));
  });

  function dispose(): void {
    previews.current?.dispose();
    app.dispose();
  }
  onDestroy(dispose);
  useEventListener(window, 'beforeunload', dispose);

  return app;
}

// Instrument

export interface InstrumentParams {
  stationId: string;
  instrumentId: string;
}

function createPageInstrument(app: Station, params: () => InstrumentParams) {
  const ids = $derived({ stationId: params().stationId, instrumentId: params().instrumentId });
  const open = $derived(app.activeName === ids.instrumentId ? app.instrument : null);
  const saved = $derived(resolveInstrumentView(app.discovery, { kind: 'instrument', name: ids.instrumentId }));
  return {
    get params() {
      return ids;
    },
    get open() {
      return open;
    },
    get saved() {
      return saved;
    },
    get hal() {
      return open?.hal ?? saved?.config?.hal ?? null;
    },
    get imaging() {
      return open?.state.imaging ?? saved?.state?.imaging ?? null;
    }
  };
}

export type PageInstrument = ReturnType<typeof createPageInstrument>;

const [getPageInstrument, setPageInstrument] = createContext<PageInstrument>();
const [getOpenInstrument, setOpenInstrument] = createContext<() => Instrument>();

export { getOpenInstrument, getPageInstrument };

/** Provides the routed instrument to the instrument pages. */
export function providePageInstrument(params: () => InstrumentParams): PageInstrument {
  return setPageInstrument(createPageInstrument(getVoxelStation(), params));
}

/** Provides the open instrument to pages under `(open)`, which render only while it is open. */
export function provideOpenInstrument(): () => Instrument {
  const selected = getPageInstrument();
  // Keep the last instrument so pages unmounting after a close can still read it.
  let last: Instrument | null = null;
  return setOpenInstrument(() => {
    last = selected.open ?? last;
    if (!last) throw new Error('The instrument is not open');
    return last;
  });
}
