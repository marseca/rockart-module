import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { ActivityIndicator, Alert, LogBox, Pressable, ScrollView, StyleSheet, Text, View } from 'react-native';
import { useSafeAreaInsets } from 'react-native-safe-area-context';
import { Ionicons } from '@expo/vector-icons';
import {
  AlphaType,
  ColorType,
  FilterMode,
  MipmapMode,
  Skia,
  TileMode,
  type SkImage,
} from '@shopify/react-native-skia';
import { useCameraPermission, usePhotoOutput, type Frame } from 'react-native-vision-camera';
import { SkiaCamera, type SkiaOnFrameState } from 'react-native-vision-camera-skia';
import { createSynchronizable, scheduleOnRN } from 'react-native-worklets';

import ScaleSlider from './ScaleSlider';
import { FILTERS, SCALE, type Filter } from './presets';
import {
  blendParams,
  computeLiveParams,
  IDENTITY_PARAMS,
  LIVE_SHADER,
  toUniforms,
  type LiveParams,
} from './liveMath';

const ACCENT = '#c2561b';
/** Muestra para estadísticas (≈19k píxeles, como el paso de muestreo de DStretch). */
const SAMPLE_W = 160;
const SAMPLE_H = 120;
/** Tomar una muestra cada N fotogramas (~3 Hz a 30 fps). */
const STATS_EVERY = 10;
/** Resolución de los fotogramas en vivo: limita la memoria por fotograma. */
const TARGET_RESOLUTION = { width: 1280, height: 720 };
/** Suavizado exponencial entre actualizaciones (evita parpadeo). */
const SMOOTHING = 0.35;

const effect = Skia.RuntimeEffect.Make(LIVE_SHADER)!;
const LIVE_FILTERS: Filter[] = [...FILTERS.yxx, ...FILTERS.lxx, ...FILTERS.others];

/** Parámetros del shader compartidos entre hilos, etiquetados con el filtro@escala que los generó. */
type SharedParams = { key: string; params: LiveParams } | null;

// SkiaCamera no permite pasar onFrameDropped, así que VisionCamera hace console.warn por cada
// fotograma perdido; en desarrollo LogBox los procesa en el hilo JS y lo atasca.
LogBox.ignoreLogs(['Frame Dropped!']);

declare const globalThis: { __rkFrame?: number };

export type CapturedPhoto = { uri: string; aspect: number };

export default function LiveCameraScreen(props: {
  onBack: () => void;
  onCaptured: (photo: CapturedPhoto) => void;
}) {
  const insets = useSafeAreaInsets();
  const { hasPermission, requestPermission } = useCameraPermission();
  const photoOutput = usePhotoOutput({ containerFormat: 'jpeg', qualityPrioritization: 'quality' });
  const [filter, setFilter] = useState<Filter>(FILTERS.yxx[0]);
  const [scale, setScale] = useState(SCALE.initial);
  const [liveScale, setLiveScale] = useState(SCALE.initial);
  const [locked, setLocked] = useState(false);
  const [busy, setBusy] = useState(false);
  const outputs = useMemo(() => [photoOutput], [photoOutput]);

  useEffect(() => {
    if (!hasPermission) requestPermission();
  }, [hasPermission, requestPermission]);

  const paint = useMemo(() => Skia.Paint(), []);
  const samplePaint = useMemo(() => Skia.Paint(), []);
  const paramsSync = useMemo(() => createSynchronizable<SharedParams>(null), []);
  const key = `${filter.name}@${scale}`;

  // Último filtro/escala y últimos parámetros calculados (hilo JS).
  const current = useRef({ filter, scale });
  current.current = { filter, scale };
  const lastParams = useRef<SharedParams>(null);

  // Hilo JS: recibe la miniatura 160x120 ya en CPU, calcula las estadísticas y publica los
  // parámetros para el hilo de la cámara. Leer píxeles aquí es seguro (en el hilo de la cámara,
  // SkImage.readPixels provoca un crash nativo) y no se retiene ningún buffer de la cámara.
  const onSample = useCallback(
    (img: SkImage, sampleKey: string) => {
      try {
        const { filter: f, scale: s } = current.current;
        const k = `${f.name}@${s}`;
        if (sampleKey !== k) return; // muestra de un filtro/escala anterior
        const pixels = img.readPixels(0, 0, {
          width: SAMPLE_W,
          height: SAMPLE_H,
          colorType: ColorType.RGBA_8888,
          alphaType: AlphaType.Unpremul,
        });
        if (!pixels) return;
        const next = computeLiveParams(pixels, SAMPLE_W * SAMPLE_H, f.mode, f.factors, s);
        if (!next) return; // muestra casi uniforme (p. ej. fotograma negro al arrancar)
        const prev = lastParams.current?.key === k ? lastParams.current.params : null;
        const shared: SharedParams = { key: k, params: prev ? blendParams(prev, next, SMOOTHING) : next };
        lastParams.current = shared;
        paramsSync.setBlocking(shared);
      } catch (e) {
        console.warn('[live] error en estadísticas', e);
      } finally {
        img.dispose();
      }
    },
    [paramsSync],
  );

  // Hilo de la cámara: solo GPU. Reduce el fotograma a una miniatura (copiada a CPU para cruzar
  // de hilo, como hace SkiaCamera con la vista previa) y dibuja con el shader. Todo lo que se
  // crea por fotograma se libera explícitamente.
  const onFrame = useCallback(
    (frame: Frame, render: (draw: (s: SkiaOnFrameState) => void) => void) => {
      'worklet';
      const n = globalThis.__rkFrame ?? 0;
      globalThis.__rkFrame = n + 1;

      render(({ canvas, frameTexture }) => {
        if (!locked && n % STATS_EVERY === 0) {
          const surface = Skia.Surface.MakeOffscreen(SAMPLE_W, SAMPLE_H);
          let snapshot: SkImage | null = null;
          try {
            if (surface) {
              surface.getCanvas().drawImageRect(
                frameTexture,
                Skia.XYWHRect(0, 0, frameTexture.width(), frameTexture.height()),
                Skia.XYWHRect(0, 0, SAMPLE_W, SAMPLE_H),
                samplePaint,
              );
              snapshot = surface.makeImageSnapshot();
              const cpu = snapshot.makeNonTextureImage();
              if (cpu) scheduleOnRN(onSample, cpu, key);
            }
          } finally {
            snapshot?.dispose();
            surface?.dispose();
          }
        }

        const shared = paramsSync.getDirty();
        const p = shared && shared.key === key ? shared.params : IDENTITY_PARAMS;
        const image = frameTexture.makeShaderOptions(
          TileMode.Clamp,
          TileMode.Clamp,
          FilterMode.Linear,
          MipmapMode.None,
        );
        const shader = effect.makeShaderWithChildren(toUniforms(p), [image]);
        if (shader) {
          paint.setShader(shader);
          // drawImage() ignora el shader del paint: se pinta un rectángulo del tamaño del fotograma.
          canvas.drawRect(Skia.XYWHRect(0, 0, frameTexture.width(), frameTexture.height()), paint);
          paint.setShader(null);
          shader.dispose();
        } else {
          canvas.drawImage(frameTexture, 0, 0);
        }
        image.dispose();
      });
      frame.dispose();
    },
    [key, locked, paint, samplePaint, onSample, paramsSync],
  );

  const capture = async () => {
    setBusy(true);
    try {
      const photo = await photoOutput.capturePhotoToFile({}, {});
      const rotated = photo.orientation === 'left' || photo.orientation === 'right';
      const w = rotated ? photo.height : photo.width;
      const h = rotated ? photo.width : photo.height;
      props.onCaptured({ uri: `file://${photo.filePath}`, aspect: w / h });
    } catch (e) {
      Alert.alert('Error al capturar', String(e));
      setBusy(false);
    }
  };

  if (!hasPermission) {
    return (
      <View style={[styles.center, { paddingTop: insets.top }]}>
        <Text style={styles.msg}>Se necesita permiso de cámara.</Text>
        <Pressable onPress={props.onBack} style={styles.pill}>
          <Text style={styles.pillText}>Volver</Text>
        </Pressable>
      </View>
    );
  }

  return (
    <View style={styles.root}>
      <SkiaCamera
        style={StyleSheet.absoluteFill}
        device="back"
        isActive
        outputs={outputs}
        targetResolution={TARGET_RESOLUTION}
        onFrame={onFrame}
      />

      <View style={[styles.topBar, { paddingTop: insets.top + 8 }]}>
        <Pressable onPress={props.onBack} hitSlop={12} style={styles.iconBtn}>
          <Ionicons name="chevron-back" size={26} color="#fff" />
        </Pressable>
        <Text style={styles.title}>
          {filter.name} · s {scale}
        </Text>
        <Pressable onPress={() => setLocked((v) => !v)} hitSlop={12} style={styles.iconBtn}>
          <Ionicons
            name={locked ? 'lock-closed' : 'lock-open-outline'}
            size={24}
            color={locked ? ACCENT : '#fff'}
          />
        </Pressable>
      </View>

      <View style={[styles.bottom, { paddingBottom: insets.bottom + 12 }]}>
        <ScrollView horizontal showsHorizontalScrollIndicator={false} contentContainerStyle={styles.chips}>
          {LIVE_FILTERS.map((f) => (
            <Pressable
              key={f.name}
              onPress={() => setFilter(f)}
              style={[styles.chip, f.name === filter.name && styles.chipOn]}>
              <Text style={styles.chipText}>{f.name}</Text>
            </Pressable>
          ))}
        </ScrollView>
        <View style={styles.sliderRow}>
          <Text style={styles.sliderLabel}>s {liveScale}</Text>
          <View style={{ flex: 1 }}>
            <ScaleSlider
              value={scale}
              min={SCALE.min}
              max={SCALE.max}
              step={SCALE.step}
              color={ACCENT}
              onChange={setLiveScale}
              onCommit={(v) => {
                setLiveScale(v);
                setScale(v);
              }}
            />
          </View>
        </View>
        <Pressable onPress={capture} disabled={busy} style={styles.shutter}>
          {busy ? <ActivityIndicator color="#fff" /> : <View style={styles.shutterInner} />}
        </Pressable>
      </View>
    </View>
  );
}

const styles = StyleSheet.create({
  root: { flex: 1, backgroundColor: '#000' },
  center: { flex: 1, backgroundColor: '#111', alignItems: 'center', justifyContent: 'center', gap: 16 },
  msg: { color: '#ddd', fontSize: 16 },
  pill: { paddingHorizontal: 20, paddingVertical: 10, borderRadius: 20, backgroundColor: ACCENT },
  pillText: { color: '#fff', fontWeight: '700' },
  topBar: {
    position: 'absolute',
    left: 0,
    right: 0,
    top: 0,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    paddingHorizontal: 12,
  },
  iconBtn: { padding: 8, borderRadius: 20, backgroundColor: 'rgba(0,0,0,0.4)' },
  title: { color: '#fff', fontSize: 16, fontWeight: '700', textShadowColor: '#000', textShadowRadius: 4 },
  bottom: {
    position: 'absolute',
    left: 0,
    right: 0,
    bottom: 0,
    paddingTop: 10,
    gap: 10,
    backgroundColor: 'rgba(0,0,0,0.55)',
    alignItems: 'center',
  },
  chips: { paddingHorizontal: 12, gap: 8 },
  chip: { paddingHorizontal: 12, paddingVertical: 7, borderRadius: 16, backgroundColor: 'rgba(255,255,255,0.12)' },
  chipOn: { backgroundColor: ACCENT },
  chipText: { color: '#fff', fontWeight: '700', fontSize: 13 },
  sliderRow: { flexDirection: 'row', alignItems: 'center', gap: 10, paddingHorizontal: 16, alignSelf: 'stretch' },
  sliderLabel: { color: '#fff', width: 52, fontVariant: ['tabular-nums'] },
  shutter: {
    width: 68,
    height: 68,
    borderRadius: 34,
    borderWidth: 4,
    borderColor: '#fff',
    alignItems: 'center',
    justifyContent: 'center',
  },
  shutterInner: { width: 52, height: 52, borderRadius: 26, backgroundColor: '#fff' },
});
