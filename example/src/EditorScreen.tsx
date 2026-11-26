import { useCallback, useEffect, useRef, useState } from 'react';
import {
  ActivityIndicator,
  Alert,
  LayoutChangeEvent,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  View,
} from 'react-native';
import { Image } from 'expo-image';
import { File, Paths } from 'expo-file-system';
import * as MediaLibrary from 'expo-media-library';
import { Ionicons } from '@expo/vector-icons';
import { GestureDetector, Gesture } from 'react-native-gesture-handler';
import Animated, {
  FadeIn,
  FadeOut,
  useAnimatedStyle,
  useSharedValue,
  withDelay,
  withTiming,
} from 'react-native-reanimated';
import { useSafeAreaInsets } from 'react-native-safe-area-context';
import Rockenhancer from 'rockenhancer';

import { Filter, FILTERS, filterKey, SCALE, Tab, TABS } from './presets';
import ScaleSlider from './ScaleSlider';
import { useZoom } from './useZoom';

const ACCENT = '#c8743a';
const HANDLE_HIT = 48;

type Applied = { filter: Filter; scale: number; uri: string };

export default function EditorScreen(props: {
  inputUri: string;
  inputAspect: number;
  onBack: () => void;
}) {
  const insets = useSafeAreaInsets();
  const [size, setSize] = useState({ w: 0, h: 0 });
  const [aspect, setAspect] = useState(props.inputAspect);

  const [tab, setTab] = useState<Tab>('yxx');
  const [applied, setApplied] = useState<Applied | null>(null);
  const [scale, setScale] = useState(SCALE.initial);
  const [liveScale, setLiveScale] = useState(SCALE.initial);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [pending, setPending] = useState<string | null>(null);
  const [menuOpen, setMenuOpen] = useState(false);
  const [comparing, setComparing] = useState(false);
  const [toast, setToast] = useState<string | null>(null);

  // Resultados ya calculados para esta foto: volver a un filtro es instantáneo.
  const cache = useRef(new Map<string, string>());
  const lastRequest = useRef(0);

  const { gesture, transformStyle, active } = useZoom(size.w, size.h, aspect);

  const onLayout = (e: LayoutChangeEvent) => {
    const { width, height } = e.nativeEvent.layout;
    setSize({ w: width, h: height });
  };

  useEffect(() => {
    if (!toast) return;
    const t = setTimeout(() => setToast(null), 2200);
    return () => clearTimeout(t);
  }, [toast]);

  const applyFilter = useCallback(
    async (filter: Filter, scale: number) => {
      const key = filterKey(filter, scale);
      const requestId = ++lastRequest.current;
      const cached = cache.current.get(key);
      if (cached) {
        setPending(null);
        setApplied({ filter, scale, uri: cached });
        return;
      }
      setPending(filter.name);
      try {
        const uri = await Rockenhancer.processPreview(
          props.inputUri,
          1980,
          50,
          filter.mode,
          filter.factors,
          scale,
        );
        cache.current.set(key, uri);
        // Si el usuario ya eligió otro filtro, solo guardamos este en caché.
        if (requestId === lastRequest.current) setApplied({ filter, scale, uri });
      } catch (e) {
        if (requestId === lastRequest.current) Alert.alert('Error al procesar', String(e));
      } finally {
        if (requestId === lastRequest.current) setPending(null);
      }
    },
    [props.inputUri],
  );

  // Al soltar el deslizador se vuelve a aplicar el filtro actual con la nueva escala.
  const commitScale = (v: number) => {
    setLiveScale(v);
    if (v === scale) return;
    setScale(v);
    if (applied) applyFilter(applied.filter, v);
  };

  const saveProcessed = async () => {
    setMenuOpen(false);
    if (!applied) return;
    try {
      const perm = await MediaLibrary.requestPermissionsAsync(true);
      if (!perm.granted) return Alert.alert('Permiso de galería denegado');
      // Copia con un nombre descriptivo antes de guardarla en la galería.
      const stamp = new Date().toISOString().replace(/[-:]/g, '').replace('T', '_').slice(0, 15);
      const { filter, scale: s } = applied;
      const dest = new File(Paths.cache, `RockEnhancer_${filter.name}_s${s}_${stamp}.jpg`);
      if (dest.exists) dest.delete();
      new File(applied.uri).copy(dest);
      await MediaLibrary.saveToLibraryAsync(dest.uri);
      setToast(`Guardada en la galería (${filter.name}, escala ${s})`);
    } catch (e) {
      Alert.alert('Error al guardar', String(e));
    }
  };

  // --- Comparación: divisor arrastrable entre original (izquierda) y procesada.
  const split = useSharedValue(0);
  const toggleCompare = () => {
    setMenuOpen(false);
    if (!comparing) split.value = size.w / 2;
    setComparing((c) => !c);
  };
  const handleGesture = Gesture.Pan()
    .hitSlop({ horizontal: 8 })
    .onChange((e) => {
      split.value = Math.min(Math.max(split.value + e.changeX, 0), size.w);
    });
  const clipStyle = useAnimatedStyle(() => ({ width: split.value }));
  const handleStyle = useAnimatedStyle(() => ({
    transform: [{ translateX: split.value - HANDLE_HIT / 2 }],
  }));

  // El panel inferior se oculta mientras el usuario mueve o hace zoom.
  const panelStyle = useAnimatedStyle(() => {
    const hidden = active.value > 0;
    return {
      opacity: hidden ? withTiming(0, { duration: 120 }) : withDelay(250, withTiming(1)),
      transform: [
        { translateY: hidden ? withTiming(60, { duration: 160 }) : withDelay(250, withTiming(0)) },
      ],
    };
  });

  const layer = (uri: string, onLoad?: boolean) => (
    <Animated.View style={[{ width: size.w, height: size.h }, transformStyle]}>
      <Image
        source={{ uri }}
        style={StyleSheet.absoluteFill}
        contentFit="contain"
        transition={120}
        onLoad={
          onLoad ? (e) => e.source.height && setAspect(e.source.width / e.source.height) : undefined
        }
      />
    </Animated.View>
  );

  const showCompare = comparing && applied != null;

  return (
    <View style={styles.container}>
      <GestureDetector gesture={gesture}>
        <View style={StyleSheet.absoluteFill} onLayout={onLayout} collapsable={false}>
          {size.w > 0 && (
            <>
              {layer(applied?.uri ?? props.inputUri, !applied)}
              {showCompare && (
                <Animated.View style={[styles.clip, clipStyle]}>
                  {layer(props.inputUri)}
                </Animated.View>
              )}
            </>
          )}
        </View>
      </GestureDetector>

      {showCompare && (
        <>
          <GestureDetector gesture={handleGesture}>
            <Animated.View style={[styles.handleHit, handleStyle]}>
              <View style={styles.handleLine} />
              <View style={styles.handleKnob}>
                <Ionicons name="code-outline" size={20} color="#222" />
              </View>
            </Animated.View>
          </GestureDetector>
          <View style={[styles.labels, { top: insets.top + 64 }]} pointerEvents="none">
            <Text style={styles.label}>Original</Text>
            <Text style={styles.label}>{applied.filter.name}</Text>
          </View>
        </>
      )}

      {pending && (
        <View style={styles.spinnerWrap} pointerEvents="none">
          <View style={styles.spinnerBox}>
            <ActivityIndicator size="large" color="#fff" />
            <Text style={styles.spinnerText}>Aplicando {pending}…</Text>
          </View>
        </View>
      )}

      {/* Botones flotantes superiores */}
      <RoundButton
        icon="chevron-back"
        onPress={props.onBack}
        style={{ top: insets.top + 12, left: 16 }}
      />
      <RoundButton
        icon="ellipsis-vertical"
        onPress={() => setMenuOpen((o) => !o)}
        style={{ top: insets.top + 12, right: 16 }}
      />

      {menuOpen && (
        <>
          <Pressable style={StyleSheet.absoluteFill} onPress={() => setMenuOpen(false)} />
          <Animated.View
            entering={FadeIn.duration(120)}
            exiting={FadeOut.duration(100)}
            style={[styles.menu, { top: insets.top + 64 }]}>
            <MenuItem
              icon="git-compare-outline"
              label="Comparación"
              checked={comparing}
              disabled={!applied}
              onPress={toggleCompare}
            />
            <View style={styles.menuDivider} />
            <MenuItem
              icon="download-outline"
              label="Guardar como"
              disabled={!applied}
              onPress={saveProcessed}
            />
          </Animated.View>
        </>
      )}

      {/* Panel inferior de filtros */}
      <Animated.View style={[styles.panel, { paddingBottom: insets.bottom + 12 }, panelStyle]}>
        <View style={styles.tabsRow}>
          <View style={styles.tabs}>
            {TABS.map(({ key, label }) => (
              <Pressable
                key={key}
                onPress={() => setTab(key)}
                style={[styles.tab, tab === key && styles.tabOn]}>
                <Text style={[styles.tabText, tab === key && styles.tabTextOn]}>{label}</Text>
              </Pressable>
            ))}
          </View>
          <Pressable onPress={() => setSettingsOpen((o) => !o)} hitSlop={10} style={styles.cog}>
            <Ionicons
              name={settingsOpen ? 'settings' : 'settings-outline'}
              size={22}
              color={settingsOpen ? ACCENT : '#fff'}
            />
          </Pressable>
        </View>
        {settingsOpen && (
          <Animated.View entering={FadeIn.duration(150)} style={styles.scaleRow}>
            <Text style={styles.scaleLabel}>Escala</Text>
            <View style={{ flex: 1 }}>
              <ScaleSlider
                value={scale}
                min={SCALE.min}
                max={SCALE.max}
                step={SCALE.step}
                color={ACCENT}
                onChange={setLiveScale}
                onCommit={commitScale}
              />
            </View>
            <Text style={styles.scaleValue}>{liveScale.toFixed(1)}</Text>
          </Animated.View>
        )}
        <ScrollView
          horizontal
          showsHorizontalScrollIndicator={false}
          contentContainerStyle={styles.chips}>
          {FILTERS[tab].map((f) => {
            const selected = applied?.filter.name === f.name;
            const loading = pending === f.name;
            return (
              <Pressable
                key={f.name}
                onPress={() => applyFilter(f, scale)}
                style={[styles.chip, (selected || loading) && styles.chipOn]}>
                <Text style={styles.chipName}>{f.name}</Text>
                <Text style={styles.chipFactors}>{f.hint}</Text>
              </Pressable>
            );
          })}
        </ScrollView>
      </Animated.View>

      {toast && (
        <Animated.View
          entering={FadeIn}
          exiting={FadeOut}
          style={[styles.toast, { top: insets.top + 16 }]}
          pointerEvents="none">
          <Text style={styles.toastText}>{toast}</Text>
        </Animated.View>
      )}
    </View>
  );
}

function RoundButton(props: {
  icon: keyof typeof Ionicons.glyphMap;
  onPress: () => void;
  style: object;
}) {
  return (
    <Pressable
      onPress={props.onPress}
      hitSlop={8}
      style={({ pressed }) => [styles.round, props.style, pressed && { opacity: 0.6 }]}>
      <Ionicons name={props.icon} size={22} color="#fff" />
    </Pressable>
  );
}

function MenuItem(props: {
  icon: keyof typeof Ionicons.glyphMap;
  label: string;
  onPress: () => void;
  checked?: boolean;
  disabled?: boolean;
}) {
  return (
    <Pressable
      onPress={props.onPress}
      disabled={props.disabled}
      style={({ pressed }) => [
        styles.menuItem,
        pressed && { backgroundColor: 'rgba(255,255,255,0.08)' },
        props.disabled && { opacity: 0.35 },
      ]}>
      <Ionicons name={props.icon} size={20} color="#fff" />
      <Text style={styles.menuText}>{props.label}</Text>
      {props.checked && <Ionicons name="checkmark" size={20} color={ACCENT} />}
    </Pressable>
  );
}

const styles = StyleSheet.create({
  container: { flex: 1, backgroundColor: '#000' },
  clip: { position: 'absolute', left: 0, top: 0, bottom: 0, overflow: 'hidden' },

  handleHit: {
    position: 'absolute',
    top: 0,
    bottom: 0,
    left: 0,
    width: HANDLE_HIT,
    alignItems: 'center',
    justifyContent: 'center',
  },
  handleLine: { position: 'absolute', top: 0, bottom: 0, width: 2, backgroundColor: '#fff' },
  handleKnob: {
    width: 40,
    height: 40,
    borderRadius: 20,
    backgroundColor: '#fff',
    alignItems: 'center',
    justifyContent: 'center',
    elevation: 4,
    shadowColor: '#000',
    shadowOpacity: 0.3,
    shadowRadius: 4,
    shadowOffset: { width: 0, height: 2 },
  },
  labels: {
    position: 'absolute',
    left: 16,
    right: 16,
    flexDirection: 'row',
    justifyContent: 'space-between',
  },
  label: {
    color: '#fff',
    fontSize: 13,
    fontWeight: '600',
    backgroundColor: 'rgba(0,0,0,0.55)',
    paddingHorizontal: 10,
    paddingVertical: 4,
    borderRadius: 12,
    overflow: 'hidden',
  },

  spinnerWrap: { ...StyleSheet.absoluteFillObject, alignItems: 'center', justifyContent: 'center' },
  spinnerBox: {
    backgroundColor: 'rgba(0,0,0,0.65)',
    paddingHorizontal: 24,
    paddingVertical: 18,
    borderRadius: 16,
    alignItems: 'center',
    gap: 10,
  },
  spinnerText: { color: '#fff', fontSize: 14, fontWeight: '600' },

  round: {
    position: 'absolute',
    width: 44,
    height: 44,
    borderRadius: 22,
    backgroundColor: 'rgba(0,0,0,0.55)',
    alignItems: 'center',
    justifyContent: 'center',
  },

  menu: {
    position: 'absolute',
    right: 16,
    minWidth: 210,
    backgroundColor: '#222',
    borderRadius: 14,
    paddingVertical: 6,
    elevation: 8,
    shadowColor: '#000',
    shadowOpacity: 0.4,
    shadowRadius: 10,
    shadowOffset: { width: 0, height: 4 },
  },
  menuItem: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 12,
    paddingHorizontal: 16,
    paddingVertical: 12,
  },
  menuText: { flex: 1, color: '#fff', fontSize: 16 },
  menuDivider: { height: StyleSheet.hairlineWidth, backgroundColor: '#444', marginHorizontal: 12 },

  panel: {
    position: 'absolute',
    left: 0,
    right: 0,
    bottom: 0,
    paddingTop: 12,
    backgroundColor: 'rgba(0,0,0,0.7)',
    borderTopLeftRadius: 20,
    borderTopRightRadius: 20,
    gap: 12,
  },
  tabsRow: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    gap: 10,
  },
  cog: { padding: 4 },
  scaleRow: { flexDirection: 'row', alignItems: 'center', gap: 12, paddingHorizontal: 20 },
  scaleLabel: { color: '#ddd', fontSize: 13, fontWeight: '600' },
  scaleValue: {
    color: '#fff',
    fontSize: 14,
    fontWeight: '700',
    width: 40,
    textAlign: 'right',
    fontVariant: ['tabular-nums'],
  },
  tabs: {
    flexDirection: 'row',
    backgroundColor: 'rgba(255,255,255,0.12)',
    borderRadius: 10,
    padding: 3,
  },
  tab: { paddingHorizontal: 22, paddingVertical: 6, borderRadius: 8 },
  tabOn: { backgroundColor: '#fff' },
  tabText: { color: '#ddd', fontSize: 14, fontWeight: '700' },
  tabTextOn: { color: '#111' },
  chips: { paddingHorizontal: 16, gap: 8 },
  chip: {
    minWidth: 76,
    paddingHorizontal: 12,
    paddingVertical: 8,
    borderRadius: 12,
    alignItems: 'center',
    backgroundColor: 'rgba(255,255,255,0.1)',
    borderWidth: 1.5,
    borderColor: 'transparent',
  },
  chipOn: { borderColor: ACCENT, backgroundColor: 'rgba(200,116,58,0.25)' },
  chipName: { color: '#fff', fontSize: 15, fontWeight: '700' },
  chipFactors: { color: '#bbb', fontSize: 11, marginTop: 2 },

  toast: {
    position: 'absolute',
    alignSelf: 'center',
    backgroundColor: 'rgba(30,30,30,0.92)',
    paddingHorizontal: 16,
    paddingVertical: 10,
    borderRadius: 20,
  },
  toastText: { color: '#fff', fontSize: 14 },
});
