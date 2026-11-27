import { useEffect, useState } from 'react';
import { Alert, BackHandler, Linking, Pressable, StyleSheet, Text, View } from 'react-native';
import * as ImagePicker from 'expo-image-picker';
import { StatusBar } from 'expo-status-bar';
import { Ionicons } from '@expo/vector-icons';
import { GestureHandlerRootView } from 'react-native-gesture-handler';
import { SafeAreaProvider, useSafeAreaInsets } from 'react-native-safe-area-context';
import Rockenhancer from 'rockenhancer';

import EditorScreen from './src/EditorScreen';
import HistoryGrid from './src/HistoryGrid';
import LiveCameraScreen from './src/LiveCameraScreen';
import { addToHistory, HistoryItem, loadHistory, removeFromHistory } from './src/history';
import { FILTERS, SCALE } from './src/presets';

// Solo desarrollo: `rockenhancer://selftest?input=<file uri|path>` procesa la imagen
// con el primer filtro de cada pestaña y escribe el resultado en el log de Metro.
async function runSelfTest(url: string) {
  const match = /[?&]input=([^&]+)/.exec(url);
  if (!match) return;
  const input = decodeURIComponent(match[1]);
  for (const f of [FILTERS.yxx[0], FILTERS.lxx[0], ...FILTERS.others]) {
    const t0 = Date.now();
    try {
      const out = await Rockenhancer.processPreview(
        input, 1980, 50, f.mode, f.factors, SCALE.initial,
      );
      console.log(`[selftest] OK ${f.name} ${input} -> ${out} (${Date.now() - t0} ms)`);
    } catch (e) {
      console.log(`[selftest] FAIL ${f.name} ${input}: ${String(e)}`);
    }
  }
}

type Photo = { uri: string; aspect: number };

export default function App() {
  useEffect(() => {
    if (!__DEV__) return;
    const sub = Linking.addEventListener('url', ({ url }) => {
      if (url.startsWith('rockenhancer://selftest')) runSelfTest(url);
    });
    return () => sub.remove();
  }, []);

  const [photo, setPhoto] = useState<Photo | null>(null);
  const [live, setLive] = useState(false);

  // Botón "atrás" de Android: del editor / cámara en vivo vuelve al paso 1 en lugar de salir.
  useEffect(() => {
    if (!photo && !live) return;
    const sub = BackHandler.addEventListener('hardwareBackPress', () => {
      setPhoto(null);
      setLive(false);
      return true;
    });
    return () => sub.remove();
  }, [photo, live]);

  return (
    <GestureHandlerRootView style={{ flex: 1 }}>
      <SafeAreaProvider>
        <StatusBar style="light" />
        {photo ? (
          <EditorScreen
            key={photo.uri}
            inputUri={photo.uri}
            inputAspect={photo.aspect}
            onBack={() => setPhoto(null)}
          />
        ) : live ? (
          <LiveCameraScreen
            onBack={() => setLive(false)}
            onCaptured={(p) => {
              // La foto a resolución completa entra en el histórico y se abre en el editor.
              let uri = p.uri;
              try {
                uri = addToHistory(p.uri, p.aspect).uri;
              } catch (e) {
                console.warn('No se pudo guardar en el histórico', e);
              }
              setLive(false);
              setPhoto({ uri, aspect: p.aspect });
            }}
          />
        ) : (
          <PickScreen onPicked={setPhoto} onLive={() => setLive(true)} />
        )}
      </SafeAreaProvider>
    </GestureHandlerRootView>
  );
}

const PADDING = 24;

function PickScreen({ onPicked, onLive }: { onPicked: (p: Photo) => void; onLive: () => void }) {
  const insets = useSafeAreaInsets();
  const [history, setHistory] = useState<HistoryItem[]>(() => loadHistory());

  const handle = (result: ImagePicker.ImagePickerResult) => {
    if (result.canceled) return;
    const a = result.assets[0];
    const aspect = a.width && a.height ? a.width / a.height : 4 / 3;
    try {
      // Abrimos la copia persistente del histórico, no la URI temporal del selector.
      const item = addToHistory(a.uri, aspect);
      onPicked({ uri: item.uri, aspect });
    } catch (e) {
      console.warn('No se pudo guardar en el histórico', e);
      onPicked({ uri: a.uri, aspect });
    }
  };

  const confirmRemove = (item: HistoryItem) => {
    Alert.alert('Quitar del histórico', '¿Quitar esta imagen de la lista de recientes?', [
      { text: 'Cancelar', style: 'cancel' },
      {
        text: 'Quitar',
        style: 'destructive',
        onPress: () => setHistory(removeFromHistory(item.id)),
      },
    ]);
  };

  const takePhoto = async () => {
    const perm = await ImagePicker.requestCameraPermissionsAsync();
    if (!perm.granted) return Alert.alert('Permiso de cámara denegado');
    handle(await ImagePicker.launchCameraAsync({ quality: 1 }));
  };

  const pickFromGallery = async () => {
    handle(await ImagePicker.launchImageLibraryAsync({ mediaTypes: ['images'], quality: 1 }));
  };

  return (
    <View style={[styles.pick, { paddingTop: insets.top + 32, paddingBottom: insets.bottom + 24 }]}>
      <View>
        <Text style={styles.title}>RockEnhancer</Text>
        <Text style={styles.subtitle}>
          Realce de pinturas rupestres mediante decorrelación PCA (YXX / LXX).
        </Text>
      </View>
      <View style={styles.history}>
        <HistoryGrid
          items={history}
          horizontalPadding={PADDING}
          onOpen={(it) => onPicked({ uri: it.uri, aspect: it.aspect })}
          onLongPress={confirmRemove}
        />
      </View>
      <View style={styles.actions}>
        <BigButton icon="aperture-outline" label="Cámara en vivo" onPress={onLive} />
        <BigButton icon="camera-outline" label="Tomar foto" onPress={takePhoto} />
        <BigButton icon="images-outline" label="Elegir de la galería" onPress={pickFromGallery} />
      </View>
    </View>
  );
}

function BigButton(props: {
  icon: keyof typeof Ionicons.glyphMap;
  label: string;
  onPress: () => void;
}) {
  return (
    <Pressable
      onPress={props.onPress}
      style={({ pressed }) => [styles.bigButton, pressed && { opacity: 0.7 }]}>
      <Ionicons name={props.icon} size={26} color="#fff" />
      <Text style={styles.bigButtonText}>{props.label}</Text>
    </Pressable>
  );
}

const styles = StyleSheet.create({
  pick: {
    flex: 1,
    backgroundColor: '#111',
    paddingHorizontal: PADDING,
  },
  history: { flex: 1, marginVertical: 20 },
  title: { color: '#fff', fontSize: 34, fontWeight: '800' },
  subtitle: { color: '#aaa', fontSize: 16, marginTop: 8, lineHeight: 22 },
  actions: { gap: 14 },
  bigButton: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 14,
    paddingHorizontal: 20,
    paddingVertical: 18,
    borderRadius: 16,
    backgroundColor: '#8a3b12',
  },
  bigButtonText: { color: '#fff', fontSize: 18, fontWeight: '700' },
});
