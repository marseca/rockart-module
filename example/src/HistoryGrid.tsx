import { FlatList, Pressable, StyleSheet, Text, useWindowDimensions, View } from 'react-native';
import { Image } from 'expo-image';

import type { HistoryItem } from './history';

const COLUMNS = 3;
const GAP = 6;

export default function HistoryGrid(props: {
  items: HistoryItem[];
  horizontalPadding: number;
  onOpen: (item: HistoryItem) => void;
  onLongPress: (item: HistoryItem) => void;
}) {
  const { width } = useWindowDimensions();
  const size = (width - props.horizontalPadding * 2 - GAP * (COLUMNS - 1)) / COLUMNS;

  return (
    <FlatList
      data={props.items}
      keyExtractor={(it) => it.id}
      numColumns={COLUMNS}
      columnWrapperStyle={{ gap: GAP }}
      contentContainerStyle={{ gap: GAP, paddingBottom: 12 }}
      ListHeaderComponent={
        props.items.length > 0 ? <Text style={styles.header}>Recientes</Text> : undefined
      }
      ListEmptyComponent={
        <View style={styles.empty}>
          <Text style={styles.emptyText}>
            Aquí aparecerán las imágenes que cargues.
          </Text>
        </View>
      }
      renderItem={({ item }) => (
        <Pressable
          onPress={() => props.onOpen(item)}
          onLongPress={() => props.onLongPress(item)}
          style={({ pressed }) => [{ width: size, height: size }, pressed && { opacity: 0.7 }]}>
          <Image
            source={{ uri: item.uri }}
            style={styles.thumb}
            contentFit="cover"
            recyclingKey={item.id}
            transition={120}
          />
        </Pressable>
      )}
    />
  );
}

const styles = StyleSheet.create({
  header: { color: '#aaa', fontSize: 14, fontWeight: '700', marginBottom: 4, textTransform: 'uppercase' },
  thumb: { flex: 1, borderRadius: 8, backgroundColor: '#222' },
  empty: { paddingVertical: 32, alignItems: 'center' },
  emptyText: { color: '#666', fontSize: 15, textAlign: 'center' },
});
