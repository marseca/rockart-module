import { useEffect, useState } from 'react';
import { LayoutChangeEvent, StyleSheet, View } from 'react-native';
import { Gesture, GestureDetector } from 'react-native-gesture-handler';
import Animated, { runOnJS, useAnimatedStyle, useSharedValue } from 'react-native-reanimated';

const THUMB = 24;

/**
 * Deslizador horizontal. `value` es el valor confirmado; `onChange` se llama
 * mientras se arrastra y `onCommit` al soltar (o al tocar un punto de la pista).
 */
export default function ScaleSlider(props: {
  value: number;
  min: number;
  max: number;
  step: number;
  color: string;
  onChange: (v: number) => void;
  onCommit: (v: number) => void;
}) {
  const { value, min, max, step, onChange, onCommit } = props;
  const [width, setWidth] = useState(0);
  const pos = useSharedValue(0);

  useEffect(() => {
    if (width > 0) pos.value = ((value - min) / (max - min)) * width;
  }, [width, value, min, max, pos]);

  const toValue = (x: number) => {
    'worklet';
    const r = Math.min(Math.max(x / width, 0), 1);
    const v = Math.round((min + r * (max - min)) / step) * step;
    return Math.min(Math.max(v, min), max);
  };

  const gesture = Gesture.Pan()
    .minDistance(0)
    .hitSlop({ vertical: 14 })
    .onBegin((e) => {
      pos.value = Math.min(Math.max(e.x, 0), width);
      runOnJS(onChange)(toValue(pos.value));
    })
    .onChange((e) => {
      pos.value = Math.min(Math.max(e.x, 0), width);
      runOnJS(onChange)(toValue(pos.value));
    })
    .onFinalize(() => {
      const v = toValue(pos.value);
      pos.value = ((v - min) / (max - min)) * width;
      runOnJS(onCommit)(v);
    });

  const fillStyle = useAnimatedStyle(() => ({ width: pos.value }));
  const thumbStyle = useAnimatedStyle(() => ({
    transform: [{ translateX: pos.value - THUMB / 2 }],
  }));

  return (
    <GestureDetector gesture={gesture}>
      <View
        style={styles.container}
        onLayout={(e: LayoutChangeEvent) => setWidth(e.nativeEvent.layout.width)}>
        <View style={styles.track} />
        <Animated.View style={[styles.fill, { backgroundColor: props.color }, fillStyle]} />
        <Animated.View style={[styles.thumb, thumbStyle]} />
      </View>
    </GestureDetector>
  );
}

const styles = StyleSheet.create({
  container: { height: THUMB, justifyContent: 'center' },
  track: {
    position: 'absolute',
    left: 0,
    right: 0,
    height: 4,
    borderRadius: 2,
    backgroundColor: 'rgba(255,255,255,0.2)',
  },
  fill: { position: 'absolute', left: 0, height: 4, borderRadius: 2 },
  thumb: {
    position: 'absolute',
    left: 0,
    width: THUMB,
    height: THUMB,
    borderRadius: THUMB / 2,
    backgroundColor: '#fff',
    elevation: 3,
    shadowColor: '#000',
    shadowOpacity: 0.3,
    shadowRadius: 3,
    shadowOffset: { width: 0, height: 1 },
  },
});
