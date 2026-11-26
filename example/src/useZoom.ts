import { useMemo } from 'react';
import { Gesture } from 'react-native-gesture-handler';
import {
  useAnimatedStyle,
  useSharedValue,
  withDecay,
  withTiming,
} from 'react-native-reanimated';

const MIN_SCALE = 1;
const MAX_SCALE = 8;
const DOUBLE_TAP_SCALE = 2.5;

const clamp = (v: number, lo: number, hi: number) => {
  'worklet';
  return Math.min(Math.max(v, lo), hi);
};

/**
 * Zoom (pinch), desplazamiento (1-2 dedos) y doble toque sobre un lienzo de
 * `width`x`height` que muestra una imagen con `contentFit="contain"`.
 *
 * `transformStyle` se puede aplicar a varias capas a la vez (p. ej. original y
 * procesada en la comparación) para que se muevan juntas. `active` > 0 mientras
 * el usuario está moviendo o haciendo zoom.
 */
export function useZoom(width: number, height: number, aspect: number) {
  const scale = useSharedValue(1);
  const tx = useSharedValue(0);
  const ty = useSharedValue(0);
  const active = useSharedValue(0);

  const gesture = useMemo(() => {
    // Máximo desplazamiento permitido para que la imagen no se salga del lienzo.
    const bounds = (s: number) => {
      'worklet';
      const fitW = Math.min(width, height * aspect);
      const fitH = fitW / aspect;
      return {
        x: Math.max(0, (fitW * s - width) / 2),
        y: Math.max(0, (fitH * s - height) / 2),
      };
    };

    const settle = (vx: number, vy: number) => {
      'worklet';
      const s = clamp(scale.value, MIN_SCALE, MAX_SCALE);
      const scaleChanged = s !== scale.value;
      const b = bounds(s);
      if (scaleChanged) scale.value = withTiming(s);
      const settleAxis = (t: { value: number }, v: number, max: number) => {
        'worklet';
        if (!scaleChanged && Math.abs(t.value) <= max) {
          t.value = withDecay({ velocity: v, clamp: [-max, max] });
        } else {
          t.value = withTiming(clamp(t.value, -max, max));
        }
      };
      settleAxis(tx, vx, b.x);
      settleAxis(ty, vy, b.y);
    };

    const begin = () => {
      'worklet';
      active.value += 1;
    };
    const end = (vx = 0, vy = 0) => {
      'worklet';
      active.value = Math.max(0, active.value - 1);
      if (active.value === 0) settle(vx, vy);
    };

    const pinch = Gesture.Pinch()
      .onStart(begin)
      .onChange((e) => {
        // Zoom centrado en el punto entre los dedos.
        const next = clamp(scale.value * e.scaleChange, MIN_SCALE * 0.6, MAX_SCALE * 1.4);
        const k = next / scale.value;
        const fx = e.focalX - width / 2;
        const fy = e.focalY - height / 2;
        tx.value = fx - (fx - tx.value) * k;
        ty.value = fy - (fy - ty.value) * k;
        scale.value = next;
      })
      .onEnd(() => end());

    const pan = Gesture.Pan()
      .averageTouches(true)
      .maxPointers(2)
      .onStart(begin)
      .onChange((e) => {
        tx.value += e.changeX;
        ty.value += e.changeY;
      })
      .onEnd((e) => end(e.velocityX, e.velocityY));

    const doubleTap = Gesture.Tap()
      .numberOfTaps(2)
      .maxDuration(250)
      .onEnd((e) => {
        if (scale.value > 1.01) {
          scale.value = withTiming(1);
          tx.value = withTiming(0);
          ty.value = withTiming(0);
        } else {
          const b = bounds(DOUBLE_TAP_SCALE);
          const fx = e.x - width / 2;
          const fy = e.y - height / 2;
          scale.value = withTiming(DOUBLE_TAP_SCALE);
          tx.value = withTiming(clamp(fx * (1 - DOUBLE_TAP_SCALE), -b.x, b.x));
          ty.value = withTiming(clamp(fy * (1 - DOUBLE_TAP_SCALE), -b.y, b.y));
        }
      });

    return Gesture.Race(doubleTap, Gesture.Simultaneous(pinch, pan));
  }, [width, height, aspect, scale, tx, ty, active]);

  const transformStyle = useAnimatedStyle(() => ({
    transform: [{ translateX: tx.value }, { translateY: ty.value }, { scale: scale.value }],
  }));

  return { gesture, transformStyle, active };
}
