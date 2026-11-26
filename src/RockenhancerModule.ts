import { requireNativeModule } from "expo";

// import { RockenhancerModuleEvents } from "./Rockenhancer.types"

declare class RockenhancerModule {
	processPreview(
		inputUriOrPath: string,
		targetWidth: number,
		jpegQuality: number,
		mode: "yxx" | "lxx" | "crgb" | "rgb",
		/** yxx: [Y, U, V]; lxx: [L, A, B] o [L1, L2, A, B]; crgb/rgb: ignorados ([]). */
		factors: number[],
		/** Escala "s" de DStretch (por defecto 15; habitual 5..50). Cada componente principal se estira a una desviación típica absoluta proporcional a s. */
		scale?: number,
	): Promise<string>;
}

// This call loads the native module object from the JSI.
export default requireNativeModule<RockenhancerModule>("Rockenhancer");
