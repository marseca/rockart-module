declare class RockenhancerModule {
    processPreview(inputUriOrPath: string, targetWidth: number, jpegQuality: number, mode: "yxx" | "lxx" | "crgb" | "rgb", 
    /** yxx: [Y, U, V]; lxx: [L, A, B] o [L1, L2, A, B]; crgb/rgb: ignorados ([]). */
    factors: number[], 
    /** Factor de estiramiento de la PCA (por defecto 1.0). */
    scale?: number): Promise<string>;
}
declare const _default: RockenhancerModule;
export default _default;
//# sourceMappingURL=RockenhancerModule.d.ts.map