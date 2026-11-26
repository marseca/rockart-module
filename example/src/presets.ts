/** Modo de procesado del módulo nativo. */
export type Mode = "yxx" | "lxx" | "crgb" | "rgb";

/** Pestañas del panel de filtros. */
export type Tab = "yxx" | "lxx" | "others";

export type Filter = {
	name: string;
	mode: Mode;
	/** YXX: [Y, U, V]. LXX: [L, A, B] (el nativo los expande a [L, L, A, B]). CRGB/RGB: []. */
	factors: number[];
	/** Texto corto bajo el nombre del filtro. */
	hint: string;
};

const yxx = (name: string, factors: [number, number, number]): Filter => ({
	name,
	mode: "yxx",
	factors,
	hint: factors.join(" · "),
});
const lxx = (name: string, factors: [number, number, number]): Filter => ({
	name,
	mode: "lxx",
	factors,
	hint: factors.join(" · "),
});

export const TABS: { key: Tab; label: string }[] = [
	{ key: "yxx", label: "YXX" },
	{ key: "lxx", label: "LXX" },
	{ key: "others", label: "Otros" },
];

export const FILTERS: Record<Tab, Filter[]> = {
	yxx: [
		yxx("YUV", [0.7, 1, 1]),
		yxx("YYE", [2, 2, 1]),
		yxx("YRD", [2, 1, 0.4]),
		yxx("YDS", [1, 0.5, 1]),
		yxx("YWE", [1.5, 1.6, 0.2]),
		yxx("YRE", [8, 1, 0.4]),
		yxx("YBK", [1.5, 0.2, 1.6]),
		yxx("YBL", [1.5, 0.4, 2.0]),
		yxx("YBR", [1, 0.8, 0.4]),
		yxx("YBG", [2, 1, 1.7]),
	],
	lxx: [
		lxx("LAB", [0.5, 1, 1]),
		lxx("LYE", [0.2, 1, 2]),
		lxx("LRD", [0.5, 0.8, 1.2]),
		lxx("LDS", [0.5, 0.9, 0.5]),
		lxx("LWE", [0.5, 1.0, 1.4]),
		lxx("LRE", [0.5, 0.5, 1]),
		lxx("LBK", [0.5, 1.1, 0.6]),
		lxx("LBL", [0.5, 1.2, 1]),
	],
	others: [
		{ name: "CRGB", mode: "crgb", factors: [], hint: "falso color" },
		{ name: "RGB", mode: "rgb", factors: [], hint: "natural" },
	],
};

/** Escala "s" de DStretch (deslizador del panel): por defecto 15, rango 5..50. */
export const SCALE = { min: 2.5, max: 50, step: 0.5, initial: 2.5 };

export const filterKey = (filter: Filter, scale: number) =>
	`${filter.name}@${scale}`;
