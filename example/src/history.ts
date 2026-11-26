import { Directory, File, Paths } from 'expo-file-system';

/** Imagen del histórico. `uri` se reconstruye al cargar (no se persiste). */
export type HistoryItem = {
  id: string;
  fileName: string;
  aspect: number;
  addedAt: number;
  uri: string;
};

type StoredItem = Omit<HistoryItem, 'uri'>;

const MAX_ITEMS = 60;

// Las URI del selector/cámara viven en caché y el sistema puede borrarlas, así que
// guardamos una copia en `documents/history/`. En el índice solo va el nombre de
// fichero: en iOS la ruta absoluta del contenedor cambia al actualizar la app.
const dir = () => new Directory(Paths.document, 'history');
const indexFile = () => new File(dir(), 'index.json');

function ensureDir() {
  const d = dir();
  if (!d.exists) d.create({ intermediates: true, idempotent: true });
}

function readIndex(): StoredItem[] {
  try {
    const f = indexFile();
    if (!f.exists) return [];
    const parsed = JSON.parse(f.textSync());
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function writeIndex(items: StoredItem[]) {
  ensureDir();
  indexFile().write(JSON.stringify(items));
}

function withUri(item: StoredItem): HistoryItem {
  return { ...item, uri: new File(dir(), item.fileName).uri };
}

/** Histórico, más reciente primero. Descarta entradas cuyo fichero ya no existe. */
export function loadHistory(): HistoryItem[] {
  const items = readIndex();
  const alive = items.filter((it) => new File(dir(), it.fileName).exists);
  if (alive.length !== items.length) writeIndex(alive);
  return alive.map(withUri);
}

/** Copia la imagen al histórico y la devuelve con su URI persistente. */
export function addToHistory(sourceUri: string, aspect: number): HistoryItem {
  ensureDir();
  const id = `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
  const source = new File(sourceUri);
  const ext = source.extension || '.jpg';
  const fileName = `${id}${ext}`;
  source.copy(new File(dir(), fileName));

  const item: StoredItem = { id, fileName, aspect, addedAt: Date.now() };
  const items = [item, ...readIndex()];
  for (const old of items.slice(MAX_ITEMS)) deleteFile(old.fileName);
  writeIndex(items.slice(0, MAX_ITEMS));
  return withUri(item);
}

export function removeFromHistory(id: string): HistoryItem[] {
  const items = readIndex();
  const target = items.find((it) => it.id === id);
  if (target) deleteFile(target.fileName);
  writeIndex(items.filter((it) => it.id !== id));
  return loadHistory();
}

function deleteFile(fileName: string) {
  try {
    const f = new File(dir(), fileName);
    if (f.exists) f.delete();
  } catch {
    // Si no se puede borrar, solo queda un fichero huérfano: no es crítico.
  }
}
