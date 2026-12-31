// Songs, dances and learned steps live in this browser's IndexedDB. Nothing is uploaded.
export type Table = 'songs' | 'dances' | 'steps';

let open: Promise<IDBDatabase> | undefined;

function database() {
  open ??= new Promise((resolve, reject) => {
    const request = indexedDB.open('choreographer', 1);
    request.onupgradeneeded = () => { for (const name of ['songs', 'dances', 'steps']) request.result.createObjectStore(name); };
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => { open = undefined; reject(new Error('This browser is blocking storage. Leave private mode or allow site data.')); };
  });
  return open;
}

async function run<T>(table: Table, mode: IDBTransactionMode, work: (store: IDBObjectStore) => IDBRequest<T>): Promise<T> {
  const change = (await database()).transaction(table, mode);
  return new Promise((resolve, reject) => {
    const request = work(change.objectStore(table));
    change.oncomplete = () => resolve(request.result);
    change.onabort = change.onerror = () => reject(new Error(change.error?.name === 'QuotaExceededError'
      ? 'This browser has no space left for the song. Delete an old song and try again.' : 'Could not use this browser’s storage.'));
  });
}

export const read = <T>(table: Table, key: string) => run<T | undefined>(table, 'readonly', s => s.get(key));
export const readAll = <T>(table: Table) => run<T[]>(table, 'readonly', s => s.getAll());
export const write = (table: Table, key: string, value: unknown) => run(table, 'readwrite', s => s.put(value, key));
export const remove = (table: Table, key: string) => run(table, 'readwrite', s => s.delete(key));
export const clear = (table: Table) => run(table, 'readwrite', s => s.clear());
