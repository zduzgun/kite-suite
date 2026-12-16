/**
 * Monotonic revision guard preventing stale async responses from overwriting newer UI/viewer state.
 * @returns {{ next: () => number, invalidate: () => number, current: () => number, isCurrent: (rev: number) => boolean }}
 */
export function createRevisionGuard() {
  let revision = 0;
  return {
    next() {
      revision += 1;
      return revision;
    },
    invalidate() {
      revision += 1;
      return revision;
    },
    current() {
      return revision;
    },
    isCurrent(rev) {
      return rev === revision;
    },
  };
}
