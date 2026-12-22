import { useEffect, useState } from "react";

// The public demo runs on a free server with a small share of one CPU, which also
// sleeps when idle. Explain a long wait instead of leaving the user guessing.
export const SLOW_AFTER_MS = 8_000;

/** Renders nothing at first; after SLOW_AFTER_MS explains why the wait is long. */
export function SlowNotice() {
  const [slow, setSlow] = useState(false);
  useEffect(() => {
    const timer = setTimeout(() => setSlow(true), SLOW_AFTER_MS);
    return () => clearTimeout(timer);
  }, []);
  if (!slow) return null;
  return (
    <span className="mt-1 block">
      The free demo server is slow: an answer can take 10–30 seconds, and up to a minute longer if
      the server was asleep.
    </span>
  );
}
