import { useEffect, useState } from "react";

import { formatSeconds } from "../utils/format";

/** Time since this component appeared. */
export function Elapsed() {
  const [seconds, setSeconds] = useState(0);

  useEffect(() => {
    const start = Date.now();
    const timer = setInterval(() => setSeconds((Date.now() - start) / 1000), 1000);
    return () => clearInterval(timer);
  }, []);

  return <span role="timer">{formatSeconds(seconds)}</span>;
}
