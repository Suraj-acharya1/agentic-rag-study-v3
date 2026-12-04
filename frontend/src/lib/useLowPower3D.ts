"use client";

import { useEffect, useState } from "react";

/**
 * Automatically detects whether to fall back to low-power 2D/reduced-motion visuals
 * based on user preference, OS prefers-reduced-motion, or constrained CPU cores.
 */
export function useLowPower3D(manualOverride?: boolean): boolean {
  const [autoLowPower, setAutoLowPower] = useState(false);

  useEffect(() => {
    if (typeof window === "undefined") return;

    const motionQuery = window.matchMedia("(prefers-reduced-motion: reduce)");
    const compute = () => {
      const reducedMotion = motionQuery.matches;
      const cores =
        typeof navigator !== "undefined" &&
        typeof navigator.hardwareConcurrency === "number"
          ? navigator.hardwareConcurrency
          : 4;
      setAutoLowPower(reducedMotion || cores <= 2);
    };

    compute();
    if (typeof motionQuery.addEventListener === "function") {
      motionQuery.addEventListener("change", compute);
      return () => motionQuery.removeEventListener("change", compute);
    }
    return undefined;
  }, []);

  return Boolean(manualOverride) || autoLowPower;
}
