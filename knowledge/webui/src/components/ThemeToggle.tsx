"use client";

import { useEffect, useState } from "react";
import { THEME_STORAGE_KEY, type Theme } from "@/lib/theme";
import { Icon } from "./Icon";

function currentTheme(): Theme {
  return document.documentElement.dataset.theme === "light" ? "light" : "dark";
}

/** Switches between the dark and light themes and remembers the choice in this browser. */
export function ThemeToggle() {
  const [theme, setTheme] = useState<Theme | null>(null);
  useEffect(() => setTheme(currentTheme()), []);
  function toggle() {
    const next: Theme = currentTheme() === "dark" ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try {
      localStorage.setItem(THEME_STORAGE_KEY, next);
    } catch {
      // Storage can be disabled; the theme still applies to this page.
    }
    setTheme(next);
  }
  const label = theme === "light" ? "ダークテーマに切り替える" : "ライトテーマに切り替える";
  return (
    <button type="button" className="btn btn--ghost btn--icon" onClick={toggle} aria-label={label} title={label}>
      <Icon name={theme === "light" ? "moon" : "sun"} />
    </button>
  );
}
