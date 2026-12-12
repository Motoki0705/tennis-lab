/** Color themes; dark is the default when nothing is stored and the system has no preference. */
export type Theme = "dark" | "light";

export const THEME_STORAGE_KEY = "knowledge-library-theme";

/**
 * Inline script for <head>: applies the stored theme, else the system
 * preference, before the first paint so the page never flashes the other
 * theme. Storage can be unavailable (private mode); the system preference
 * then decides.
 */
export const THEME_BOOTSTRAP = `(function(){var t;try{t=localStorage.getItem(${JSON.stringify(
  THEME_STORAGE_KEY,
)})}catch(e){}if(t!=="light"&&t!=="dark")t=matchMedia("(prefers-color-scheme: light)").matches?"light":"dark";document.documentElement.dataset.theme=t})();`;
