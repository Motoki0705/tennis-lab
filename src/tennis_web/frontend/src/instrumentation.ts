import { assertAuthModeMatchesBuild, assertRuntimeMatchesBuild } from "@/lib/data/source-kind";

/**
 * Refuse to start a server whose data source is unset, unknown or differs
 * from the build. Prerendered pages would otherwise be served without ever
 * reaching the data functions that check the source.
 */
export function register() {
  try {
    const source = assertRuntimeMatchesBuild(process.env.TENNIS_WEB_DATA_SOURCE, process.env.TENNIS_WEB_BUILD_DATA_SOURCE);
    assertAuthModeMatchesBuild(process.env.TENNIS_WEB_AUTH_MODE, process.env.TENNIS_WEB_BUILD_AUTH_MODE, source);
  } catch (error) {
    console.error(error instanceof Error ? error.message : error);
    if (process.env.NEXT_RUNTIME === "nodejs") process.exit(1);
    throw error;
  }
}
