import "server-only";

import { parseAuthMode, parseDataSourceKind } from "./source-kind";

export function dataSourceKind() {
  return parseDataSourceKind(process.env.TENNIS_WEB_DATA_SOURCE);
}

export function authRequired() {
  return parseAuthMode(process.env.TENNIS_WEB_AUTH_MODE, dataSourceKind()) === "required";
}
