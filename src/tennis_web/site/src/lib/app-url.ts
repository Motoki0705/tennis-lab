/**
 * The address of the Tennis Web app that the top-right link opens.
 *
 * It is read once at build time and written verbatim into the public static
 * HTML, so only one form is accepted:
 *
 *   http(s)://host[:port][/path]
 *
 * The scheme is lowercase http or https, the host a DNS name, an IPv4 address or
 * a bracketed IPv6 address, the port optional, the path optional. A user name or
 * password, a query or a fragment (where tokens travel), whitespace, a backslash
 * or a missing separator ("http:/localhost:3000") is refused rather than
 * corrected. Errors name the variable and the accepted form only; the value may
 * hold secrets and is never echoed.
 */
export const APP_URL_ENV = "NEXT_PUBLIC_TENNIS_WEB_APP_URL";
const ACCEPTED = "http(s)://host[:port][/path] with no user name, password, query or fragment, e.g. http://localhost:3000";

const HOST = String.raw`(?:[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?)*|\[[0-9A-Fa-f:.]+\])`;
const PATH_CHAR = String.raw`[A-Za-z0-9\-._~!$&'()*+,;=:@/]|%[0-9A-Fa-f]{2}`;
const ACCEPTED_FORM = new RegExp(String.raw`^https?://${HOST}(?::\d{1,5})?(?:/(?:${PATH_CHAR})*)?$`);

function refuse(reason: string): never {
  throw new Error(`${APP_URL_ENV} ${reason}; it must be ${ACCEPTED}.`);
}

export function parseAppUrl(raw: string | undefined): string {
  if (raw === undefined || raw.trim() === "") {
    throw new Error(`${APP_URL_ENV} is not set; it must be ${ACCEPTED}. Copy .env.example to .env.local or export it.`);
  }
  let url: URL;
  try {
    url = new URL(raw);
  } catch {
    refuse("is not a URL");
  }
  if (url.protocol !== "https:" && url.protocol !== "http:") refuse("must use http or https");
  if (url.username !== "" || url.password !== "") refuse("must not contain a user name or password");
  if (url.search !== "" || url.hash !== "" || /[?#]/.test(raw)) refuse("must not have a query or fragment");
  // The parser would quietly repair a missing slash, a backslash or stray whitespace; refuse instead.
  if (!ACCEPTED_FORM.test(raw)) refuse("is not written in the accepted form");
  return raw;
}
