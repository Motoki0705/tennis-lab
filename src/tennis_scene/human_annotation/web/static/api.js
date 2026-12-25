// Requests to the local server. Every request names the server the page was loaded from,
// because revisions restart at zero when the server is started again.

// Windows hands each connection on to WSL, and now and then one gets lost there: it stays open, but
// nothing ever comes back. The same request over another connection is answered. So every request is
// sent again until it is answered or refused; the server carries out a repeated change only once.
// A lost connection looks like a server that waits for a busy disk, which therefore gets more time.
const ANSWER_MS = 2000, LONGEST_MS = 16000;
export async function insist(path, options = {}) {
  for (let limit = ANSWER_MS; ; limit = Math.min(2 * limit, LONGEST_MS)) {
    const late = new AbortController(), timer = setTimeout(() => late.abort(), limit);
    try {
      return await fetch(path, {...options, signal: options.signal ? AbortSignal.any([options.signal, late.signal]) : late.signal});
    } catch (error) { if (!late.signal.aborted || options.signal?.aborted) throw error; } finally { clearTimeout(timer); }
  }
}

export class Api {
  constructor(onLost) { this.onLost = onLost; this.session = null; }
  async request(path, body, session = this.session) {
    const headers = session ? {'X-Annotation-Session': session} : {};
    let response;
    try {
      response = await insist(`api/${path}`, body === undefined ? {headers} : {
        method: 'POST', body: JSON.stringify(body),
        headers: {...headers, 'Content-Type': 'application/json', 'X-Annotation-Request': crypto.randomUUID()},
      });
    } catch {
      this.onLost();
      throw new Error('サーバーにつながらないため、操作できませんでした。');
    }
    if (response.ok) return response;
    const {detail} = await response.json().catch(() => ({detail: response.statusText}));
    throw Object.assign(new Error(typeof detail === 'string' ? detail : JSON.stringify(detail)), {status: response.status});
  }
  async json(path, body) { return (await this.request(path, body)).json(); }
  // The latest state from whichever server answers now.
  async project() {
    const project = await (await this.request('project', undefined, null)).json();
    this.session = project.session;
    return project;
  }
}
