// Requests to the local server. Every request names the server the page was loaded from,
// because revisions restart at zero when the server is started again.
export class Api {
  constructor(onLost) { this.onLost = onLost; this.session = null; }
  async request(path, body, session = this.session) {
    const headers = session ? {'X-Annotation-Session': session} : {};
    let response;
    try {
      response = await fetch(`api/${path}`, body === undefined ? {headers} : {
        method: 'POST', headers: {...headers, 'Content-Type': 'application/json'}, body: JSON.stringify(body),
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
