// Local, per-frame findings. No annotation or server writes.
const $ = (id) => document.getElementById(id);
const verdicts = ["問題なし", "位置ずれ", "誤検出", "見落とし", "判定保留"];

export class Marks {
  constructor(visit) {
    this.visit = visit;
    this.buttons = verdicts.map((label, i) => {
      const button = document.createElement("button");
      button.textContent = label;
      button.title = String(i + 1) + "  " + label;
      button.onclick = () => {
        this.save(this.verdict === label ? "" : label);
      };
      $("verdicts").append(button);
      return button;
    });
    $("mark-note").oninput = () => this.save(this.verdict);
    $("marks-open").onclick = () => this.open();
    $("marks-close").onclick = () => $("marks").close();
    $("marks-filter").replaceChildren(
      new Option("すべての記録", ""),
      ...verdicts.map((label) => new Option(label, label)),
      new Option("メモのみ", "memo"),
    );
    $("marks-filter").onchange = () => this.list();
    $("export-marks").onclick = () => {
      const data = JSON.stringify(this.filtered(), null, 2);
      const url = URL.createObjectURL(new Blob([data], { type: "application/json" }));
      const a = document.createElement("a");
      a.href = url;
      a.download = "ball-review-" + this.digest.slice(0, 12) + ".json";
      a.click();
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    };
    this.clear();
  }
  clear() {
    this.current = null;
    $("marks-open").disabled = true;
    $("mark-panel").hidden = true;
  }
  bind(scene, review) {
    this.digest = review.digest;
    this.prefix = "ball-inspection:v1:" + this.digest + ":" + scene.id.split("::")[0] + ":";
    this.scene = scene;
    this.split = review.split;
    $("marks-open").disabled = false;
  }
  display(item) {
    const key = this.prefix + this.scene.id + ":" + item.index;
    if (key === this.current?.key) return;
    this.current = { key, item };
    $("mark-panel").hidden = false;
    $("mark-note").value = "";
    this.select("");
    try {
      const record = JSON.parse(localStorage.getItem(key));
      this.select(record?.verdict || "");
      $("mark-note").value = record?.note || "";
      $("save-status").textContent = record ? "このブラウザに保存済み" : "このブラウザだけに自動保存";
    } catch (e) {
      this.error(e);
    }
  }
  select(label) {
    this.verdict = label;
    this.buttons.forEach((b, i) => b.setAttribute("aria-pressed", String(verdicts[i] === label)));
  }
  error(e) {
    $("save-status").textContent = "記録を読み書きできません。 " + e.message;
  }
  save(verdict) {
    if (!this.current) return;
    const { key, item } = this.current;
    const note = $("mark-note").value;
    try {
      if (note || verdict) {
        localStorage.setItem(
          key,
          JSON.stringify({
            digest: this.digest,
            scene: this.scene.id,
            frame: item.index,
            frames: this.scene.frames,
            split: this.split,
            kinds: item.review.point_kinds,
            supervision: item.review.supervision,
            verdict,
            note,
            saved: new Date().toISOString(),
          }),
        );
      } else localStorage.removeItem(key);
      this.select(verdict);
      $("save-status").textContent = note || verdict ? "このブラウザに保存済み" : "記録なし";
    } catch (e) {
      this.error(e);
    }
  }
  open() {
    try {
      this.records = Object.keys(localStorage)
        .filter((k) => k.startsWith(this.prefix))
        .map((k) => JSON.parse(localStorage.getItem(k)))
        .sort((a, b) => b.saved.localeCompare(a.saved));
      $("marks-filter").value = "";
      this.list();
      $("marks").showModal();
    } catch (e) {
      this.error(e);
    }
  }
  filtered() {
    const value = $("marks-filter").value;
    return this.records.filter((r) => !value || (r.verdict || "memo") === value);
  }
  list() {
    const rows = this.filtered();
    $("marks-title").textContent = "点検記録　" + rows.length + " 件";
    $("export-marks").disabled = !rows.length;
    $("marks-list").textContent = rows.length ? "" : "この条件の記録はありません。";
    for (const r of rows) {
      const button = document.createElement("button");
      button.textContent = [r.verdict || "メモ", "f " + r.frame, r.scene, r.note]
        .filter(Boolean)
        .join("　");
      button.onclick = () => {
        $("marks").close();
        this.visit(
          { id: r.scene, label: r.scene.split("::")[1], frames: r.frames, digest: r.digest },
          r.frame,
        );
      };
      $("marks-list").append(button);
    }
  }
}
