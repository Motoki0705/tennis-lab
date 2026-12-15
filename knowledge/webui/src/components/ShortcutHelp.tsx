"use client";

import { useEffect, useRef } from "react";
import { Icon } from "./Icon";

const SHORTCUTS: [string[], string][] = [
  [["/"], "検索欄へ移動"],
  [["1", "–", "6"], "表示を切り替える（実験一覧・知識グラフ・Papers・引用探索・研究サマリー・実験比較）"],
  [["j"], "次の記録・論文を開く"],
  [["k"], "前の記録・論文を開く"],
  [["Esc"], "詳細を閉じる"],
  [["?"], "このヘルプを開く・閉じる"],
];

/** Keyboard shortcuts as a modal dialog; Escape or the close button returns focus. */
export function ShortcutHelp({ open, onClose }: { open: boolean; onClose: () => void }) {
  const dialog = useRef<HTMLDialogElement>(null);
  useEffect(() => {
    const el = dialog.current;
    if (!el) return;
    if (open && !el.open) el.showModal();
    if (!open && el.open) el.close();
  }, [open]);
  return (
    <dialog
      ref={dialog}
      className="dialog"
      aria-labelledby="shortcut-title"
      onClose={onClose}
      onClick={(event) => {
        // A click on the backdrop (the dialog element itself) closes it.
        if (event.target === dialog.current) onClose();
      }}
    >
      <div className="dialog-body">
        <div className="dialog-head">
          <h2 id="shortcut-title">
            <Icon name="keyboard" />
            キーボードショートカット
          </h2>
          <button type="button" className="btn btn--ghost btn--icon" aria-label="閉じる" onClick={onClose}>
            <Icon name="close" />
          </button>
        </div>
        <table className="shortcut-table">
          <tbody>
            {SHORTCUTS.map(([keys, label]) => (
              <tr key={label}>
                <th scope="row">
                  {keys.map((key) => (key === "–" ? <span key={key}> – </span> : <kbd key={key}>{key}</kbd>))}
                </th>
                <td>{label}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="muted">入力欄で文字を入力している間は、ショートカットは働きません。</p>
      </div>
    </dialog>
  );
}
