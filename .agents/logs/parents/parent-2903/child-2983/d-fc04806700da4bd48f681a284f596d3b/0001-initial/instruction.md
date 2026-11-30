# 担当: #2983 初回移行で見つかった旧コードの検出と一斉通知の不具合を直す

## 前提として読むもの

- 親issue #2903 の本文と、実装計画のコメント: https://github.com/Motoki0705/tennis-lab/issues/2903#issuecomment-7257738991
- 担当の子issue #2983 の本文。対象・対象外・受入条件はそこにある。
- C5（PR #2950、merge f4fe92dca）の `.agents/ops/native/README.md#初回移行` と、`.agents/ops/ops_control/README.md#旧コードの検出`。

`gh issue view` と `gh api repos/Motoki0705/tennis-lab/issues/comments/<id>` で読める。

## 全体の前提

- 静かなフォールバックを作らない。不正な状態は、理由コード付きで明示的に失敗させる。
- 旧経路は同じPRで削除する。
- YAGNI を守る。必要以上の汎用化をしない。

## 実ホストで観察したこと（2026-11-30、担当親が初回移行を行ったとき）

**`tl ops legacy`**: メイン checkout を更新して unit を入れ直した後に実行すると、終了1（`legacy_found`）になった。内訳は次のとおり。
- `processes` 2件:
  - `parent.worker_monitor`。他の親の worker の監視で、専用の checkout から動いていた。
  - メイン checkout の `herdr_labels.agy_tui`。
- `sessions` 10件: すべてメイン checkout の Claude Code で、`reason: "started_before_settings"` だった。
- `stale_worktrees` 288件: ほとんどは使われていない古い `.claude/worktrees/*` だった。
- `unreadable_processes` 6件。

`sessions` の10件は、実際には新しい hook を使っていた。
- 2つの session（担当親と、親 #2742 の session）で確かめた。settings が `tl board-claude-hook` に変わった後、UserPromptSubmit の hook の出力が、新しい世代の文面（`tl parent board inbox --unread`）に変わった。
- つまり Claude Code は、session の途中でも settings の hook を読み直している。SessionStart の hook の扱いは確かめていない。

**掲示板の `--to all`**: `tl parent board post --to all ...` が、`board: parent registry changed during recipient lookup; retry` で5回続けて失敗した。同じ内容は、名前を指定した `--to A --to B --to C` では成功した。
- 原因: `board/messages.py` の `_create` が、宛先の決定の前後で `registry(env)` の全体を `!=` で比べている。他の親の操作で registry は頻繁に更新される。

## このターンの作業

1. 上の2つの不具合を、#2983 の受入条件を満たすように直す。
   - **`tl ops legacy`**:
     - Claude Code の hook の読み直しの挙動を、根拠を持って扱う。根拠は公式の文書か、手元で再現できる観察とする。分からない部分は、推測で判定を決めず、警告として出す。
     - 失敗にするのは、旧コードを実際に動かしうるものだけにする。
     - 使われていない古い worktree は、警告の一覧として分ける。
     - 出力の形を変える場合は、README と試験も合わせる。
   - **`--to all`**: 宛先の決定に関わる値だけを比べる。宛先が実際に変わったときは、拒否か再判定にする。宛先を黙って変えない。
   - **文書**: 初回移行の手順11の文言を、新しい判定に合わせる。
2. 試験を書く。
   - 偽のプロセス・session・worktree で、失敗と警告の境界を確かめる。
   - registry を並行して書き換えても `--to all` が通ることと、宛先が変わった場合の挙動を確かめる。
3. 関係する試験、`tests/e2e/agents_ops` の該当するファイル、文書の試験、pre-commit を通す。commit・push して、ready PR を作る。
   - PR 本文は日本語で、`Closes #2983` を書く。
   - 受入条件ごとに証拠を書く。
   - 末尾は「🤖 Generated with [Claude Code](https://claude.com/claude-code)」にする。

## 守ること

- ホストの `[local path]`・`[local path]`・systemd・メイン checkout は変えない。
- 共有 `.venv` を `uv sync` しない。
- 実ホストの `tl ops legacy` は、読取専用なので実行してよい。結果を PR の証拠にしてよい。
- 親CLIは `tl parent ...` で使う。ホストは C5 の世代で動いている。
- C6（#2933、PR #2951）が registry の Store を Rust に置き換えている。`parent/state.py`・`runtime/state_contract.py`・registry の lock には触れない。
- Rust の toolchain は `[local path]` にある（PATH には無い）。

## 返すもの

PR 番号、完全な HEAD、直した内容、試験の結果、実ホストでの `tl ops legacy` の実行結果（新しい判定のもの）、残る制約。PR CI の完了は待たずに `state: "done"` を返す。
