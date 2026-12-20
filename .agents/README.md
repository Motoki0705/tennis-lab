# AI運用の正本

Claude・Codexなど、このrepoで働くAIエージェントの運用ルールの正本。入口は [AGENTS.md](../AGENTS.md)。どのツールも同じ規則で動き、ツール固有のファイルには差分だけを置く。

設計原則・GitHub運用ルール・研究ループは、#1053 本文から移した（#1056）。今後はこのファイルを改訂し、#1053 本文は更新しない。

## 設計原則

1. **固めすぎない**: ルールは仮説として置く。運用データ（事故・手戻り・放置）をもとに定期的に改訂する。AIの制御（このファイル、skill、自動運用）自体も、プロジェクトと一緒に最適化する対象である。
2. **正本は1つ**: Claude と Codex は対等。`AGENTS.md` と `.agents/` を共通の正本とする。ツール固有のファイル（`CLAUDE.md`, `.github/copilot-instructions.md`, `.github/agents/`）には差分だけを書く。
3. **既定コンテキストは小さく**: 常に読み込むのは、汎用で頻繁に使うskillだけにする。大きなskill群（例: ARIS）は既定のskill置き場に置かず、必要なときに明示的に読み込む。
4. **破壊的変更は積極的に**: 後方互換は保たず、旧経路は同じPRで削除する。変更パスによる追加承認は不要。マージ条件は [GitHub運用ルール](#github運用ルール初版) を参照。

## 読む順序

1. [AGENTS.md](../AGENTS.md): プロジェクト概要と開発ルール（全セッション）
2. このファイル: 運用の原則と、情報の置き場所
3. 作業対象ディレクトリの `README.md`（大きなディレクトリには必ずある）

## ファイル地図（情報の住み分け）

同じ事柄は1か所にだけ書く。書く前に、下の表で置き場所を決める。

| 置き場所 | 書くもの | 書かないもの |
|---|---|---|
| [AGENTS.md](../AGENTS.md) | プロジェクト概要、全作業に効く開発ルール | 手順の詳細、観察、実験結果 |
| `.agents/README.md`（このファイル） | AI運用の原則、置き場所の地図、GitHub運用、研究ループの概要 | 各自動運用の実装詳細 |
| [.agents/skills/](skills/) | 繰り返し使う作業手順（`SKILL.md` + scripts） | 一度きりの経緯 |
| [.agents/ops/](#自動運用) | 自動運用（systemd --user timer、headless agent）と共通の決定的ツール | 対話作業の手順 |
| [knowledge/](../knowledge/README.md) | 実験結果・考察（1 run = 1ノード）、読書ライブラリの論文カード・メモ・関係 | 運用ルール |
| 各ディレクトリの `README.md` | モジュールの仕様・使い方・設計判断 | 横断的な運用ルール |
| GitHub issue / PR | 作業の目的・進捗・決定の経緯 | 恒久的な規則（決まったらここか AGENTS.md へ移す） |
| 各ツールのローカルmemory（Claude auto-memory など） | ユーザー個人の環境、そのツールの使い方に閉じた好み | プロジェクトの知見、ユーザーの判断 |

ツール固有のファイル:

- `CLAUDE.md`: `@AGENTS.md` を読み込むだけにする。`.claude/skills` は `.agents/skills` へのsymlink。
- `.codex/`: Codexの設定と参考資料。
- `.github/copilot-instructions.md`, `.github/agents/`: Copilot固有の承認フローだけを書く。

## 自動運用

自動運用は、kamimura ユーザーの systemd --user timer で動かす（self-hosted runner は隔離されているため使わない）。timer の有効化は、PRのmerge後に人間が行う。

| パス | 内容 |
|---|---|
| [研究用実行](ops/lib/README.md) | 文献調査、コーパス、動画評価の読み取り専用プロファイルと、runner疎通・引用読解のagy設定 |
| [ops/lib/opsproc.py](ops/lib/opsproc.py) | ops job 共通のサブプロセス実行。agent はプロセスグループごと起動・停止し、子孫プロセスを残さない |
| [ops/ops_control/](ops/ops_control/README.md) | `spin ops` の対象表と実処理。運用unitの状態・導入・対象ごとのON/OFF・単発実行・ログを扱う |
| [ops/install_units.sh](ops/install_units.sh) | `spin ops install` が使うunit導入処理。`ops/*/systemd/` を `~/.config/systemd/user` へリンクしdaemon-reloadする。有効化は `spin ops on <target>` |
| [ops/native/](ops/native/README.md) | 独立 Launcher・Supervisor の世代契約、ビルドと手動復旧 |
| [ops/runtime/](ops/runtime/README.md) | `tl` の入口登録（`entries.json`）と、Launcher 経由でない起動を拒否する Python 運用 runtime |
| [ops/git_sync/](ops/git_sync/README.md) | メインcheckoutの `main` を30分ごとに `origin/main` へfast-forwardするuser timer |
| [ops/cleanup/](ops/cleanup/README.md) | worktreeを持たないmerge済みbranchの自動削除と、期限前のcleanなworktreeの手動削除・候補一覧 |
| [ops/storage_tier/](ops/storage_tier/README.md) | D:作業実体とE:正本ミラーの配置規約、SHA-256照合・手動取得・atimeによる単位削除と日次user timer |
| [ops/d_capacity/](ops/d_capacity/README.md) | 物理D:の空き監視、queue・agentの新規起動判定、Windows通知 |
| [ops/worktree_cleanup/](ops/worktree_cleanup/README.md) | `.claude/worktrees/` の担当中の作業を保護し、対象worktreeを作成から336時間で期限削除する |
| [ops/issues/](ops/issues/README.md) | Issueの起票・ラベルと、既存Issueの読み取り |

利用枠の不足などで自動運用が失敗したときは、黙ってskipせず記録する。

## 担当の切替

新規の担当・連絡・委任・正式レビュー・引継ぎは `agent-workflows` の `lead guide` に従う。共通スキルは `~/.codex/skills/lead-session` と `~/.claude/skills/lead-session` に導入する。テニス側の `tl` は研究・ストレージなどの運用に使う。

- 初回は管理者から共通基盤の配布版（検証済み `agent-workflows-b1379e1.tar.gz`）を入手し、リポジトリ外に展開する。同梱の `agent-workflows/README.md` 冒頭に従って導入し、`lead --project <このリポジトリのルート> enable` で有効化する。新規環境に旧世代の設定は不要。
- 登録前に `lead list` で重複を確認する。移行前から続く担当は固定済みの旧世代と元の記録・連絡経路で完了させる。再登録や名簿・掲示板の変換は行わない。旧世代を解放する前に担当と実行中のジョブが残っていないことを確認する。
- 共通ワーカーは登録先のworktreeで動く。[期限掃除](ops/worktree_cleanup/README.md)は登録中のパスを除外する。引継ぎなどで登録が空く間も作業を残す場合は、事前に `git worktree lock --reason agent-workflows <path>` で保護し、引継ぎ後にそのロックを解除する。

### 旧世代の担当と新規の研究処理を並行する場合

1. 旧案件が残るホストでは、切替前に `tl-runtime status` の健全な旧世代を `tl-runtime pin <ID>` で保持する。導入先の `agent-workflows/README.md`「移行と検証」に従い、`~/.config/agent-workflows/legacy-state` に旧状態ルートの絶対パス、`legacy-generation` に同じ世代 ID を設定する。このファイル単独では世代回収を防げない。[旧版の期限掃除](ops/worktree_cleanup/README.md)を移行中は保留し、解除前にサービスの起動先が保護対応版であることを確認する。旧掲示板・記録公開の有効な unit は、削除予定のチェックアウト内ファイルへのリンクを同一内容の固定世代の定義に差し替え、ユーザーの systemd で読み直す。
2. 旧案件はその世代で完走させる。新規の研究処理には変更を取り込んだ信頼できる作業場所のルートで `tl --dev "$PWD" research-run --help` と `tl --dev "$PWD" local-jobs --help` が通ることを確認し、起動と状態確認には同じ作業場所の `--dev` を使う。研究ランナーの停止には `research-run stop` を使い、ローカルジョブは[対象のサービスを照合する](ops/lib/README.md#ローカルジョブ)。研究用スクリプトは上記ファイルがある間、自身のチェックアウトを選ぶ。明示的な世代内の子は起動元を維持する。
3. 未完了・引継ぎ待ち・未回収の担当、ジョブ、公開待ちがなくなったら、廃止した unit を停止・無効化し、移行用リンクを解除する。`tl-runtime pin --clear` と `tl-runtime update --recheck` を実行し、`tl-runtime status` で新世代と健全性を確認してから移行用の両ファイルを退避する。通常の両入口と `lead list --all` を照合する。切替に失敗したら旧 ID を再固定し、名簿やジョブの再作成はしない。

## GitHub運用ルール（初版）

- **issue起票**: AIは、作業中に見つけたバグ・負債・派生課題を自由に起票してよい。作業中の起票には `ai-proposed` を付けない。ラベルの軸・付与主体は [Issueの規約](ops/issues/README.md#ラベル) に従う。
- **close**: 実装issueは、PRのmerge（`Closes #`）で自動closeする。研究issueの終了とcloseは [research-session](skills/research-session/SKILL.md) を参照する。
- PR本文に担当Issueと検証コマンド、結果、未確認の範囲を書く。途中のPRは `Refs #番号` で参照する。IssueやPRに `needs-human` がある場合は人間の判断を待つ。
- **merge** は共通の `lead review`・`lead gate`・`lead merge` に従う。テストの実行範囲とタイミングは[CI とローカル実行](../tests/README.md#ci-とローカル実行)に従う。

## 研究ループ（概要）

人間が研究issueを指定する。担当は本文に合意した条件の範囲で、仮説・実験・評価を反復する。
実験は研究ごとのMarkdownに記録し、判断が確定した知見をknowledgeのノードにする。
担当開始から研究終了までの手順は [research-session](skills/research-session/SKILL.md) を参照する。

## このファイルの改訂

- ルールは仮説である。合わなくなったら改訂する。
- `AGENTS.md` と `.agents/**` を含む変更も通常のレビュー・merge条件で扱う。
- [読書ライブラリ登録](skills/knowledge-control/references/reading-publication.md#限定マージ例外)の限定例外を参照する。保存実装・検査・workflowを変えるコードPRは通常条件で扱う。
- 規則を追加する前に、既存の規則を消せないかを先に検討する。
