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
| [lead-session skill](skills/lead-session/SKILL.md) | Issueを担当するリードの進め方（目的の確認、委任、統合、人間への説明、統合版のレビューとマージ） | CLIの仕様と設計判断は [ops/lead](ops/lead/README.md) |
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
| [ops/lib/agent_exec.sh](ops/lib/agent_exec.sh) | Claude / Codexを read-only または write で headless 起動・同一session継続・状態確認・停止する共通ランナー。既定値・選択値・実効値と終了理由をrun dirへ記録し、`task_success` は判定しない。`--profile` で job 別の固定値を選ぶ。契約は [ops/lib/README.md](ops/lib/README.md) |
| [ops/lib/agents.conf](ops/lib/agents.conf) | 自動運用で使う model・effort（Codexは service_tier も）の固定値。呼び出し環境のCLI設定で黙って変わらないよう、全自動運用がここを参照する。job 別のプロファイル（例: 正式レビューのreviewerを選ぶ `REVIEW_AGENT` と reviewerごとの `REVIEW_<AGENT>_*`）もここに置く |
| [ops/lib/opsproc.py](ops/lib/opsproc.py) | ops job 共通のサブプロセス実行。agent はプロセスグループごと起動・停止し、子孫プロセスを残さない |
| [ops/ops_control/](ops/ops_control/README.md) | `spin ops` の対象表と実処理。運用unitの状態・導入・対象ごとのON/OFF・単発実行・ログを扱う |
| [ops/install_units.sh](ops/install_units.sh) | `spin ops install` が使うunit導入処理。`ops/*/systemd/` を `~/.config/systemd/user` へリンクしdaemon-reloadする。有効化は `spin ops on <target>` |
| [ops/native/](ops/native/README.md) | 独立 Launcher・Supervisor の世代契約、ビルドと手動復旧 |
| [ops/cleanup/](ops/cleanup/README.md) | worktreeを持たないmerge済みbranchの自動削除と、期限前のcleanなworktreeの手動削除・候補一覧 |
| [ops/storage_tier/](ops/storage_tier/README.md) | D:作業実体とE:正本ミラーの配置規約、SHA-256照合・手動取得・atimeによる単位削除と日次user timer |
| [ops/d_capacity/](ops/d_capacity/README.md) | 物理D:の空き監視、queue・agentの新規起動判定、Windows通知 |
| [ops/worktree_cleanup/](ops/worktree_cleanup/README.md) | `.claude/worktrees/` の登録worktreeを作成から336時間で強制削除し、管理jobの停止と状態を照合する |
| [ops/issues/](ops/issues/README.md) | Issueの起票・ラベルと、既存Issueの読み取り・補足用の書式 |
| [ops/issue_supplement/](ops/issue_supplement/README.md) | 作成直後の対象IssueにGeminiで背景を補足するworkflow。不変条件・独立した意味検査・照合付きの書き込みを行う |
| [ops/lead/](ops/lead/README.md) | リードのCLI（`tl lead`）。担当の開始と引継ぎ、名簿、ワーカー、統合版のレビューとマージ条件 |
| [ops/board/](ops/board/README.md) | 担当セッションに結び付く名前・名簿・投稿と状態・呼び鈴を管理する掲示板。リードは `tl lead board` から使う |
| [ops/herdr_labels/](ops/herdr_labels/README.md) | 担当をHerdrの表示へ同期する。リードは `tl lead display` から使い、会話からの設定・修復は [担当表示](skills/lead-session/references/display.md) に従う |

利用枠の不足などで自動運用が失敗したときは、黙ってskipせず記録する。

## GitHub運用ルール（初版）

- **issue起票**: AIは、作業中に見つけたバグ・負債・派生課題を自由に起票してよい。作業中の起票には `ai-proposed` を付けない。ラベルの軸・付与主体は [Issueの規約](ops/issues/README.md#ラベル) に従う。
- **長時間コマンド** は [委任と結果の受け渡し](skills/lead-session/references/delegation.md#長い処理と-gpu) に従う。
- **close**: 実装issueは、PRのmerge（`Closes #`）で自動closeする。研究issueの終了とcloseは [research-session](skills/research-session/SKILL.md) を参照する。
- **merge** は [リードの公開手順](skills/lead-session/references/publish.md) に従う。ローカルで検証し、GitHub Actions の CI は手動実行する。

## 研究ループ（概要）

人間が研究issueを指定する。担当は本文に合意した条件の範囲で、仮説・実験・評価を反復する。
実験は研究ごとのMarkdownに記録し、判断が確定した知見をknowledgeのノードにする。
担当開始から研究終了までの手順は [research-session](skills/research-session/SKILL.md) を参照する。

## このファイルの改訂

- ルールは仮説である。合わなくなったら改訂する。
- `AGENTS.md` と `.agents/**` を含む変更も通常のレビュー・merge条件で扱う。
- [読書ライブラリ登録](skills/knowledge-control/references/reading-publication.md#限定マージ例外)の限定例外を参照する。保存実装・検査・workflowを変えるコードPRは通常条件で扱う。
- 規則を追加する前に、既存の規則を消せないかを先に検討する。
