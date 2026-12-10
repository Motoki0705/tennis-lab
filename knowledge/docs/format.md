# ノード・レジストリ・summaryの保存形式

[研究ライブラリ](../README.md)の実験ノードとタスクごとの判断を保存するための仕様。登録コマンドと記録の流れは [knowledge-control skill](../../.agents/skills/knowledge-control/SKILL.md) を参照する。

## 保存構造

```text
knowledge/
  README.md                         # 閲覧・記録・検証への入口
  docs/                             # 保存仕様と保守のリファレンス
  summary.md                         # タスクごとの現在の判断。詳細の正本は各ノード
  history/summary-2026-11-05.md      # 2026-11-05までのsummary本文の凍結アーカイブ（追記しない）
  registry/                          # タスク・関係の語彙と、標準pipelineのcheckpoint対応表
    tasks.yaml
    relations.yaml
    deployments.yaml
  nodes/
    plcs/.sequence                  # 過去に予約した最大番号（削除後も保持）
    plcs/000001-run-<slug>.md
    blcs/000001-run-<slug>.md
    synthetic_data_generation/...
    <task>/000002-group-<slug>.md
  Papers/
    human/                           # 人間が採録を承認した論文（新規登録の既定）
      paper-YYYY-slug/
        paper.md                     # 書誌・要約・採録理由・読解
    unverified/                      # 人間の明示承認を経ずに登録された既存論文の隔離領域
      paper-2024-gvhmr/
        paper.md
  citation_map/                      # 探索した文献。Papersへの登録とは独立
    papers/cite-<identity digest>.md  # 文献・参考文献ごとの判断（未読の参照先も含む）
    searches/search-<slug>.md         # 探索条件と世代・問題箇所への参照
  reports/                           # 複数ノードにまたがる結果レポート
  research/<slug>/                    # 研究ごとの作業記録
  runs/<run-id>/                     # 小さな再現性bundle・指標・図・削除記録
  run-storage-exceptions.json        # 既存bundleの固定例外（自動追加しない）
  webui/
```

研究の作業記録の書式とひな形は [research-session](../../.agents/skills/research-session/references/records.md) を参照する。

タスクは小文字snake_caseの**拡張可能なトピック**。`plcs` / `blcs` / `court_detection` / `ball_detection` に限定しない。合成データ生成、統合、独立した研究クラスタも追加できる。新しいトピックは[タスク登録簿](#レジストリ)に1件追加してから最初のノードを登録する。ノードは主目的となる1タスクに置き、タスク横断の関係はparents / relations / membersで表す。同じノード・論文を複製しない。issueは分類階層ではなく検索用メタデータ。

## ID・連番・ファイル名

**1 run = 1ノード**。同じ実行の結果は、1つのrunノードにまとめる。

- 不変ID: runは `run-<slug>`、groupは `group-<slug>`。slugは小文字英数字をハイフンで繋ぐ。新規は `run-i<issue>-<短い施策名>-s<seed>` など、差分がわかる名前にする。issueやseedが無い場合は省略し、架空の値を付けない。
- ファイル名: **`<6桁連番>-<id>.md`**。タスク内でrun/group共通の連番を1から付ける。IDと連番は別物で、関係参照は連番やファイル名ではなくIDを使う。
- `sequence` は登録順。新規登録は `.sequence` に記録された予約済み最大値+1、既存の番号は変更・再利用しない。`--force`も番号とタスクを維持する。削除や登録中断で欠番が生じても詰めない。`.sequence` はノード削除後・タスク廃止後もgitに残し、削除・縮小しない。欠落や現存ノードより小さい値は検証エラーにする。
- `date` は実験日（判明している場合のみ）、`recorded_at` は登録日。過去実験の後日登録は末尾に追加し、UIの時系列表示は `date` 優先で並べる。
- 同じcheckout内の同時登録はディレクトリロックで直列化する。独立したworktree/branchはそれぞれ採番するため、マージ時の重複番号はvalidatorがエラーにする。**未マージ側の新規ノードだけ**をマージ先の最大値以降に採番し直し、`.sequence` は両branchの予約済み最大値と新規番号以上に合わせ、リンクとsummaryを更新する。ロックが別branchまで一意性を保証するとは扱わない。

## ノードのfrontmatter

```yaml
---
id: run-i900-geometry-s42
type: run
task: plcs
sequence: 103
recorded_at: '2026-09-20'
title: 幾何特徴を用いた位置推定
issue: 900                         # 整数または整数配列
provider: codex                    # claude / codex / gemini / human / other
date: '2026-09-20'                 # 実験日が不明なら省略
status: done                      # done / failed / running / planned
summary_impact: none               # updated / none（追加・status変更したノードで必須）
config: {model: multiview_axial_base, run.seed: 42}
metrics: {position_error_m: 0.38}   # 実測値のみ。split・単位を本文に記す
repro: {commit: '<sha>', command: '<exact command>'}
artifacts:
  run_dir: knowledge/runs/run-i900-geometry-s42
parents: []                        # baseline / 前提 → このノード
relations: []                      # [{to: run-..., rel: compares, note: 任意の補足}]
papers: [paper-2024-gvhmr]         # 論文ID。本文で関係を説明
tags: []
---
```

`id` / `type` / `task` / `sequence` / `recorded_at` / `title` が必須。titleは空白だけでない文字列。
`session`、`repro.branch` / `remote`、`artifacts.predictions` / `curves` / `log` / `output_dir` / `tb_logdir` は利用可能な根拠を記す。
`parents`, `members`, `tags`, `papers` は空でない文字列の配列（重複不可、配列自体は空でも可）。`relations` は空でない文字列の `to` と `rel`、任意の `note` だけを持つmappingの配列。これらは未使用なら省略できる。

`config`, `metrics`, `repro`, `artifacts` はmapping。文字列キー、JSON互換の値（数値・真偽・文字列・null・配列・入れ子mapping）を使う。NaN/InfinityやYAML固有オブジェクトは不可。未測定は省略・空mapping・null値とし、理由を本文に記す。任意の `issue` は正の整数またはその非空配列。`status` / `provider` は上記の値を使い、未確認なら省略またはnull。`date` / `recorded_at` は実在する `YYYY-MM-DD`（引用推奨）。`date_source` は移行由来の `experiment_date` / `git_added` のみで、前者には `date` が必要。

frontmatterはYAML mappingとして記述し、重複キー・alias/mergeを使わない。設定のコピーが必要なら値を明示する。登録スクリプトの出力は雛形であり、見出しとコメントだけの本文はCIエラーになる。考察の具体的な見出し・順序は強制しない。

- **group**: `type: group`、`id: group-...` とし、`members` に既存run/groupのIDを列挙する。本文は群の結論を書く。
- **parents**: baseline / 前提から子への有向関係。循環不可。groupの `members` 入れ子も循環不可。すべての関係で自己参照は禁止。
- **relations**: 非階層の有向関係。`rel` は[関係の語彙](../registry/relations.yaml)から選び、補足は `note` に書く（`related` はnote必須）。
- **papers**: 関連研究の出典（[採録した論文のID](papers-and-citations.md#papersの仕様)）。引用だけで再現・実証したとはみなさない。背景、実装採用、比較対象、仮説のどれかを本文に説明する。

- **summary_impact**: summary.mdとの照合結果。`updated` はこの変更でsummaryの判断を書き換えたこと、`none` は判断を変えないことを示し、理由は本文に書く。ブランチで追加したノードと `status` を変えたノードに必須（[summaryと履歴](#summaryと履歴)）。

runに `members` は指定しない。groupには1件以上のmemberが必要。関係の種類を増やすときは `registry/relations.yaml` を改訂する。比較関係同士の循環は許可する。

`artifacts.run_dir` を記録した場合は、そのノード自身の `knowledge/runs/<id>/` ディレクトリが必須。通常はrepo相対パスを使う。
ローカルの場所はcheckout相対（メインcheckoutの `.training_queue/` や `.claude/worktrees/` も含む）、それ以外のホーム配下は `~/` で記録し、Drive上の場所はDrive root相対の `drive_record`（Colabの運用記録）・`drive_outputs`（出力ディレクトリ）で記録する。新規ノードのartifactsにホームディレクトリの絶対パスを書くとエラーにする。登録スクリプトはこの形へ変換する。`KNOWLEDGE_DIR` で隔離したライブラリを使う場合はそのライブラリの `runs/<id>` を指す。
run bundleの容量・種別は [run成果物の保存基準](artifacts-and-maintenance.md#run成果物の保存基準)、パスの実在を確認する範囲は [成果物参照の検査](artifacts-and-maintenance.md#成果物参照の検査) を参照する。

## レジストリ

`registry/` の3ファイルは、ノード以外の語彙と対応表の正本。どれも必須で、欠落・不正はエラーにする。ファイル内のパスはライブラリの親ディレクトリ（repo root）からの相対パス。

| ファイル | 内容 | 検査 |
|---|---|---|
| `tasks.yaml` | トピックごとの `status`（`active` / `retired`）、`module`、`note`、`successor`、`since` | `nodes/` の全ディレクトリと論文の `tasks` が登録済みで、`module` が実在する。moduleの無いトピックと廃止したトピックは `note` 必須。廃止したトピックには新しいノードを登録できない |
| `relations.yaml` | `relations[].rel` の語彙と説明。`note_required: true` の関係はnote必須 | 未知の `rel`、`to` / `rel` / `note` 以外のキー |
| `deployments.yaml` | `configs` に挙げたconfigが選ぶcheckpointごとの採用根拠。学習したモデルは `evidence`（ノードID）、外部の公開重みは `source`（重みの出典を記した文書）、任意で `papers` / `since` / `note` | configの `checkpoint` / `*_checkpoint` キーと登録簿が1対1で、値も一致する。根拠ノード・論文・出典文書が実在し、出典文書がファイル名に言及する |

標準pipelineのcheckpointを変えるPRは、`deployments.yaml`・根拠ノード・summary.mdを同時に更新する。[検証の対象とコマンド](artifacts-and-maintenance.md#検証)も参照する。

## summaryと履歴

`summary.md` は自動生成したノード一覧ではなく、タスクごとの**現在の判断**（採用中の構成と根拠、未解決課題、次の実験）だけを書く入口で、20,000文字以内に保つ。判断が変わったら該当節を書き換え、日付つきの記録を追記しない。確定した経緯はgroupノードにまとめる。2026-11-05までの日付順の本文は `history/summary-2026-11-05.md` に凍結した（追記しない）。更新手順は [knowledge-control skill](../../.agents/skills/knowledge-control/SKILL.md#complete-a-knowledge-change) を参照する。

`--check-summary` は、本文の有無と文字数を検査する。相対リンクの検査対象は [検証](artifacts-and-maintenance.md#検証) を参照する。`--base-ref` と併用すると、追加したノードと `status` を変えたノードに `summary_impact` を要求し、`updated` を宣言したのにsummary.mdが変わっていない場合と、`deployments.yaml` が変わったのにsummary.mdが変わっていない場合をエラーにする。この検査は照合したという宣言を求めるだけで、判断の正しさは保証しない。
