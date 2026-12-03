# #3165 の具体指示: research-session skill と研究記録の仕組み

担当は子issue #3165。合意の正本は親 #3147 本文の「全体方針・合意事項 > 仕様の認識合わせ（2026-12-02）」で、受入条件は #3165 の Acceptance checklist にある。両方を最初に読むこと。ここでは、合意を実装に落とすときの設計意図と判断基準を補う。

## 設計の中心: 記録を読み手ごとの用途に合わせる

ユーザーが最重要としたのは「仮説や実験結果の記録を、誰がどう読み、どう使うか」である。skillの記録設計（下記 `records.md`）は、次の表を出発点に書くこと。表自体もskillに載せる。

| 読み手 | いつ読むか | 何に使うか | 読む形 |
|---|---|---|---|
| 親AI本人 | 毎ループ | 次の仮説を選ぶ、同じ失敗を繰り返さない | `state.md`・`ledger.md`・未決の仮説だけ。全実験の詳細は必要なときだけ開く（コンテキストを肥大させない） |
| 後任の親AI | 中断・交代のあと | 研究を再開する | `state.md`（実行中のworker/job、次の一手、予算の消費）と研究issue本文の固定条件 |
| 実験ワーカー | 委任されたとき | 実装・評価 | 固定条件、今回の仮説と変更、関係する失敗だけを親が具体指示に書く |
| 外部知識ワーカー | 開始時・停滞時・成果確定時 | 新しい仮説の提案 | 固定条件と、実験記録の「観測」節と失敗事例だけ。親の「解釈」節と `hypotheses.md` の親の見立ては渡さない |
| 人間 | 成果が出たとき・終了時（途中はdraft PRで任意に閲覧） | 採否の把握、停止 | 研究issueコメントの要約と最終報告 |
| 将来の研究 | 別のセッション | 既に試したことを調べる | 昇格したknowledgeのrun/groupノードと `summary.md`。groupノードから研究ディレクトリへリンクする |

実験記録 `experiments/E###.md` は、**観測（事実: 実測値・ログ・目視の観察）**と**解釈（親の考察・判定理由）**を別の見出しに分ける。外部知識ワーカーへのbriefは観測節だけを機械的に抜き出せる形にする（見出し名を固定する）。この分離が「親の結論を無批判に引き継がせない」という要件を記録の形で担保する。

## skill の構成

`.agents/skills/research-session/` を新設する。`parent-session` と同じく、SKILL.md は場面→参照先の短い表にし、詳細は references に置く。名前・見出しは既存規約に合わせてよい。

- **研究issueの固定条件**: 目的、主指標と副指標（悪化させてはいけないもの）、baseline とその根拠、評価方法（探索用 val と最終 test の分離、seed数、評価コマンド）、変更してよい範囲と変更禁止のパス（評価コード・GT・データ版）、予算（GPU時間・期間・並列数の目安）、停止条件。停止条件の提案指針は `research-loop/references/theme.md` から移す。固定は parent-session の `agree --spec` で保存し、変更は人間と再合意する。
- **研究ループの行動規範**: 親 #3147 本文の「研究ループの行動規範」1〜6と最小ワークフローの図を手順にする。開始時の現状確認・baseline固定・初期文献調査、仮説の定義（仮説・変更・期待する改善・評価方法）、委任、結果に応じた深化・別手法・棄却・組合せの選択、停滞の目安（改善が止まる、類似仮説の反復、失敗原因が不明）、成果が出たときの独立した再現検証、正式レビューでの取り込み、終了（目標達成・予算到達・人間の停止・収束）を書く。専用の探索アルゴリズムやスケジューラーは作らず、親の判断に委ねる。
- **記録**（`references/records.md` 相当）: 上の表、`knowledge/research/<slug>[local path]` の各ファイル（`state.md` 上書き、`ledger.md` 追記、`hypotheses.md`、`experiments/E###.md`）の書式とひな形、ID（実験 `E###`、仮説 `H###` など）、draft PRの運用（専用branch、push の頻度、成果の確定時と終了時に記録専用PRとしてmerge）、knowledgeノードへの昇格基準（採用した成果・明確な棄却・終了時のまとめだけ。`summary_impact` の照合は knowledge-control に従う）。
  - 不採用の実験コードは残さない。代わりに実験記録へ、基準commit、変更したファイル・関数・設定値、要点となる差分の短い抜粋など、作り直せる粒度で変更内容を書く。採用した成果は正式PRで残す。
  - GPU時間・token は取得できた範囲で書き、取得できない値を捏造しない（training queue のjob記録、共通ランナーの記録など既存の出典を示す）。
- **実験ワーカーへの委任**: 既存の `tl parent ... run-worker` で研究issue自身（`--child <研究issue>`）に `--worker` 名を変えて起動する。GPUは training-queue を通す。評価コード・GT・変更禁止パスに触れていないことを、親が差分で確かめる手順を書く。並列化は必要な場合に限る。
- **外部知識ワーカー**: Claude Opus を `agent_exec.sh` で読み取り専用で起動する。モデル・effort の固定値は `agents.conf` の扱いに従い、必要なら job profile を足す。briefの構成（目的・固定条件・観測・失敗事例。親の解釈と仮説は渡さない）、依頼する出力（論文・OSSに基づく仮説候補、具体的な実験案、期待効果、既存の失敗との違い、出典）、取り込み方（出典付きで `hypotheses.md` に入れ、採否は親が決める）を書く。文献調査の観点と `lit_search.py` は `research-loop/references/literature.md` から移す。調査そのものを目的化しない。
- **人間への連絡**: 再現検証を通った成果が出たときと終了時だけ、研究issueへのコメントと掲示板で知らせる。通知の手段は parent-session の記録と終了（`.agents/skills/parent-session/references/finish.md`）と掲示板の既存手段から選び、新しい仕組みは作らない。取り込みは親が正式レビュー→mergeまで進め、既定モデルの切替・許可範囲外の変更など既存の人間承認要件だけ承認を待つ。
- **再開**: 中断後は `state.md`・`ledger.md`・研究issue・parent の `status` から続ける手順。
- 主張チェックリスト（`evidence-checklist.md`）と `LICENSE.ARIS.txt` を移す。

## research-loop の置き換え

- `.agents/skills/research-loop/` を削除する。`lit_search.py` を新skillの `scripts/` に移し、`kg_literature.py`・`kg_openalex.py` の `sys.path` を新しい場所に直す。既存テスト `tests/e2e/skills/test_research_loop.py` は新skill用に改め、`scripts/ci_metrics/` のテスト一覧も揃える。
- `05_research_cycle.md` を削除し、`04_research_theme.md` を研究issue（`issue:parent`・`research`）用に作り直す。固定条件の各項目を節として持たせ、親issueの必須節（`.agents/ops/issues/README.md`）も満たすこと。`03_research.md` のコメント、`.github/issue-labeler.yml`、`tests/e2e/agents_ops/test_issue_format.py`、`tests/integration/github/test_automation_config.py` を揃える。
- `.agents/README.md` の「研究ループ（概要）」節と自動運用表以外の参照、`.agents/ops/issues/README.md` の研究ループの行と参照、`LICENSES.md`・`LICENSES.ja.md`・`LICENSES.zh-CN.md` のARIS由来の行を更新する。`parent-session` の SKILL.md の場面表に、研究型の担当は research-session を読むという入口を1行足す（通常モードの手順は変えない）。
- `AGENTS.md` の「ワーカーはSolで起動する」に、research-session の外部知識ワーカーに限って Claude Opus を使う例外を足す。
- 凍結した履歴（`knowledge/history/`、`.agents/logs/`、`docs/history-rewrite/`）は書き換えない。

## knowledge 側

- `.agents/ops/lib/knowledge_ci.py` の `RECORD_DIRECTORIES` に `knowledge/research/` を加える。`.github/workflows/` の path filter や `kg_validate.py` の検査範囲に同種の一覧があれば揃える。`kg_validate.py` が研究ディレクトリを含むライブラリで通ること、研究ディレクトリ内の相対リンクを reports と同等に検査するかどうかは、既存の検査方針に合わせて決め、理由をPRに書く。黙って検査から外すのではなく、扱いを明示する。
- `knowledge/docs/format.md` の保存構造と `knowledge/README.md` に研究ディレクトリを1か所だけ載せ、詳細はskillへリンクする（二重管理しない）。
- テスト: 研究ディレクトリだけの差分が records-only と判定されること、範囲外の差分と混在すると通常CIになること、研究ディレクトリのfixtureを含むライブラリで `kg_validate.py` が通ること。

## 外部知識ワーカーの起動確認

skillに書いた起動コマンドを、そのまま1回実行して確かめる。briefは短い一般的な題材（例: 「テニスボールの2D検出で、時系列入力が単フレームより効く条件を、論文を挙げて3件以内で」）でよく、repoのファイルは変更させない。終了状態、使われたmodel・effort（共通ランナーの記録から）、出力の要点をPR本文に書く。起動できない場合は理由を調べ、手順を直すか、親へ判断を返す。

## 進め方と報告

- 最初の構成を最小にする。新しいCLI・DB・探索アルゴリズムは作らない。ひな形は Markdown ファイルで足りる。
- PRは日本語で書き、`Closes #3165` と `Refs #3147` を入れる。PR本文に、合意の各項目と skill の該当箇所の対応表、受入条件ごとの証拠、実行したテストと結果、未確認事項を書く。
- 共通指示どおり、ローカル検証と pre-commit を通してから ready PR を作り、PR番号・完全なHEAD・検証結果を報告して `state: "done"` を返す。
- 合意と実装の都合が食い違う、または合意に無い判断が必要になったら、独立した部分を進めつつ最終メッセージで親に返す。
