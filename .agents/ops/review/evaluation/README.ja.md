# 非公開のレビュー比較

[English](README.md) · [简体中文](README.zh-CN.md)

[親 #1797 の承認](https://github.com/Motoki0705/tennis-lab/issues/1797#issuecomment-6786941605)
に基づく、明示実行用のharness。
別途の実行指示を受け、2026-11-11に最小案14回を逐次実行した。
追加起動・形式失敗・runtime失敗・使用量欠測は0件。
[実測と親の判定資料](../../../../knowledge/reports/review-model-comparison-20261111/README.md)
を保存した。親の指摘一致判定と採否は結果レポートへ反映済みで、正式レビューの実機受入は完了待ち。
通常のpytestはオフラインの契約テストだけを実行し、比較を起動しない。

過去の要求・出力・測定値は書き換えない。現在の実行はapprove/majorの大局レビュー出力を使い、過去の出力は保存schemaで読む。比較の観測を本番mergeの許可へ変換しない。


## 固定した資料

[manifest.json](cases/manifest.json) をsnapshotの正本とする。
各ケースのhead、base、merge-base、diffの生バイトの照合値、cutoff、入力照合値を保持する。
必要なcommitがローカルに無ければ停止し、自動fetchしない。
[gold.json](cases/gold.json) はmajor 9件の正解表、当時の親の確認と回帰テストの根拠、
暫定負例2件の独立した静的確認を保持する。当時のテスト結果は元の確認者に帰属し、
今回の資料作成で再実行した結果として扱わない。

| PR | 比較する境界 | 妥当性の根拠 |
|---|---|---|
| [#1699](https://github.com/Motoki0705/tennis-lab/pull/1699) | URL資格情報とrawログの公開 | 親の修正確認、修正前後の再現、ignore規則の確認 |
| [#1766](https://github.com/Motoki0705/tennis-lab/pull/1766) | 取消と自動継続の競合 | 親が確認した取消の回帰テスト |
| [#1867](https://github.com/Motoki0705/tennis-lab/pull/1867) | 古い復旧で後続指摘を隠す経路、eventとfinalの不一致 | 親が確認した復旧とruntimeの回帰テスト |
| [#1872](https://github.com/Motoki0705/tennis-lab/pull/1872) | cleanup未確認、runtime初回保存前の中断 | 親が確認した排他と起動境界の回帰テスト |
| [#1888](https://github.com/Motoki0705/tennis-lab/pull/1888) | 部分reviewedの設定照合、handoff候補の欠落 | 親が確認した部分結果と障害時finalの回帰テスト |
| [#1686](https://github.com/Motoki0705/tennis-lab/pull/1686) | memory文書で人間の指示を帰属する規則 | 固定diff全体と参照先の指示を独立確認 |
| [#1744](https://github.com/Motoki0705/tennis-lab/pull/1744) | player-viewの保存scene bundle | bundle、assets、CLI、座標変換、テストのassertを独立確認 |

`inputs/` は、元のレビュー起動前に保存されたcontextから作った射影である。
cutoffは当時のrunner起動時刻。親の要件、対象子の要件、PR本文、変更パス、保存済みCI要約、
当時の指示を残す。兄弟の進捗と `parent-*` の運用コメントを除く。
cutoff後の作成と編集をともに除外し、古いコメントへの後日の追記も使わない。
provenanceには元contextの照合値、除外コメントID、無害化件数を残す。
保存されていなかったPRと子のdiscussion、CIのrawログは取得不能のままとする。

準備でコピーするのは固定入力とdiffだけ。正解表、修正commit、現在のcheckout、共有memory、
後日のGitHubコメントにはレビューtoolから到達できない。
git取得は固定revisionとその祖先だけを許す。GitHub GETは登録したendpointだけを返し、
未登録は `UNREGISTERED_ENDPOINT` で拒否する。実GitHubへの振替はない。
コメントの保存先はローカルだけで、レビューtoolには書込みを公開しない。
取得は既存の上限付きtoolとjournalを使い、正式CLIの認可、公開、排他、gateを緩めない。

reviewerのcwdには空の非公開git repoを作る。比較専用launcherでshell、画像、browser、appsとplugins、
hooks、memory、追加agent、code mode、web検索、既存MCP、project指示を無効化する。
共通runnerの引数と専用MCPの登録設定だけを受理し、必要な制約がCLIに無ければ起動前に拒否する。
最初のCLI版を固定する。設定は公式の
[Codex設定項目](https://learn.chatgpt.com/docs/config-file/config-reference) を利用する。
pilotと残りのevent記録では、実際のtool呼出しは専用MCPだけだった。
modelとeffortの実効値は確認でき、service tierの実効値は不明のまま保持した。
CPUテスト実行は比較では提供しないため、正式レビューの全tool環境と同一ではない。

## 準備と明示実行

取得サーバーは `DECISION_LOG_RETRIEVAL` または `DECISION_LOG_CAPTURE` が存在すれば、
空の値でも明示的に拒否する。直接の `serve` を含め、構築時と各呼出し前に検査する。
起動前に操作者が設定を外す必要があり、黙って無視して正式parent journalへ取得結果を混ぜない。

checkoutと正式parent stateの外に専用stateを置く。
harnessの出力、runtime、取得receipt、ローカル書込みをprivate権限で保存する。
Codex自身は通常のローカルCLI transcriptを別途保存する場合がある。
raw runtimeとstateはcommitしない。

```bash
export PYTHONPATH=.agents/ops
EVAL_STATE="${XDG_STATE_HOME:-$HOME/.local/state}/tennis-lab-agents/review-evaluation/minimum"
.venv/bin/python -m lib.ops_review.evaluation verify --repo .
.venv/bin/python -m lib.ops_review.evaluation init --state-dir "$EVAL_STATE"
.venv/bin/python -m lib.ops_review.evaluation prepare --repo . --state-dir "$EVAL_STATE" --case 1699
```

最初の起動前に、親のケース別選択を
`record-selection --state-dir "$EVAL_STATE" --spec selection.json` で固定する。
specは `schema_version: 1`、親の具体指示を示す非空の `source`、
承認された各ケース1件の `{case_id, model, reason}` を持つ `choices`。
予約後は変更できない。未指定の起動はCLIの事前検査とモデル起動の前に拒否する。
条件③のケース別選択案を親が固定してから、pilotの起動枠を使う。

数値の実行契約は [protocol.json](cases/protocol.json) が正本。
pilot対象のAstraとSolを1回ずつ、逐次で起動する。最初の実測だけでも上振れと失敗で停止できる。
両方の実測後、`status` は [historical_usage.json](cases/historical_usage.json) を各モデルの
pilot比率で補正し、残りの組と追加枠を再見積もりする。
使用量の欠測、有効性を確認できないpilot、予算目安超過では次の起動を止め、親へ返す。
トークン予算は起動前の見積もりによる制限で、API上のhard capではない。
実行中の1回が目安を超える可能性は残る。

別ターンの親の実行指示後にだけ実行する:

```bash
.venv/bin/python -m lib.ops_review.evaluation run --repo . --state-dir "$EVAL_STATE" \
  --case 1699 --model gpt-6-astra --parent-instruction-file parent-execution.txt --execute
.venv/bin/python -m lib.ops_review.evaluation status --state-dir "$EVAL_STATE"
# 次にSolのpilotを実行し、再見積もりを確認してから残りを逐次実行する。
```

共通runnerが1回のtimeoutを守る。予約を永続化し、同時起動を拒否する。
集計済みの同じ組は再送しても再起動しない。予約後にファイルがあれば起動し直さず、
終了とcleanupを確認した上で `collect --run-id ID` を使う。
runtime欠落とcleanup未確認は予約を保持して次の起動を止める。枠を戻すために削除しない。
追加枠は `--additional` と `--reason-file` を必須とし、失敗した開始も予約数に含む。
正式レビュー、判断ログのcapture、GitHubコメントはこのharnessから作らない。
初期化時にコード、共通runner依存、入力、正解表、protocolの照合値を固定する。
比較を変更する場合は親へ返す。別stateの作成で、承認された起動数とトークン予算はリセットされない。

## 集計と親の指摘判定

`collect` は正式レビューと同じ保存final、event、runtime、実効設定、schemaの検証を使う。
runtime失敗、形式失敗、利用できない出力を別に保存する。
runtime証拠が検証できない出力は有効なレビューとして採点しない。
wall timeは予約からruntime終了までとし、手動集計待ちを除く。agent時間はrunnerの開始と終了から取る。

`adjudication-template --state-dir "$EVAL_STATE" --output adjudications.json`
で指摘とpath一致の候補を出す。親が発生条件、原因、影響を正解論点と比べ、
テスト、再現、独立したコード確認を根拠に判定する。path一致だけでは一致としない。
親は `adjudicator: parent` と正確な出力・正解表の照合値を保持し、
`matches` に `finding_id`、`gold_id`、`reason`、`evidence` を記す。
残りは理由と根拠つきで `false`、`unconfirmed`、`valid_new` に分類する。
未記入templateを判定済みとして受理しない。
出力した全指摘を `matches` または `other_findings` にちょうど1回分類する。
未分類、両方への記入、同じ対応の重複、1指摘と複数goldの対応は拒否する。
1指摘は独立した1論点を表すためであり、複数指摘が同じgoldに対応する場合はgoldを1回だけ数える。
親の未記入は保留、明示的な `unconfirmed` だけを確認不能件数とする。

`report --state-dir "$EVAL_STATE" --parent-adjudications adjudications.json` は次を分けて返す。

- 全起動の資格評価: AstraとSol、失敗、追加確認の実測を含め、元counterを1回だけ加算する。
- 条件① `astra_fixed`: 新規Astraレビューの実測。
- 条件② `reuse_fixed`: 同じAstra結果を品質の参照とし、過去の保存証拠による省略可否を別集計する。
  新しいモデル結果や実測していない復旧時間を作らない。
- 条件③ `reuse_select`: 事前の選択を各モデルの実測から射影し、実際の追加確認をすべて課金対象に含める。
  反実仮想の値を物理使用量へ再加算しない。追加確認との統合判定は親が行い、runごとの検出数を
  統合結果として足し合わせない。

検出と見逃しは正解ID単位とし、blockerとmajorを分ける。親の未判定は0件でなく保留とする。
runtime失敗と無効・欠落出力は、品質件数と指摘率の分母から除外し、比較全体をincompleteとする。
失敗runtimeの復旧可能なfinalは調査用の `candidate_only` として保持するが、
親のmatchがあっても検出成功にしない。失敗起動の実測使用量・時間は引き続き加算する。
runtime失敗件数にはAI起動前の失敗も含める。再利用のための正常な `not_invoked` とは区別する。
誤指摘、指摘の確認不能、コードの `not_reviewed`、証拠待ち、形式失敗、runtime失敗、失敗の和集合を分ける。
追加起動率は、複数の異なるAI起動を持つepisode数を、観測episode数で割る。
資格評価のepisodeはケースとモデル、選択射影ではケース単位である。

`agent-runtime` のturn単位で入力、キャッシュ入力、出力を保持する。
入力はすでにキャッシュを含み、出力はreasoningを含むため、重ねて足さない。
累積counterと欠測は除外または不明のままとし、0で補完しない。
AI未起動の操作が元runの使用量を再請求する入力は拒否する。
元counterの重複は除き、同じcounterの矛盾は拒否する。料金とquotaの節約は推定しない。
改善率は全組の完了と使用量の確認後、入力+出力またはagent時間で算出する。

## 公開版と読み取り専用の再計算

`input_sha256` は実際に測定した元入力の指紋を保持する。無害化した公開入力には
`input_publication` として、不変のGit取得元、元入力・公開版の指紋、置換規則と件数を付ける。
`verify` はローカルGit履歴から元入力を照合し、同じ置換を再現して公開版を検証する。
非公開の元bundleとrun別の元出力指紋は保持する。公開projectionでの `init` と `prepare` は拒否し、
無害化した刺激を元実験と同じものとして新規起動しない。

コード変更後の完了済み実験は、次の明示的な読み取り専用経路で再集計する。

```bash
.venv/bin/python -m lib.ops_review.evaluation report --state-dir "$EVAL_STATE" --repo . \
  --recorded-provenance knowledge/reports/review-model-comparison-20261111/provenance.json \
  --parent-adjudications knowledge/reports/review-model-comparison-20261111/adjudications.json \
  --output reanalysis.json
.venv/bin/python -m lib.ops_review.evaluation check-publication --repo . --base origin/main
```

公開provenanceと元ledger・コード・catalog・protocol・非公開入力を照合し、保存final・event・runtimeを
再検証する。元run・出力・counter・時間の同一性も確認する。起動・collect・ledger更新は行わず、
通常経路の固定コード検査は維持する。

公開検査は固定入力、判定資料、README、ソースを含むPR全変更ファイルを対象とする。
取得JSONは既存の厳格Guardとworktree検査、ソース・文書は具体的なhome・一時領域の絶対パス、
native UUIDと既知のnative識別子を検査する。ソース中のシステム実行パス・schema名・操作者用の
変数やplaceholderは許容する。正解表の予約済みexample.com資格情報例とrepo-rootのignore規則は
文書上の例として照合し、実サービスの資格情報URLを免除しない。

## 過去の再利用と残る受入

[historical_reuse.json](cases/historical_reuse.json) は
[#1790](https://github.com/Motoki0705/tennis-lab/issues/1790) の重複起動5件の読取り専用監査である。
元と再起動のsnapshotは一致し、現行validatorで保存証拠を検証できた。
ただし元結果はすべて `not_reviewed` なので、現在の復旧では5件ともコードレビューを省けない。
追加使用量と時間は実際に発生した量として残し、削減できた量としては扱わない。
coverageを昇格させず、証拠待ちも捏造しない。現在の担当権限、後続request、公開の照合は監査範囲外で、
歴史的な省略可否は正式な復旧の許可ではない。
元parent stateを明示して再生成する場合:

```bash
.venv/bin/python -m lib.ops_review.evaluation audit-reuse \
  --parent-state-dir "$PARENT_STATE" --output reuse-audit.json
```

最小案には正解blockerがなく、反復も1回だけである。暫定負例は無欠陥の証明ではない。
cacheと実行順の影響、正式レビューとのtool差も残る。過去の比較レポートは当時の方針・証拠を保持する。
現在の正式レビュー方針・具体例・使用量確認・fixedへの復帰は
[親のモデル選択手順](../../../skills/parent-session/references/review.md)を正本とする。
このハーネスは通常設定のfixed/selectにかかわらず比較モデルを明示選択し、
承認済みのAstra/xhigh参照設定と固定済み証拠を維持する。

別途承認後、親が代表となる正式PRを選び、prepare/request、固定取得receipt、final/event、
runtime設定、結果公開、親の明示受領、gate dry-runまで確認する。
親未確認やCI欠落でgateが停止すること、可能な場合に新しいAIレビューなしで証拠を完了できることを確かめる。
適用できる承認済みrunで再利用、復旧、Astra handoffを確認し、元指摘と
[判断記録](../../decision_logs/README.ja.md) の因果リンクを保持する。
実PR、CI、gateの根拠と新たな導入判断は親issueへ記録する。オフラインfixtureは実モデルの品質・費用を実証しない。

固定済み・消費済みrequestを変更せず、
進行中runを照合し、指摘を残してから、明示指示の新requestまたはhandoffを作る。
自動retryと自動方針変更は追加しない。

## オフライン検証

変更したunitファイルと判断リンクのE2E 2 nodeを `pytest -n 0` で逐次実行する。
小さいgit履歴と人工runtimeを使い、CIで過去のcheckout、実LLM、GPU、実GitHubを要求しない。
将来資料の隔離、未登録endpointの拒否、runner引数、pilot停止、起動上限、事前選択の固定、
cacheと元runの集計、既存判断ログの公開射影とREADME生成を検証する。
