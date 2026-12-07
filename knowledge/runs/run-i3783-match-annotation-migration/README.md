# 試合内の注釈への移行照合

対象は #3783 の `match_001`。読み手とWeb用DBの構築手順の実行版を [implementation-head](implementation-head) に記録した。

| 入力・比較対象 | 照合結果 |
| --- | --- |
| ボール2D | 69本・4視点・184,912カメラフレーム。012・015・026は修正版を採用。元の座標・状態・信頼度・可視性・時刻と、旧取込が下流に渡した座標・採否・理由に不一致0。180,779行を採用し、画像範囲外の4,133行を棄却した。 |
| イベント | 採用620、除外293、判定不能33区間・1,885フレーム。クリップごとのイベント、除外理由、区間と注記に不一致0。009・011・026はネット接触、除外、判定不能を含む。各クリップで公開版の7配列とCPUで比較し、型・値は一致した。 |
| 終了原因・サービス観測 | 2026-11-29の所有者訂正1件、2026-12-05の人手レビュー37件を日付順に適用。初回・2回目とも当時の確定処理の出力と照合し、最新の69点で項目単位の不一致0。23クリップのサービス観測25件も保持した。 |
| 学習・評価 | 分割は47/11/11、選手IDの参照正解は69本・276行。event_vlmの学習集合は47本・414イベント、ball_refiner_3dの教師は69本・620イベント。 |
| Web用DB | 終了原因69点、統計3,412セル、主要14表。保存形式の移行で変わった参照ダイジェストと専用DBの再構築時に生成されるメタデータを補正し、行・項目の不一致0。 |
| レビュー画面 | Chromiumでclip_008の4視点動画（960×540、224フレーム）、イベント位置へのシーク、確認の追加、3回分の履歴を含むJSONのダウンロードを確認。 |

集計と差分は [注釈の変換結果](annotation-comparison.jsonl)、[イベント配列比較](event-comparison.txt)、[分割と選手ID](evaluation-comparison.json)、[Web用DB比較](web-comparison.json) に残した。Web用DBの基準は [#3796 のハッシュ一覧](../run-match-input-migration/web-baseline-sha256.txt) を使った。DBの行データと動画はローカルの実行出力に保存した。

`rg -n 'multiview-v[0-9]|ball_events_v2|meiji_event_labels|terminal_cause_gt' src tests scripts` の結果は [参照一覧](legacy-references.txt) に記録した。残る参照は既存公開再構成の読み取りと過去の検証入力に属する。公開再構成の読み替えは #3784 が扱う。

## 実データでの再確認

記録側のcheckoutから、[実装版](implementation-head) をcheckout済みのworktreeを指定する。実装側の `data/`、`.venv`、旧公開版と試合内の変換済みファイルを使用する。変換を一時領域で再現し、試合内のデータと照合する。

~~~bash
bash knowledge/runs/run-i3783-match-annotation-migration/repro.sh ../parent-3780-issue-3783-primary
~~~

移行先を新規作成する場合は、同梱の `migrate_annotations.py` と `migrate_evaluation.py` を実装側のPythonで実行し、試合ディレクトリと同じファイルシステム上でデータ外の作業場所を `--staging-directory` に、書き出しを `--publish` に指定する。検証済みのファイルを新規配置に作成する。

Web用DBも比較するにはDocker・PostgreSQL 17とanalyticsの依存を用意し、`ANNOTATION_WEB_BASELINE` に #3796 が記録した既存エクスポートのディレクトリを指定する。専用コンテナとボリュームは実行ごとに作成し、結果を実装側の `outputs/tennis_scene/annotation_migration/issue-3783/` に保存する。

~~~bash
bash knowledge/runs/run-i3783-match-annotation-migration/repro.sh ../parent-3780-issue-3783-primary web
~~~
