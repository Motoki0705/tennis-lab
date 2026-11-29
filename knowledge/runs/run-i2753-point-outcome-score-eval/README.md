# 明治4カメラV4のポイント終了推定と採点連鎖

規則 `point-outcome-v2/s4_geometry.v2` を固定し、明治4カメラ `video_000` のソフトテニス9ゲームマッチを一度評価した。V4の固定splitは train 47、val 11、test 11。全69点を時系列順に1試合として処理してから集計した。

## 固定した実行条件

| 項目 | 固定値 |
|---|---|
| 判定ロジック・閾値の比較元HEAD | `56a3d9adb69fbfa3884d50e6372c689834f1a348` |
| GTと評価コードを固定した実行HEAD | `cbecbdb13657d136b1ab2e87ba4c1129b31281c3` |
| 採点エンジン | `score-reconstruction-v1` |
| V4 manifest SHA-256 | `8e012944b1407d696a1ab1d325ae3c6b60cf26f071752510ea2fc688b031893c` |
| projects.json SHA-256 | `950cf57ec383aec1899898c01b43f3fb549732c1becc0383441d24f7a73a94d0` |
| 確定GT SHA-256 | `6e95776e4fb5aefbc3faa105898d2a65d32497842e59e87beb099c15d8abca02` |
| クリップ別の入力・イベント・カバレッジSHA-256 | [input-hashes.csv](input-hashes.csv) |

GTの得点チームは手動台帳を正とし、同じクリップ内での±Yへの対応にはV4のサービス側と手動serverを使う。原因と終端時刻は映像を使って独立に判定し、該当するV4イベントがある場合はそのフレームを時刻に使う。人間が訂正したのはclip_008の `out_long`（A、−Y）の1点で、他の68点は `ai_draft`。そのうち11点は個別の人間確認を経ていない低確信ラベルとして残した。低確信を除いた58点にもclip_008を含む。 [判定規約と確定版](../run-i2753-terminal-cause-gt/README.md#確定版-v1)

評価では、軌跡とイベントによる推定が終わった後にGTと照合した。oracle_v4はV4注釈イベントを使用し、auto_eventsは同じV4の3D軌跡・人物観測で既存のCPUイベント規則を実行する。oracle_v4の時刻はGTと共通のV4フレームを使い、勝者側の参照にもV4サービス側を使う構造がある。時刻誤差0や勝者側の正解率を、独立した自動イベント時刻やA/B同定の精度とは解釈できない。

### 実行コマンド

実行HEADのリポジトリルートで、locked CPU環境の `.venv/bin/python` を使用した。両モードを含む以下の1回が、testと全体の推定を行った唯一の実行。終了値0で12.574秒だった。

```bash
set -euC
.venv/bin/python -m src.tennis_scene.analytics.point_outcome evaluate \
  --benchmark data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v4 \
  --projects data/tennis_multiview/processed/meiji_4cam/projects.json \
  --scope full --mode both \
  --terminal-gt data/tennis_multiview/processed/meiji_4cam/point_outcome_gt/terminal_cause_gt.v1.json \
  --rows-csv outputs/point-outcome/final-v2/full.csv \
  > outputs/point-outcome/final-v2/full.json
```

| ローカル出力 | SHA-256 |
|---|---|
| `outputs/point-outcome/final-v2/full.json` | `81ebb97614d2904c155a6873580359796ed7c404852eb45667b78b22b1d43212` |
| `outputs/point-outcome/final-v2/full.csv` | `569786079f89972da9fc23d59564647a00d1655070d8440db1d65d9544e05771` |

JSONとCSVの全69行でID、推定、参照、採点状態、誤りフラグが一致した。今回のtrain/valの推定116件は、比較元で開発評価した判定・保留と同一だった。イベント列の出力を追加した。比較時は出典のcommitをそろえ、前後のinput SHA-256がそれぞれの出典から再計算できることと、出典の残りの項目が一致することを検査した。3Dアセンブリ、V4注釈、自動イベント、カバレッジの実入力ハッシュは一致した。

## 結果

- **勝者側**　全69点のcoverageはoracle_v4が49/69（71.0%）、auto_eventsが34/69（49.3%）。testでは10/11（90.9%）と2/11（18.2%）。判定した勝者側はすべて一致した。低確信を除くと全体は46/58（79.3%）と31/58（53.4%）、testは10/10と2/10。
- **原因**　GTがunknownの7点（train 6、test 1）を除いた。macro F1は全体で0.832と0.591、testで0.833と0.125。低確信除外では全体0.836と0.584、testは同じ。原因の誤確定は全体でoracle_v4 1/47（clip_028）、auto_events 2/32（clip_044、046）。testのauto_eventsは既知原因10点のうち1点だけ判定した。
- **時刻**　GT欠測は全点で13点、低確信除外で6点。全点の対応時刻は49組と32組。auto_eventsの絶対誤差は中央値1 frame、p90 3 frame、最大49 frame（0.017 / 0.050 / 0.817秒）。最大のclip_046は対応打球が欠け、第1バウンドf370のGTに対しf419の第2バウンドを終端とした。testのauto_eventsの時刻差0は2組の結果。
- **連鎖**　手動勝者の(A)はP0/P1/P2すべてで、勝者・得点前後69/69、ゲーム境界9/9、試合境界1/1が一致し、保留と途中停止がなかった。推定勝者の(B)は両モードのP0で最初の保留clip_001に止まり、P1の得点後一致も両方7/69だった。P2ではoracle_v4が49/69、auto_eventsが34/69まで回復した。出力した得点後に誤りは0件で、非一致の連鎖は保留による。P2で明示的に再アンカーして当該点の得点後まで一致したのは19/20回と18/34回。Bの全69点の連鎖完走はどの方針でも0件。

split別・全体、低確信除外、原因別F1と欠測数、時刻と採点連鎖の全表を収録した。 [指標表](metrics.md)

## 誤りの読み方と次の比較で確かめる点

- **自動イベント**　誤確定・保留61行のうち、auto_eventsの31行で打球側、余分な接触、サービス後の候補対応、またはバウンド欠落が主な障害だった。たとえばtestのclip_053は第2バウンドf516が候補に無く、clip_040では第2バウンド直前のf401を打球候補にした。時系列モデルを比較するなら、この二種類と打球側の回復を独立に測ると、勝者のcoverage差を説明しやすい。
- **動画による確認**　V4でも第2バウンドが無いclip_001や、サービスからの採点境界が保留となるclip_015/022/026がある。複数視点と前後のプレーを人間またはVLMが読む方式なら、同じ接触を判別できるかを検証できる。clip_008は人間がロングと確認したが3Dは0.15 mの保留域に入り、clip_028は3Dがロングを示す一方で映像GTはワイドだった。独立した映像確認が必要な着地例を分け、低確信を除外してもAI由来のラベルが残る点を維持する。
- **音声**　P0はclip_001で止まり、手動アンカーを使うP2で多くを回復した。実際の音声に得点コールがそろう場合は、停止後に得点前の状態を再アンカーできるかを検証できる。採点状態の回復と、終了原因・軌跡からの判定精度は別の効果。

全41クリップ・61行の原因、勝者、保留理由と根拠イベント、および時刻が異なった20組を収録した。 [ポイント別照合](errors.md)

## この評価の範囲

ベースラインの実測は1試合。モデル・VLM・音声・OCRの比較と補助付きの(C)は未実施。手動記録は読み取り、評価をDBに書き込むフラグは使わなかった。予測と手動台帳の保存・再実行は実装PRのPostgreSQL結合テストで検証した。 [実装PR #2827](https://github.com/Motoki0705/tennis-lab/pull/2827)

## 正式レビュー後の規則v3

v2はtrain/valで規則を固定してから、初見のtestを含む69点を一度評価した記録。v3はそのtest結果がすでに判明している時点で、正式レビューの合成例とtrain/valから誤確定の3経路を修正した版。v3固定後にtrain/valを比較し、その後に両モードの69点を一度評価した。v3のtestは修正後の再評価として扱う。

判定版は `point-outcome-v3/s4_geometry.v2`、固定・実行HEADは `01adc6b235d74eda47f7242a6bd5d948dcd75fb3`。前の試行から再開までの連続性、先行終端と後続打球の矛盾、サービスのネット接触を扱った。train/valではV4の `old_in_point=false` を事実として持つ除外イベントをデッドボール扱いできることを確認した。数値閾値はv2と同じ。固定split、V4 manifest、手動スコア、確定GTのSHA-256と全クリップの3D・イベント・カバレッジ入力ハッシュが一致した。oracle_v4の出典には判定に用いた区間外イベントIDを追記した。 [レビュー指摘](https://github.com/Motoki0705/tennis-lab/pull/2827#issuecomment-7254461818) · [v3の入力ハッシュ](v3/input-hashes.csv)

### train/valの差

勝者を判定した点はoracle_v4が39/58→34/58、auto_eventsが32/58→30/58。判定した勝者は両版で全件一致。v3で判定から保留になったのは7行で、残り5行は保留理由・根拠・サーブ試行だけの変更だった。候補の予備確認にはtrain/valだけを用い、区間外フラグを使う最終コミットでtrain/valを再確認した。

| 入力 | 判定から保留になったクリップ | v3の理由 |
|---|---|---|
| oracle_v4 | train 016・049・055、val 023・029 | `serve_restart_tracking_gap` |
| auto_events | train 044 | `terminal_landing_followed_by_contact` |
| auto_events | train 049 | `serve_restart_tracking_gap` |

残り5行はoracle_v4の011・046・067と、auto_eventsの012・059。原因・勝者側・終端時刻・保留・サーブ試行の比較を12行すべて収録した。 [train/valの点別差](v3/train-val-delta.csv)

### 実行と集計

同じ固定HEADのCPU環境で実行した。開発評価は `--scope development`・両モードでGTを渡さず7.941秒。全69点の実行はその後の以下の1回で、終了値0・6.870秒だった。

```bash
set -euC
.venv/bin/python -m src.tennis_scene.analytics.point_outcome evaluate \
  --benchmark data/tennis_multiview/processed/meiji_4cam/benchmarks/multiview-v4 \
  --projects data/tennis_multiview/processed/meiji_4cam/projects.json \
  --scope full --mode both \
  --terminal-gt data/tennis_multiview/processed/meiji_4cam/point_outcome_gt/terminal_cause_gt.v1.json \
  --rows-csv outputs/point-outcome/review-v3/full.csv \
  > outputs/point-outcome/review-v3/full.json
```

| ローカル出力（`outputs/point-outcome/review-v3/`） | SHA-256 |
|---|---|
| `development.json` | `b55aea0db25ffa65cde7d9f3603548fe363982078002aff14e2983a66f94cdcd` |
| `development.csv` | `ce5f3c03c16c3a1efe7001d558216ebb659e79c0418a8d0e10a475af6a446450` |
| `full.json` | `777473777d8419503ad6602196efa4c325bce277b72ad84cdcc60d0d92b1b1db` |
| `full.csv` | `5c6530e1f73201276c5eac5f5cffb7c2bb5b3589970aa57c79a41dab36b6b19e` |

JSONとCSVの69行は一致した。固定HEADでの開発評価と全体評価にはtrain/valの同じ116予測が含まれる。GTがunknownの7点を原因の分母から、GT時刻が欠測の13点を時刻の分母から除いた。low除外の58点では原因の除外0点、時刻の欠測6点。採点は全69点を連続した1試合として処理した。 [v3の全指標](v3/metrics.md)

| 対象 | GT | 入力 | 勝者coverage v2→v3 | 原因macro F1 v2→v3 | 原因誤確定/判定 v2→v3 |
|---|---|---|---|---|---|
| test | 全点 | oracle_v4 | 10/11→6/11 | .833→.542 | 1/9→0/5 |
| test | 全点 | auto_events | 2/11→2/11 | .125→.125 | 0/1→0/1 |
| test | low除外 | oracle_v4 | 10/10→6/10 | .833→.542 | 1/9→0/5 |
| test | low除外 | auto_events | 2/10→2/10 | .125→.125 | 0/1→0/1 |
| 全体 | 全点 | oracle_v4 | 49/69→40/69 | .832→.770 | 1/47→0/39 |
| 全体 | 全点 | auto_events | 34/69→32/69 | .591→.589 | 2/32→1/30 |
| 全体 | low除外 | oracle_v4 | 46/58→37/58 | .836→.768 | 1/44→0/36 |
| 全体 | low除外 | auto_events | 31/58→29/58 | .584→.582 | 2/30→1/28 |

判定した勝者側の誤確定は両版で0。oracle_v4のtestでは028・048・056・064が新たに保留になった。028はサーブ再開前の欠測で停止したため、v2の原因誤確定（映像はワイド、3Dではロング）の出力を取り消した。着地方向の判定規則は同じ。auto_eventsでは044の第2バウンドと後続打球が矛盾し、v2の誤確定が保留に移った。046の自動ボレー欠落と終端の49フレーム差は残る。auto_eventsの全体時刻誤差（30組）は中央値・p90・最大が1 / 2.10 / 49フレーム（0.017 / 0.035 / 0.817秒）、low除外は1 / 2.30 / 49フレーム（0.017 / 0.038 / 0.817秒）。testの対応はoracle_v4が6組、auto_eventsが2組で、いずれも時刻差0。 [v3の誤確定・保留と根拠](v3/errors.md)

得点後の完全一致は(A) P0/P1/P2で69/69。 (B) のP0/P1は両モードとも1/69・7/69で、P2はoracle_v4が49→40、auto_eventsが34→32。P2の再アンカー回復は19/20→21/29、18/34→18/36。出力した得点後の誤りは両版で0件。保留を含む非一致の最長は、oracle_v4のP2で2→3点、auto_eventsのP2で6点だった。手動勝者を入力した(A)は全指標および全点状態が一致し、停止0件。

v3の誤確定・保留は43クリップ69行。主な障害はoracle_v4 / auto_events順に、自動イベントの欠落・誤り0/28、着地・ライン4/1、規則・採点境界6/4、終端・3D観測不足17/2、GTの不確かさ3/4。誤確定を抑えた結果、保留も増えた。同じ1試合の再評価で、例えば新しい映像データでのcoverageは未測定。音声・OCRを使った(C)や学習モデル・VLMの比較は今回実施していない。
