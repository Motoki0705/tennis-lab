# 修正の依頼: PR #3719 の正式レビュー（blocker 7件・minor 2件）

親は blocker 7件をすべて採用する。minor 2件も採用する。同じ PR・同じ branch に修正を push する。

## 採用した blocker

### B1. A/B 割当の予測から相手側のアンカー票が落ちる

ペア P と Q がそれぞれサーバー A と記録された場合、既存の割当処理は P に対する A・B 両方の票を保存し、`conflicting_scoring_anchors` で保留します。台帳は `serving_members` が P と一致する票だけを集めるため、P の候補を A 一つに絞って予測します。保存された票が競合するケースで単一候補を出さない契約に反します。静的根拠は `identity/pairs.py:288–325` と `facts/observations.py:242–268` です。`test_projection.py:187` の A/B テストはアンカー票を入力しません。

### B2. 先行サーブの競合から継承した番号保留を根として集計する

重複クリップの先行試行に競合があると、既存の統合処理は後続試行に `number_reason=conflicting_prior_serve_evidence` を保存します。台帳の継承判定はこの理由を対象に含めず、試行もクリップ内の `point_id` ごとに分けるため、原因の試行が同じクリップにあっても、別のクリップにあっても、後続の番号保留からその根をたどれません。監査では先行試行の競合による保留が独立した根として集計されます。静的根拠は `identity/serve_merge.py:214–228`、`db/identity.py:437–443`、`facts/serves.py:25–34,129–136,236–258` です。既存 `test_serve_merge.py:27` は保存理由まで検査しますが、台帳の連鎖テストは系列の `multiple_candidates` を使っています。

### B3. 重複クリップで保存されたサーブ候補を読み落とす

同じ試行を片方のクリップが「1番・fault」、もう片方が「2番・let」と観測すると、既存の統合処理は値を保留し、両方の観測を `evidence_json.overlapping_observations` に保存します。台帳は系列の候補だけを読み、通常の `serve_attempts` に保存されたこの配列を参照しません。着弾根拠もなければ両事実の `candidates` が空になり、監査から保存済みの対立候補が消えます。静的根拠は `identity/serve_merge.py:45–62,75–89,108–142` と `facts/serves.py:98–148` です。既存 `test_serve_merge.py:27` にこの入力があり、台帳へ投影した候補は検査していません。

### B4. 時間が重なるだけの選手 ID 保留をペアの原因にする

コート上で有効な選手の ID が欠けてペアが保留になり、同じ時間帯に無効またはネット付近の別トラックにも ID 保留があると、台帳は両方を `blocking_dependencies` に入れます。既存のペア判定で原因になり得るのは、有効でネットの除外帯の外にいるトラックです。監査では、無関係な ID 保留からもペアや A/B の保留が派生したように見えます。静的根拠は `identity/pairs.py:232–247` と `facts/observations.py:185–217,230–240` です。`test_projection.py:187–260` は同区間に無関係な保留トラックがあるケースを検査していません。

### B5. 終了原因の記録に開始サーブのイベント ID が入る

開始サーブと終端イベントの両方が確定した系列ポイントでは、DB の `points.evidence_json` に `terminal_ball_event_id` が保存されます。台帳は開始サーブの `event_id` と `source_event_id` が入った対象を引き継ぎ、終了原因では `frame` だけを終了フレームに替えます。同じ記録が開始サーブの ID と終了フレームを指すため、監査や QA が ID で結合すると別のイベントを参照します。静的根拠は `ingest/sequence_store.py:187–205` と `facts/outcomes.py:167–169,195–215,282–290` です。`test_projection.py:344–418` は終了原因の候補と出典テーブルを検査していますが、対象イベントの ID は検査していません。

### B6. 自動推定の終了原因で保存済みの保留理由を失う

自動イベント取り込みが `terminal_cause=unknown` と `evidence_json.cause_hold_reason=out_direction_uncertain` を保存しても、台帳は系列取り込み側の `point_outcome_hold_reason` だけを読んで `terminal_cause_unknown` を出します。`evidence_json.hold_reason` に保存された `serve_not_observed` なども同じ経路で落ちます。README 131 行が説明するルール由来の保留理由を引き継げず、理由別の監査で異なる失敗が一つに集計されます。静的根拠は `db/auto_points.py:81–108`、`point_outcome/rules.py:348–354,665–684`、`facts/outcomes.py:126–132,158–162` です。`test_projection.py:515–552` の自動推定ケースは終了原因の保留を検査していません。

### B7. 未知の出典と予測欠落理由を契約の境界で拒否しない

`player_identity_maps.evidence_json.source` に未知の文字列があると、台帳はエラーを返さず `source.kind=unknown` に変換します。また、Python の `FactRecord` は未知の `kind` や、予測が空で `prediction_missing_reason='typo'` の保留を受理し、`FactLedger.to_record()` がそのまま出力します。これでは後続が閉じた語彙を前提に集計できません。静的根拠は `facts/observations.py:145–152` と `facts/contracts.py:147–198,233–241` です。契約の異常系テスト `test_projection.py:581–588` は参照切れと循環を検査しており、未知語彙の拒否は検査していません。

## 採用した minor

### M1. 公開コマンドを別プロセスで実行して生バイトの一致を検査する

既存 PostgreSQL テストの拡張は低コストで、同一スコープの再実行、所有者の境界、SHA-256 を検査しています。`facts` の追加部分は同じプロセスの `main()` と `capsys` を使い、実際のモジュール起動は既存の `query` 部分でだけ行います。`facts` も既存の subprocess 呼び出しを再利用し、標準出力の生バイトと標準エラーのハッシュを照合すると、PR が報告した別プロセスでの検証を回帰テストにできます。`tests/integration/tennis_scene/analytics/test_postgres.py:1006–1010,1094–1114`

### M2. 名目着弾区分の入力条件を統計と共有する

`facts/observations.py:354–380` と `statistics_inputs.py:582–600` は、保存座標・プロファイル・試合形式の選択と区分関数への引数組み立てをそれぞれ持っています。現在の条件は一致しています。この処理を共有すれば、区分の入力条件を将来修正する際に `practical.v1` と台帳の予測がずれる余地を減らせます。

## 修正の条件

- 各 blocker に、指摘された入力を再現する単体テストを足す（修正前に失敗し、修正後に通ること）。
- B7 は、未知の出典・未知の `kind`・語彙にない `prediction_missing_reason` を契約の境界でエラーにする。既定値への変換を残さない。
- B1・B3 は、保存済みの票や観測が競合する場合に候補をすべて `candidates` に出し、単一の予測に絞れないときは `prediction` を空にして理由を残す。
- B2・B4 は連鎖の区分と `blocking_dependencies` が変わる。修正後に、継承の保留がすべて根へ到達することを V6 で再確認する。
- M2 は統計の出力を変えない範囲で行う。V6 の統計の全セルが前後で一致することを確かめる。1セルでも変わるなら M2 を取り消し、差と原因を報告する。
- 修正後に専用 DB `tennis-lab-3714-v6` で台帳を再出力し、PR 本文の件数表（split 別の decision・連鎖、種類別の内訳）、`practical.v1` との照合表、台帳の SHA-256 を新しい値に更新する。修正前後で件数が変わった行を、対応する blocker の番号つきで PR に列挙する。
- レビューの未確認2点に応えるため、台帳の再出力コマンド、照合スクリプトの実行コマンド、出力ファイルの絶対パスと SHA-256 を PR 本文に書く。
- ローカル検証（対象テスト、analytics・db_qa、Web、pre-commit、push 前の規約検査）を通して push し、新しい完全な HEAD と、blocker ごとの修正 commit・テスト名を最終報告に書く。

後続の子 #3718 がこの branch の上で作業している。契約の項目名や語彙を変えた場合は、変えた点を最終報告に列挙する。