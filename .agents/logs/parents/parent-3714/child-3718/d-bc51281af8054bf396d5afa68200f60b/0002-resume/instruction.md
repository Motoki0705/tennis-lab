# 修正の依頼: PR #3726 の正式レビュー（blocker 7件・minor 1件）

親は blocker 7件をすべて採用する。minor 1件も採用する。同じ PR・同じ branch（`codex/parent-3714-issue-3718-primary`）に修正を push する。レビュー対象の HEAD は `1983c327e02e5a8c087bbd9b7c48a133d26cafff`。

## 採用した blocker

### B1. 得点台帳や V4 の同じ根拠を別の出典として採点する

通常の GT スコープで、系列の紐付けを持たない GT の勝者は `facts/outcomes.py:397` で `OUTCOME_GT` になります。GT 取り込みはその勝者を得点台帳と一致させますが、`facts/references.py:368` の得点参照には `projects_sha256` だけがあり、同ファイル:492 の判定は `gt_sha256` だけを見るため、台帳から転記した勝者が独立した正解に入ります。同じく、V4 の着弾と対戦相手の返球で `in` とした既存のサーブ結果も、同じ V4 イベント列で `returned_after_bounce` とした GT を参照にすると独立扱いになります。既存テストは直接 `PROJECTS_JSON` とした行を検証しており、この2経路を通りません。 [勝者の取り込み検査](https://github.com/Motoki0705/tennis-lab/blob/1983c327e02e5a8c087bbd9b7c48a133d26cafff/src/tennis_scene/analytics/point_outcome/ground_truth.py#L236-L249) · [既存のサーブ判定](https://github.com/Motoki0705/tennis-lab/blob/1983c327e02e5a8c087bbd9b7c48a133d26cafff/src/tennis_scene/analytics/identity/serves.py#L84-L94) · [GT の返球参照](https://github.com/Motoki0705/tennis-lab/blob/1983c327e02e5a8c087bbd9b7c48a133d26cafff/src/tennis_scene/analytics/outcome_gt/serve_evidence.py#L152-L168)

### B2. 参照が存在する未確定の事実を「参照なし」に集計する

終端 GT 行が `unknown` または `undetermined_reason` 付きの場合、`facts/references.py:385` で空の候補を返します。同ファイル:456 は、同じイベントに対応するサーブ GT 行があっても `result=unknown` や `result_basis=unknown` なら候補から落とします。`facts/audit.py:70` では空の候補が `reference_missing` になるため、参照をまだ作っていないケースと、参照を確認しても値を確定できなかったケースを区別できません。提出表でも reviewed_sequence の `terminal_gt_visual_serve_result_unknown` は train 8件・val 3件がすべて「参照なし」です。既存テストの矛盾する候補のケースでは、この分類誤りを検出できません。 [参照の選択](https://github.com/Motoki0705/tennis-lab/blob/1983c327e02e5a8c087bbd9b7c48a133d26cafff/src/tennis_scene/analytics/facts/references.py#L379-L474) · [提出集計](https://github.com/Motoki0705/tennis-lab/blob/4f43b32d4ef5fc4343785d7ea76081de2f31ff5e/knowledge/runs/run-i3718-meiji-v6-fact-hold-audit/reviewed_sequence-groups.csv)

### B3. 重複クリップの同じ事実が採点の分母に複数回入る

同じ物理接触を含む重複クリップでは、台帳が異なる記録 ID に同じ `subject.identity_key` を付けます。既存の投影テストにもこの入力があります。`facts/references.py:137` の対応はクリップ単位で、`facts/audit.py:190` 以降は記録 ID ごとに採点・加算するため、両クリップの同じ保留予測に独立参照が付くと1事実で正解数と分母が2件増えます。保留基準の最低件数にも影響します。固定 V6 の保存台帳では同じ split・種類・出典種別の重複キーはありませんでした。 [重複クリップの既存テスト](https://github.com/Motoki0705/tennis-lab/blob/1983c327e02e5a8c087bbd9b7c48a133d26cafff/tests/unit/tennis_scene/analytics/facts/test_projection.py#L900-L921) · [集計経路](https://github.com/Motoki0705/tennis-lab/blob/1983c327e02e5a8c087bbd9b7c48a133d26cafff/src/tennis_scene/analytics/facts/audit.py#L190-L205)

### B4. 対応が決まっていない匿名選手 ID を名前の一致で正解にする

train に対応がないか、割当の得点が同点の場合、`comparison/components.py:125` は匿名 ID の対応を保留します。ところが `facts/references.py:555` は未対応の ID を `mapping.get(player, player)` でそのまま使います。自動 ID と注釈 ID がともに `player_01` なら、対応が未確定のまま val の選手 ID やペアを正解にできます。既存の比較器は未対応を正誤に入れません。提出された V6 の2構成は4人全員の対応が決まっており、新規テストも対応が与えられたケースなので、この失敗を検出できません。 [train の対応決定と既存集計](https://github.com/Motoki0705/tennis-lab/blob/1983c327e02e5a8c087bbd9b7c48a133d26cafff/src/tennis_scene/analytics/comparison/components.py#L125-L179) · [監査の ID 正規化](https://github.com/Motoki0705/tennis-lab/blob/1983c327e02e5a8c087bbd9b7c48a133d26cafff/src/tennis_scene/analytics/facts/references.py#L548-L555)

### B5. 同一クリップ内の別ポイントに終了原因 GT を割り当てる

系列側が同一クリップに2ポイントを持ち、GT v2 が片方だけを記録している場合、`facts/references.py:385` の終了原因の照合はクリップ ID だけで GT 行を引きます。ポイント ID、物理ポイントキー、保存済みの紐付けを照合しないため、もう片方にも同じ原因が渡り、正しい確定値が誤りとして数えられ、場面データに載り得ます。既存の紐付け処理は複数の系列候補があるクリップを `sequence_point_ambiguous` として保留します。 [監査の終了原因参照](https://github.com/Motoki0705/tennis-lab/blob/1983c327e02e5a8c087bbd9b7c48a133d26cafff/src/tennis_scene/analytics/facts/references.py#L379-L403) · [既存のポイント紐付け](https://github.com/Motoki0705/tennis-lab/blob/1983c327e02e5a8c087bbd9b7c48a133d26cafff/src/tennis_scene/analytics/sequence_outcomes.py#L41-L72)

### B6. 別 GT スコープとの得点照合で A/B の対応をそろえていない

元の得点台帳で初回サーバーが B の試合では、系列取り込みが初回サーバーを A と呼び直します。既存の reviewed_sequence の紐付けは勝者・サーバーと得点配列を反転しますが、監査の別 GT スコープ経路は `facts/references.py:170` で元のチーム名と得点配列を読み、同ファイル:358 でそのまま比較します。同じチームの勝利や同じ得点推移でも、正しい確定値や保留予測が誤りになります。初回サーバーが A の固定 V6 ではこの違いが表れません。 [系列側のチーム名](https://github.com/Motoki0705/tennis-lab/blob/1983c327e02e5a8c087bbd9b7c48a133d26cafff/src/tennis_scene/analytics/point_outcome/sequence/opening.py#L67-L81) · [既存の変換](https://github.com/Motoki0705/tennis-lab/blob/1983c327e02e5a8c087bbd9b7c48a133d26cafff/src/tennis_scene/analytics/sequence_outcomes.py#L92-L98) · [得点参照](https://github.com/Motoki0705/tennis-lab/blob/1983c327e02e5a8c087bbd9b7c48a133d26cafff/src/tennis_scene/analytics/facts/references.py#L358-L377)

### B7. 現行 DB-QA に対応する設問がない事実を除外件数に含める

`facts/qa_exclusions.py:15` は着弾結果・コース・深さ・レーンをまとめ、同ファイル:32 で観測着弾がなければすべて `landing_not_observed` に加算します。現行 DB-QA に深さ・レーンの設問はなく、`shot_course` の生成は観測着弾を条件にしていません。提出された reviewed_sequence の train では、この理由の272件に深さとレーンが各68件含まれます。実際の除外条件を緩めたときに回収できる事実の根拠として、この件数を使えません。 [監査側の除外条件](https://github.com/Motoki0705/tennis-lab/blob/1983c327e02e5a8c087bbd9b7c48a133d26cafff/src/tennis_scene/analytics/facts/qa_exclusions.py#L15-L36) · [現行のコース設問](https://github.com/Motoki0705/tennis-lab/blob/1983c327e02e5a8c087bbd9b7c48a133d26cafff/src/tasks/event_vlm/db_qa/generator.py#L712-L745) · [提出集計](https://github.com/Motoki0705/tennis-lab/blob/4f43b32d4ef5fc4343785d7ea76081de2f31ff5e/knowledge/runs/run-i3718-meiji-v6-fact-hold-audit/reviewed_sequence-qa_exclusions.csv)

## 採用した minor

### M1. 既定での test 非採点を CLI の接続まで検証する

現行の軽量テストは parser の既定値、参照行の split フィルター、集計器と場面の採点フィールドを個別に検証しています。保存済みの実行出力でも既定動作を確認しました。CLI から集計と場面出力までを通す小さな fixture があると、将来 `audit_cli.run` の接続だけが変わって test を採点する回帰も検出できます。 [既定値のテスト](https://github.com/Motoki0705/tennis-lab/blob/1983c327e02e5a8c087bbd9b7c48a133d26cafff/tests/unit/tennis_scene/analytics/facts/test_audit.py#L259-L287)

## 親の指定

- 各 blocker に、指摘された入力を再現する回帰テストを足す。V6 の固定データに現れない経路（B3 の重複クリップ、B4 の未対応 ID、B5 の同一クリップ内の複数ポイント、B6 の初回サーバー B）は fixture で確かめる。
- B1: 同一出典の判定は、値がどこから転記されたかで決める。GT 取り込みが得点台帳と一致させた勝者、同じ V4 イベント列から導いたサーブ結果は「同一出典」に数え、正解率に入れない。出典の系譜を追えない経路は独立扱いにせず、理由つきで採点から外す。
- B2: 「参照をまだ作っていない」と「参照を確認したが値が確定しなかった」を分ける。後者は `reference_unresolved` に数える。
- B3: 採点は物理的な事実（`subject.identity_key`）ごとに1回。重複クリップの記録数は別に出す。
- B4: 対応が未確定の匿名 ID は正誤に入れず、未確定として数える。
- B5・B6: 既存の紐付けと変換（`sequence_outcomes.py`）を共有して使う。別実装を作らない。紐付けが一意でないポイントは採点から外し、理由を残す。
- B7: 除外件数は、現行の `db_qa` に設問がある事実だけを対象にする。設問の生成条件と同じ条件を、生成側のコードから共有する。
- 修正後に V6 の2構成の監査を固定入力でやり直す。出力は新しいディレクトリ（`outputs/issue-3718/review-fixes/`）に置き、修正前の `deliverables/` は残す。集計 JSON・場面 JSON の SHA-256 と、修正前後で変わった群（種類×理由×split の件数・正解数・参照区分）の差分表を報告する。場面 JSON の形（キー）は、親が作ったアーティファクトが読むので変えない。足す場合は追加だけにする。
- test 11本は採点しない。統計の全セルが変更前後で一致することを、修正後の HEAD で確かめる。
- PR #3726 の本文の表と HEAD、記録専用 PR #3727 の CSV・README・ノード・実行証拠（新しい HEAD）を、やり直した結果に合わせて更新する。#3727 は #3726 の新しい HEAD を再現 commit に指す。
- ローカル検証（対象テスト、analytics・PostgreSQL・db_qa の回帰、push 前の規約検査、Ruff、mypy、`kg_validate.py`、`kg_repro_paths.py`）を通してから push する。
- 最終報告に、両 PR の完全な HEAD、blocker ごとの修正 commit とテスト名、検証結果、差分表、未確認の事項を書く。
