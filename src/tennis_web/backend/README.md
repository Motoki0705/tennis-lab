# Tennis Web API

[開発用 DB の構築と API 起動](../deployment/README.md#開発用-postgresql-17) を参照してください。

| GET | 応答 |
|---|---|
| `/healthz` | 両スキーマを読み取れれば `200`、読み取りに失敗すれば `503` |
| `/v0/account` | Google の `sub` に対応するアカウントの状態と役割。申請前は `404` |
| `/v0/matches` | 未アーカイブの集計がある閲覧範囲内のソフトテニスの試合概要。それぞれに `metricsStatus` を含む |
| `/v0/matches/{id}` | 試合概要、ゲーム・ポイント・ショット、指標定義・全セル。再集計が必要なら `409` と `{"detail":"metrics_stale"}` |
| `/v0/matches/{id}/summary` | 1試合の概要。入力が保存世代と一致しなければ `409 metrics_stale` |
| `/v0/matches/{id}/shots` | 種類・打点エリア・得点側で絞り込めるショットと軌道。再集計が必要なら `409` |
| `/v0/matches/{id}/points/{point_id}` | 指定した試合内のポイント |
| `/v0/matches/{id}/positions` | 局面・得失点などで絞り込んだ選手位置と欠測内訳 |
| `/v0/matches/{id}/shot-poses` | 打点での打者の姿勢（体幹の傾き・膝の曲がり）、成功・ミスの判定、選手×ショット種別×結果の要約 |
| `/v0/matches/{id}/shot-poses/{shot_id}` | 1打球の姿勢と、打点前0.4秒〜後0.2秒の骨格（COCO17、コート座標） |
| `/v0/matches/{id}/points/{point_id}/motion` | ポイントを再生する4人の体の動きとボールの軌道 |
| `/v0/matches/{id}/shot-motions?playerId=&stroke=` | 選手と球種を指定した全打球の、打点前1.2秒〜後0.6秒の体の動き |
| `/v0/matches/{id}/points/{point_id}/media` | 閲覧範囲と公開同意を照合して発行するポイント映像の署名付きURL |
| `/media/v0/matches/{id}/points/{point_id}/video` | 動画の `GET`・`HEAD` とバイト範囲取得。クエリの署名と有効期限を照合 |

| 操作 | 応答 |
|---|---|
| `POST /v0/sessions` | Google ログインを確認した直後に新しいセッション ID を発行。停止中は `403` |
| `DELETE /v0/session` | 署名されたセッションを失効。既に失効していても `204` |
| `POST /v0/account/requests` | 有効な Google セッションの申請を記録し、現在のアカウント状態を返す。同じ `sub` からの再送は同じ申請を使う |

試合 ID は `m-<match_contexts.id>` です。所有チーム、取り込みや推定条件が異なる同名試合を一意に参照でき、同じ開発用 DB 内で安定します。選手の対応付けと試合の個別許可は、取り込み先 DB のチーム ID、identity scope、試合 ID に基づきます。再構築や別 DB への移行時は対応を確認してください。

## 統計の選択

試合を公開するには未アーカイブの strict 集計が必要です。一覧の概要と入力の照合には引き続き strict を使うため、[同じ試合に最善推定を追加](../../tennis_scene/analytics/README.md#best-estimates-and-hold-counts)しても一覧の再公開は不要です。

試合詳細とその配下の GET は `estimationMode=best_estimate` が既定です。`estimationMode=strict` で strict を選べます。試合と所有チームが一致する未アーカイブの集計から、指定モード内で最大の snapshot ID が属する世代を読みます。

試合詳細、概要、ショット、サーブ、位置、ポイント詳細、映像 URL の各応答は、実際に使った集計を `source.estimationMode` で返します。最善推定を要求した試合に strict しかない場合は、`source.estimationMode` が `strict`、`source.fallbackReason` が `best_estimate_unavailable` になります。明示的に strict を選んだ場合など、要求どおりの集計を返すときは `source.fallbackReason` が `null` です。

試合詳細の `bestEstimateAvailable` は選択にかかわらず最善推定の有無を示します。ショット・サーブ・位置の取得とページングにも同じ指定を使い、応答の `generation` を詳細の `source.generation` と照合します。

ポイントとショットは同じトランザクションで、選択した世代の input policy に従い analytics の scoped export から取得します。入力の指紋が変わった世代は `409 metrics_stale`、保存データの不整合は `500` を返します。別モードの集計でこれらのエラーを隠しません。推定入力の記録がない旧形式の strict は、実用集計があり v19 の指紋が一致する場合に読めます。

一覧は管理コマンド `publish-match-list` で検証・保存した概要を読みます。認可済みの範囲で、分析行の ID と PostgreSQL の行バージョンを照合します。対象行の集合が同じで行バージョンだけが変わった場合は、変わったテーブルの内容を PostgreSQL 内で照合します。入力が公開時と異なる場合は、最後に公開した概要と `coverage` に `metricsStatus: "stale"` を付けます。詳細 API はその時点の入力の指紋で判定します。閲覧対象に概要が未作成の試合がある場合、一覧は `503` を返し、管理コマンドをサーバーログに示します。 [一覧を公開する手順](../deployment/README.md#ローカル-api) · [PostgreSQL のシステム列](https://www.postgresql.org/docs/17/ddl-system-columns.html)

試合詳細の `view` は、画面に必要な指標とポイントの情報だけを返せます。省略時の `full` は全件です。各 view に共通する試合概要、ゲーム、失点内訳、ポイント ID と順序は同じです。

| `view` | `metrics` と `metricDefinitions` | ポイントの打球 | ポイントの映像情報 |
|---|---|---|---|
| `overview` | 条件なしのペア比較 | 省略 | 省略 |
| `court`, `points` | 省略 | 全件 | `points` で同意を照合 |
| `shots` | ショット別・エリア別の指標 | 省略 | 省略 |
| `serves` | サーブ分析の指標 | 省略 | 同意を照合 |
| `positions` | ポジショニングの指標 | 全件 | 同意を照合 |

省略した配列は空です。試合 API の JSON はクライアントが gzip を受け入れる場合に圧縮されます。

## 認証と閲覧範囲

Next.js サーバーが 60 秒間有効な HMAC-SHA256 の Bearer トークンを発行します。Google ログイン直後のセッション発行、Google ID とセッション ID を使う申請・状態照会・ログアウト、アカウント ID とセッション ID を使う試合 API は、それぞれ別の audience を使います。FastAPI は署名・有効期限・audience を検証し、トークンなし・不正時は `401` を返します。`/healthz` は疎通確認用で、利用者・試合の情報を返しません。`/v0/` の応答は `private, no-store` です。

試合 API は毎回 DB でアカウントに紐付いたセッションと承認状態を確認します。失効・期限切れのセッションでは `401`、有効なセッションで承認待ちなら `403` を返します。承認後の範囲は、対応付けた選手の解決済み identity（所有チーム、scope、global player ID）が一致する試合と個別に許可した試合の和です。管理者アカウントも同じ閲覧条件に従います。範囲外の試合・ポイント・映像は、対象の存在を推測できないよう未登録と同じ `404` を返します。

試合、ポイント、映像情報の詳細 API は、対象への閲覧を許可した後で指標の世代を照合します。指標が失効している場合に `409 metrics_stale` を返します。

再生URLの発行にはアカウントと試合の組に対する公開同意が必要です。同意が未記録または撤回済みの場合は `media.clipId` が `null` になり、発行APIは `404` を返します。打球の根拠には引き続き analytics のクリップ ID が含まれます。公開同意があり映像未登録の場合は `videoAvailable: false` と `url: null` を返します。

署名付きURLの有効期間は60秒です。配信時は署名、対象の試合とポイント、セッション、閲覧範囲、同意を確認します。各バイト範囲の新規リクエストにも同じ確認を適用し、失効したURLには `401` を返します。映像の配置と起動設定は [デプロイメント README](../deployment/README.md#ポイント映像を配置する) を参照してください。

Web テーブルの版管理には `tennis_web.alembic_version` を使います。試合 API は読み取り専用接続の `REPEATABLE READ` で認可と取得を同じスナップショットに対して行います。申請とセッションの発行・失効には Web 専用の書き込みロールを使います。承認・停止・同意などの操作は `.venv/bin/python -m src.tennis_web.backend.admin` で実行します。[設定と操作手順](../deployment/README.md#ローカル-api)

プロセス内では、データベースの起動時刻、トランザクションの可視性スナップショット、所有チーム、試合、指定した集計モードが一致する場合に、検証済みの分析入力とその投影を再利用します。可視性が変わると、保存済みの世代 ID が同じでも入力の読み出しと指紋照合をやり直します。セッション、閲覧範囲、同意、映像ファイルの有無はリクエストごとに照合します。 [PostgreSQL 17 のスナップショット関数](https://www.postgresql.org/docs/17/functions-info.html#FUNCTIONS-PG-SNAPSHOT)

## 指標の値

`metrics` にはペアの `side` または個人の `playerId` が入ります。選手別セルは対応するペアのセルと同じ `metricId` と条件キーを持ちます。定義は `(id, scope)`、セルは `(metricId, side, playerId, condition)` で識別します。メンバーや観測の `displayName` は、試合の識別スコープに対応する表示名を返し、未登録なら選手IDを返します。 [表示名の管理](../deployment/README.md#選手表示名を管理する)

`MetricCell.value` は集計済みの単一数値を `confirmed` または `reference` で返します。実用集計の分母が空なら `unavailable` と理由を返します。推定を含む値や部分的な集計は `reference` になります。

`evidence.estimatedInputCount` は選択したセルの `filters.confirmation_evidence.estimated_input_count` です。最善推定で補った入力の数で、strict では旧形式も含めて 0 です。失点グラフにも `pointEndings.causes[].estimatedInputCount` で A・B ごとの件数を渡します。`evidence.practical.estimatedCount` は実用集計で推定・自動判定を使った観測数で、strict でも正の値を取ります。

最善推定では `estimatedInputBreakdown` に、保存した `estimated_inputs` を規則 `rule`・元の保留理由 `reason`・出所の表 `table` の組で数えた `count` を返します。行 ID と補った値は含みません。セル内の合計は `estimatedInputCount` と一致し、補った入力がなければ空配列です。失点内訳では同じ項目の `A` と `B` にそれぞれの配列を返します。strict ではこの項目を省きます。保存件数やモードの不一致、同じ入力フィールドの重複はエラーです。

`evidence.practical` に実用集計の版、分子・分母、保留数、推定に使った根拠の種類別件数が入ります。`evidence.strictValue` に選択した世代内の実用集計適用前の値や区間を保持し、`evidence` の `numerator`、`denominator`、`unknownByReason`、`excludedByReason` には厳格な集計の件数が入ります。`snapshotId` は `metrics evidence --id` で照会できます。実用集計が保存される前の世代は `metrics_stale` になり、元の入力を指定して `metrics generate` を再実行すると閲覧できます。 [集計の規則](../../tennis_scene/analytics/README.md#regenerate-statistics-and-inspect-a-cell)

セルは `(metricId, side, condition)` で一意です。得点側を対象とする定義は `scope: "side"` で、セルの `side` は `A` または `B` です。ペア、選手、点を対象とする定義は `scope: "match"` で、セルの `side` は `null` です。analytics の同じ指標 ID が両方の対象を持ちうるときは、Web の `match` 定義の ID に `:match` を付けます。`condition` は条件なしで `null` です。条件がある場合はフィルタ、bin 版、得点側以外の対象から作る安定した文字列です。内容の参照には `evidence` を使います。比較表には `scope: "side"` と `condition: null` を満たす A・B のセルを表示します。

`pointEndings.causes[].lost` は保存済みの `point.terminal_cause_count` の実用値を得点側別に返します。確定または推定した勝敗を使い、対象が空の側は `null` になります。`practical` に母数と推定根拠ごとの件数を返します。`confirmedLost` は従来の確定集計です。勝者と終了原因が確認でき、同一性が解決した点を数えます。`excludedPoints` は確定集計の保留数です。

各点の `winner.source` は、採点台帳で人手確定した `projects_json` または推定値の `inferred` です。勝者を保留した点は `winner: null` を返し、照合で判明した理由を `winnerHoldReason` に示します。`terminalCauseEvidence` は終了原因の出典を示し、outcome GT を採った場合は版番号、レビュー種別、confidence を含みます。終了原因が保留された場合の理由は `terminalCauseHoldReason` にあります。`reviewed_sequence` の勝者と終了原因は、[指標生成と共通の取り込み結果](../../tennis_scene/analytics/README.md#bind-reviewed-outcomes-to-a-bounded-sequence)を使います。

`reviewed_sequence` でポイントの照合を保留したクリップも、一覧と失点内訳で1点として扱います。`server.playerId` は開始サーブに対応する S3 の選手・ペアの根拠があるときに返し、保留理由は `server.playerHoldReason` にあります。指標の `evidence.winnerSource` とサーブの `evidence.scoreSource` は、採点台帳が根拠なら `projects_json`、試合の得点系列で補った場合は `match_sequence` です。画面の「集計の詳細」で勝敗と指標の根拠を確認できます。

## ショットと欠測

保存済みの sequence で一意に支持されたエンドと、打点フレームの S3 ペア割当を読みます。C16 は試合の sequence に保存された SHA-256 で選びます。登録方法は [開発用 DB の手順](../deployment/README.md#ローカル-api) を参照してください。クリップ、イベント ID、フレームが保存済みの開始サーブと一致した試行について、両ペアのエンドが `resolved` の場合に使います。`legacy` の初期 A/B が双方とも未設定の場合は、C16 の開始時の選手名簿で表示上の A/B を定めます。`bounded_single_point` では同じ開始サーブの測定または保存済みのペア割当で C16 のラベルをそろえます。座標の根拠は `courtEndSource` の `match_sequence`、`pair_assignment`、`c16_player_observations` で確認できます。

ペア A が元の正の Y 側にいるときは、打点と着地点を 180 度回転して X と Y の両方の符号を反転します。エンドの解決にはジオメトリを計測したクリップを使います。打球時刻は打球の `clipId` が示すクリップの秒単位です。着地の座標を取得できても、判定する根拠がなければ `landing.call` は `unknown` です。代表着地点で判定できる場合は `landing.practicalCall` と `landing.practicalSources` に値と根拠を返します。

| 理由 | 座標を返せない条件 |
|---|---|
| `court_end_input_unregistered` | 試合の sequence に保存された C16 の SHA-256 が未登録 |
| `team_end_unresolved` | その打球の物理エンドと A/B を結び付ける根拠がない |
| `conflicting_team_ends` | ペア割当や sequence の根拠でエンドが一致しない |
| `c16_end_ambiguous`、`c16_end_missing` | C16 のエンドが曖昧か欠測 |
| `c16_point_unmatched`、`c16_opening_held`、`c16_team_alignment_unresolved` | C16 と保存済みの点または A/B の対応を確認できない |
| `shot_geometry_missing`、`contact_coordinates_missing`、`landing_coordinates_missing`、S4 の着地欠測理由 | エンドは解決したが位置が保存されていない |

打点と着地点それぞれの `*MissingReason` に理由を返します。未解決の得点・ゲーム番号・役割・時刻範囲は `null` になります。試合日と会場は analytics の試合スコープに保存されていない場合 `null` です。`importedAt` は試合スコープを analytics DB に取り込んだ時刻（`match_contexts.created_at`）で、同じ入力の再取り込みでは変わりません。`players` と `pairs` は global player ID 由来で仮名フラグを持ちます。ペアへの A/B の割当が不明でも、分かっているメンバーは一覧に残ります。

### ショット別・エリア別

`GET /v0/matches/{id}/shots` はサーブ以外の分析用ショットを ID 順で返します。`stroke=forehand&zone=baseline&side=A` では、指定した条件をすべて満たすショットを選べます。`offset` の既定値は0、`limit` の既定値は100、上限は500です。`total` は条件に該当した件数、`coverage` は絞り込み前の試合全体の件数と欠測理由です。`generation` で試合詳細と同じ指標世代かを確認できます。対応する点が見つかった行は `pointId` からポイント API を参照できます。

試合 API の `metrics` に、得点側ごとの `shot.miss_rate`、`shot.net_error_rate`、`shot.out_long_rate`、`shot.out_wide_rate`、`shot.out_both_rate`、`shot.mean_speed`、`shot.mean_contact_height` が含まれます。条件キーは `stroke=forehand`、`zone=baseline`、`stroke=forehand&zone=baseline` の形式です。値と判定の根拠を保存済みのセルから返します。条件は `evidence.filters.bins`、エリアの版は `evidence.binVersion` にあります。 [区分と集計の定義](../../tennis_scene/analytics/README.md#stroke-and-contact-zone-analysis)

各行の `practicalOutcome` にミス率に使う結果と根拠が入ります。 `zone` と `zoneMissingReason` には厳格な判定、`practicalZone` には実用集計と `zone` フィルタが使うエリアが入ります。`outcome.kind` は人手確定の結果を `confirmed`、S4 などの参考判定を `reference`、保留を `unavailable` で返します。`outcome.source` は採用した判定経路です。結果が不明な場合や、結果に依存する根拠で判定可能な母数から外れる場合は `outcome.holdReason` に理由が入ります。`hitter.side` は集計や `side` フィルタと同じ打球単位の得点側で、根拠の欠測や矛盾がある場合は `null` です。

`ShotTrajectory` の `segments` は `[t, x, y, z]` の連続区間の配列です。時刻は打点からの秒、位置は m で、打点・着地点と同じくネットが Y=0、ペア A が負の Y 側です。`input` にシーンの版・SHA-256 とジオメトリの版を返します。`sourceKind` で推定点を含む軌道が分かります。軌道を返せない場合の理由は `trajectoryMissingReason`、エリアを返せない理由は `zoneMissingReason` にあります。

## サーブ分析

`GET /v0/matches/{id}/serves` は、認可された試合のサーブ行と指標を返します。`serveSide` は `deuce` または `ad`、`pointOutcome` はサーバーから見た `won` または `lost` です。打点窓でサイドが一意に決まらない場合やスコアと食い違う場合は `serveSide` が `null` になり、`evidence` にスコアと打点の判定をそれぞれ残します。サーブ番号、種類、イン／フォルト／レット、コース、球速、軌道の欠測理由は該当する `*MissingReason` で確認できます。

`outcome` はイン／フォルト／レットの結果と確度を `result`、`kind`、`source`、`holdReason` で返します。確かなレット注釈で結果が決まった場合、`source` は `annotated_service_let` で、`evidence.resultEventIds` から根拠にたどれます。

`practicalPopulation.firstServe` は、そのサーブを1stサーブの確率（実用集計の `serve.first_in_rate`）に数えた選手と結果です。1ポイントで最大1行に入り、選手ごとの本数は保存済みのセルの分母・分子と一致します。`serveNumber` は観測した番号なので、`1` でも数えないことがあります（番号の根拠が使えない、結果が分からない、同じポイントの1stサーブの結果が食い違うなど）。

`practicalCourse` は番号・判定領域・競合を確認した代表着地をコースに割り当てた値です。推定着地や代表値を使った根拠は `practicalCourseSources` に入ります。`course` と `courseMissingReason` に従来の厳格な観測を保持します。

`trajectory` はショット分析と共通の `ShotTrajectory` です。`landing` は同じ座標系なので、着地の印に使えます。`metrics` は通常の試合 API と同じ世代の保存済みセルです。条件は `serve_side=deuce&point_outcome=won` の形式で、内訳では `&serve_type=serve_overhead` または `&serve_course=t` が続きます。`metrics` の `side` はサーバーのペア A/B を表します。 [集計と保留条件](../../tennis_scene/analytics/README.md#serve-analysis-by-court-side-and-point-result)

## 選手の位置

`GET /v0/matches/{id}/positions?phase=serve_contact&outcome=won&side=A`
は、ペアAが得点したポイントのサーブ打点時におけるペアAの選手位置を返します。
`phase` は `serve_contact`、`shot_contact`（サーブ以外）、`point_end` です。
`outcome` は選手側から見た `won` / `lost` です。`side`、`pointId`、`playerId` も指定でき、
複数の条件は AND になります。`offset` は既定0、`limit` は既定100・最大500です。
`total` はページング前の該当行数で、`coverage` は試合全体の位置・勝敗・ゾーンの欠測内訳です。
`coverage.unassignedByReason` は A/B の所属を判定できない元の行を、理由ごとに1行ずつ数えます。
閲覧権限と集計入力の鮮度を試合詳細と同じ規則で照合します。
空ページでも `generation` を返します。複数のページを使う場合は、各ページの `generation` が
試合詳細の `source.generation` と一致することを確認してください。

行は `pointId` と、打点の場合の `shotId` で試合詳細に対応します。`position` の X・Y は m 単位で、
ネットが Y=0、ペアA側が負の Y です。`position`、`outcome`、`zone` が欠測の場合は対応する
`*MissingReason` を返します。位置の観測・有効性と時間の不確かさは `quality`、同一性・ペア・確定勝敗の根拠は
`evidence`、SceneResult の版と SHA-256 は `input` に入ります。`reviewed_sequence` の範囲外、
または該当入力の位置を抽出していない試合では、空の応答に `unavailableReason` を付けます。

最善推定でエリア集計に使う選手・ペア・得失点・ゾーンが観測と異なる行には、照合用の `zonePopulation` を付けます。プレー外の打点を集計から外した場合は `"outside_play"` です。行の絞り込み、`coverage` と図に描く座標は観測に基づきます。

試合詳細の `metrics[]` に A/B 別の `position.zone_share` を返します。勝敗が確定した各局面で
`candidateCount` は片側2枠を数えます。ゾーンが分かった枠が分母となり、残りは
`unknownCount` です。`condition` は
`phase=serve_contact&outcome=won&zone=net_to_service_line` の形式です。定義は
[analytics の位置抽出手順](../../tennis_scene/analytics/README.md#sample-player-positions-in-a-reviewed-sequence)を参照してください。

## 打点の姿勢

`GET /v0/matches/{id}/shot-poses?playerId=b1&stroke=forehand&outcome=miss` は、
analytics が保存した `shot_pose.v1` の行を返します。`playerId`・`stroke`・`outcome`
（`success` / `miss` / `held`）は AND で絞り込み、`offset` は既定0、`limit` は既定100・最大500です。
`total` は絞り込み後の行数です。`coverage` と `groups` は絞り込みとページングの前の試合全体の値で、
全ページで同じです。行の `shotId` は `/shots` と試合詳細のショット ID（`s-<ball_events.id>`）です。

| 項目 | 内容 |
|---|---|
| `trunkLean`・`kneeFlexion` | `valueDeg` か `missingReason` の一方。窓の被覆率 `windowCoverage` と、打点幅内での最大変化 `timingSpreadDeg` |
| `outcome` | `group`、根拠 `basis`、ミスの種類 `missKind`、保留理由 `heldReason`、確認経路・出典・GT ラベル |
| `contactForm` | 当てはめた打点時刻での、球の高さ `heightM`、腰から見た前後 `frontM`（ネット側が正）と左右 `sideM` の距離、腰の速さ `speedMps` とネット向きの成分 `forwardSpeedMps`。図に使う球・腰の位置と速度も返す。サーブでは腰の速さが信頼できないので、速さと速度を `null` にして `speedMissingReason` に理由を返す |
| `contactFormMissingReason` | `contactForm` が `null` の理由。打点の当てはめがない打球を、注釈フレームの値で補わない |
| `poseMissingReason` | 打者のスロットや打点の同一性が決まらず、姿勢を測れない理由 |
| `sequenceMissingReason` | 骨格を描けない理由。`null` なら詳細に骨格がある。姿勢がなければ `poseMissingReason` と同じ値 |
| `groups[]` | 選手×ショット種別×成功/ミス。ミスは種類別の行も持つ。各特徴の件数・ポイント数・分位点・欠測内訳・代表ショット |

`groups[].trunkLean.distribution`（第1四分位・中央値・第3四分位）は、値のある打球が
`definition.minDistributionShots`（5）本以上かつ `definition.minDistributionPoints`（5）ポイント以上の
ときだけ返し、それ以外は `distributionHoldReason` を付けます。`exampleShotId` は骨格を保存した打球のうち
中央値に最も近いものです（同値はショット ID の小さい方）。分位点は NumPy の線形補間です。
`outcome=held` の行・選手やショット種別が決まらない行は要約に入りません。

詳細の `sequence.frames[].t` は打点フレームからの秒数で、連続フレームです。`joints` は
COCO17 の17点で、3D の有効性・同一人物・2視点以上の再投影支持を満たさない関節は `null` です。
X・Y は `/shots` の軌道と同じ向き（ネットが Y=0、ペアA側が負の Y）、Z は高さで、単位は m です。
`sequence` は `shot.sequenceMissingReason` が `null` のときだけ返ります。フロントエンドは
`lib/contract/shot-pose.ts` の `shotPoseSequence` で 3D 表示の `PoseSequence` に変換します。

姿勢は `reviewed_sequence` の試合だけにあり、それ以外では `unavailableReason` が
`reviewed_sequence_required`、未抽出なら `shot_pose_requires_extraction` です。
抽出結果は指標の生成世代に含めず、統計と同じ入力から計算した SHA-256 で行を選びます。
入力が変わると古い行は返りません。閲覧権限と `409 metrics_stale` の判定は試合詳細と同じです。
`contactForm` は保存せず、保存済みの打点と骨格から読み取り時に計算します（`contactFormVersion`）。
定義と抽出手順は analytics の [姿勢抽出](../../tennis_scene/analytics/README.md#measure-hitter-posture-at-shot-contacts) と [打点の位置](../../tennis_scene/analytics/README.md#measure-where-the-ball-was-met) を参照してください。

## 体の動きの再生

`points/{point_id}/motion` は1ポイントが入ったクリップの全フレーム、`shot-motions` は選手と球種を
1つずつ指定した打球の打点前1.2秒〜後0.6秒を返します。どちらも、保存済みの `body_motion.v1` を切り出したものです。

| 項目 | 内容 |
|---|---|
| `payload` | zlib で圧縮したブロックを base64 にした文字列。並びは [`body_motion.py`](../../tennis_scene/analytics/body_motion.py) が正本 |
| `tracks[].body`・`shots[].body` | スロットごとの体の倍率 `scale` と、親関節からの骨のずれ `jointOffsets`（m）。クリップ全体で体を配置できなかったスロットは `null` |
| `tracks[].people[]` | そのスロットに映っている選手とペアの、フレーム範囲（終わりは含まない） |
| `halfTurn` | `true` なら、座標を Z 軸まわりに180°回すと `/shots` と同じ向き（ペアA側が負の Y）になる |
| `shots[].contactIndex` | 窓の先頭から数えた打点。小数を含む。`contactTimeSource` が `fit` なら当てはめた時刻、`annotation` なら注釈フレーム |
| `missingReason`・`missingReasonByShot` | 動きを返せない理由。未抽出は `body_motion_requires_extraction`、窓に体がなければ `body_not_placed` |
| `unavailableReason` | `shot-motions` だけにあり、試合に打点の姿勢がない理由。値は `shot-poses` と同じ。`null` で `shots` が空なら、その選手はその球種を打っていない |

`shot-motions` の `payload` は、`shots` と同じ順に並べた1人分のブロックを1つの zlib ストリームにまとめたものです。
ポイント内の打点が指すペアAのエンドが食い違うときは、向きを決めずに `conflicting_team_ends` を返します。
打点を含む identity 区間の外では、同じスロットに別の人が映り得るので、窓を区間の端で切ります。
値は推定値で、`mask` が 0 のフレームには体がありません。補間はしません。
抽出手順は [analytics の動きの保存](../../tennis_scene/analytics/README.md#store-the-replay-motion-of-the-bodies) を参照してください。

## 契約と検証

レスポンス型の変更後はリポジトリルートから `.venv/bin/python -m src.tennis_web.backend` で [OpenAPI](openapi.json) を生成し、`frontend` で `npm run openapi:generate` を実行します。Pythonテストは API とOpenAPIを照合し、`npm test` は生成したTypeScript型の更新漏れを検出します。

```bash
bash .agents/ops/pytest_locked.sh -n 0 -m 'not postgres' src/tennis_web/tests
CI_REQUIRE_POSTGRES=1 bash .agents/ops/pytest_locked.sh -n 0 -m postgres src/tennis_web/tests
```

PostgreSQL の結合テストは `DATABASE_URL` に指定した使い捨てのテスト用 DB に一時スキーマを作成します。実行方針は [CI とローカル実行](../../../tests/README.md#ci-とローカル実行)、試合の全セルの照合は [開発用 DB の手順](../deployment/README.md#試合の全セルの照合) を参照してください。
