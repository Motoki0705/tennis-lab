# Tennis Web API

[開発用 DB の構築と API 起動](../deployment/README.md#開発用-postgresql-17) を参照してください。

| GET | 応答 |
|---|---|
| `/healthz` | analytics のスキーマに到達できれば `200`、DB 読み取りに失敗すれば `503` |
| `/v0/matches` | 保存済みの有効な集計があるソフトテニスの試合概要の配列 |
| `/v0/matches/{id}` | 試合概要、ゲーム・ポイント・ショット、指標定義・全セル。対象の試合がなければ `404` |

試合 ID は `m-<match_contexts.id>` です。所有チーム、取り込みや推定条件が異なる同名試合を一意に参照でき、同じ開発用 DB 内で安定します。別 DB への取り込みでは DB の ID が変わる場合があります。認証と公開用の ID は Web スキーマの段階で扱います。

各試合は未アーカイブの最大 snapshot ID が属する generation を参照します。所有チームと試合一致を条件に、その generation の全セルを取得します。ポイントとショットは同じトランザクションで、スナップショットに記録された input policy を指定して analytics の scoped export と点・打球の根拠照会を使って取得します。`annotated_sequence` では入力の fingerprint も照合します。保存データと契約が食い違うときは `500` を返し、サーバーログに原因を記録します。

`TENNIS_WEB_DATABASE_URL` で Web 専用の接続先を指定してください。接続時に `default_transaction_read_only=on` を指定し、各リクエストで `REPEATABLE READ` を使います。開発用の接続ユーザーはテーブルの `SELECT` 権限を持ちます。API はループバックからの開発用です。

## 指標の値

次の規則は [snapshots.py](snapshots.py) にあります。coverage は判定可能な母集団の状態を表し、estimate kind は入力や推定方法による値の性質を表します。

| 保存された coverage | 保存された estimate kind と値 | API の値 |
|---|---|---|
| `complete` | `exact`、値あり | `confirmed`。保存値、分子、分母。結果に依存して除外された候補がある場合は `reference` |
| `complete` | `reference`、値あり | `reference`。推定種別を保持し、保存値、分子、分母、未判定数を返す |
| `partial` | `exact` または `reference`、値あり | `reference`。判定できた分の保存値、分子、分母、未判定数 |
| `complete`、`partial`、`unavailable` | `bounds`、上下限あり | `interval`。`[0, 1]` も含め保存された上下限を返す。保存された点推定が空のため `reference` は `null` |
| `unavailable` | `unavailable`、値と上下限が空 | `unavailable`。保存された未判定・除外理由か、分母が空であることを示す `no_resolved_observations` |

未知の状態と不整合な組み合わせはエラーになります。`MetricCell.evidence` に snapshot ID、対象、フィルタ、定義の bin 版、元の推定種別、母集団・分子・分母・理由別の件数を保持します。`unresolved` は `unknown_count` に、推定の勝敗など結果に依存して除外された保存済みの件数を加えた値です。区間の上下限と参考値は保存値を使います。`snapshotId` は analytics の `metrics evidence --id` で照会できます。

`pointEndings` は確定した勝者と終了原因を持つ保存済みの点だけをペア別に数えます。analytics の `point.terminal_cause_count` は推定した終了原因も対象に含めるため、Web 用の内訳は canonical point の保存済み確定スコアと、レビュー済み、V4 の確かな記録、高信頼度の outcome GT のいずれかで裏付けられた原因から作ります。推定・不明の点は `excludedPoints` に数え、対象になる点がゼロの試合では `lost` を `null` にします。

## ショットと欠測

保存済みの sequence で一意に支持されたエンドと、打点フレームの S3 ペア割当を読みます。`TENNIS_WEB_C16_PLAYER` を設定した試合では、sequence の入力 SHA-256 と一致する C16 から、同じクリップの開始サーブに対応する点の `resolved` な両ペアのエンドも使います。`legacy` の初期 A/B が双方とも未設定の場合は、C16 の開始時の選手名簿で表示上の A/B を定めます。`bounded_single_point` では同じ開始サーブの測定または保存済みのペア割当で C16 のラベルをそろえます。座標の根拠は `courtEndSource` の `match_sequence`、`pair_assignment`、`c16_player_observations` で確認できます。

ペア A が元の正の Y 側にいるときは、打点と着地点を 180 度回転して X と Y の両方の符号を反転します。エンドの解決にはジオメトリを計測したクリップを使います。打球時刻は `clipId` が示すクリップの秒単位です。着地の座標を取得できても、判定する根拠がなければ `landing.call` は `unknown` です。

| 理由 | 座標を返せない条件 |
|---|---|
| `team_end_unresolved` | その打球の物理エンドと A/B を結び付ける根拠がない |
| `conflicting_team_ends` | ペア割当や sequence の根拠でエンドが一致しない |
| `c16_end_ambiguous`、`c16_end_missing` | C16 のエンドが曖昧か欠測 |
| `c16_point_unmatched`、`c16_opening_held`、`c16_team_alignment_unresolved` | C16 と保存済みの点または A/B の対応を確認できない |
| `shot_geometry_missing`、`contact_coordinates_missing`、`landing_coordinates_missing`、S4 の着地欠測理由 | エンドは解決したが位置が保存されていない |

打点と着地点それぞれの `*MissingReason` に理由を返します。未解決の得点・ゲーム番号・役割・時刻範囲は `null` になります。V6 の試合日と会場は analytics の試合スコープに保存されていないため `null` です。`players` と `pairs` は global player ID 由来で仮名フラグを持ちます。ペアへの A/B の割当が不明でも、分かっているメンバーは一覧に残ります。映像の利用可否は `false`、`insights` は空配列です。

## 契約と検証

レスポンス型の変更後はリポジトリルートから `.venv/bin/python -m src.tennis_web.backend` で [OpenAPI](openapi.json) を生成します。

```bash
.venv/bin/python -m pytest -n 0 -m 'not postgres' src/tennis_web/tests
CI_REQUIRE_POSTGRES=1 .venv/bin/python -m pytest -n 0 -m postgres src/tennis_web/tests
```

PostgreSQL の結合テストは `DATABASE_URL` に指定されたテスト用 DB に一時スキーマを作成します。CI は PostgreSQL 17 サービス上で小さな analytics fixture を取り込みます。V6 全セルのローカル照合は [開発用 DB の手順](../deployment/README.md#v6-全セルの照合) にあります。
