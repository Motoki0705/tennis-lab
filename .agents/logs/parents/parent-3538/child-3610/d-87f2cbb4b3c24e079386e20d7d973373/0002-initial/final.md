#3610 のサーブ分析を実装し、V6 で照合しました。サーブ API は人手確定の勝敗、サーブごとの根拠と保留理由、#3590 と共通の3D軌道を返します。コースは対角のサービスボックスの横幅を三等分しました。[API 契約](https://github.com/Motoki0705/tennis-lab/issues/3610#issuecomment-7438428115)

- V6 の69ポイント・94サーブを確認しました。デュースは得点21・失点25、アドは得点15・失点26で、サイド未確定は7件でした。
- 第1・第2サーブは71・17件、番号未確定は6件でした。オーバー・アンダーは78・15件、種類未確定は1件でした。イン65・フォルト16・レット4件で、結果未確定は9件でした。
- サーブ指標48セルは `metrics generate` と API で全件一致しました。軌道は91件を取得し、3件は打点座標または連続サンプルの不足で保留しました。[V6 照合結果](https://github.com/Motoki0705/tennis-lab/blob/6fd965640d39881751d8f4ba256f3174412f0f16/outputs/serve-3610/v6/serve-api.json)
- 単体・契約157件、PostgreSQL・HTTP 5件、フロントエンド単体13件と型検査、pre-commit が通りました。専用 DB で実行し、共有 Web 開発 DB と研究用 DB のコンテナ状態・マウントは前後で一致しました。比較対象のうち #3590 のテスト用コンテナ1件は、別作業の片付けで削除されていました。

ブランチは `codex/parent-3538-issue-3610-primary`、HEAD は `6fd965640d39881751d8f4ba256f3174412f0f16` です。push 前の規約テスト290件を実行中です。成功結果を受け取ったターンで push し、[#3626](https://github.com/Motoki0705/tennis-lab/pull/3626) のブランチをベースに ready PR を作成します。[PR 本文案](https://github.com/Motoki0705/tennis-lab/blob/6fd965640d39881751d8f4ba256f3174412f0f16/outputs/serve-3610/pr-body.md)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T132923Z_f841aadd7da8_prepush-3610-release"]}}