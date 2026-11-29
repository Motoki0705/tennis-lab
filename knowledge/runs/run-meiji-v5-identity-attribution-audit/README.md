# 明治V5のペア・サーブ試行・打球帰属監査

明治4カメラの凍結 V4 を ingest し、S2 の打者推定330件を保存した。SceneResult v5 と選手同一性サイドカーを追加して PostgreSQL 17.12 で69クリップを監査した。選手同一性は独立4視点 GT、試合設定と得点チームは確認済みの `projects.json` を使用した。監査に手動サーブ補足は設定していない。入力の SHA-256 とクリップ別の件数は [監査結果](metrics.json) に収録した。

## train/val での閾値選定

58クリップ38,698フレームで、ネット面からの距離0.15/0.35/0.70 mと連続時間0.10/0.25/0.50秒の9通りを比較した。全条件でペア側の誤りは0で、certain の77サーブ中73件の元フレームがペア確定区間に入った。距離0.35 m・時間0.25秒では35,581フレームを採用した。短い飛び値やネット面付近の曖昧な根拠を除外するため、最短条件に比べて23フレームの観測を見送った。1区間が1フレームだけで確定しないよう、最少2フレームも要求する。実装の A/B アンカーは元フレームの前後の注釈時刻幅まで同じ区間に含むことを要求する。閾値の比較にはtestクリップを使用していない。

## 固定条件での全クリップ監査

| Split | クリップ確定 | ペアとコート側が独立GTに一致した区間 | 確定フレーム | 保留フレーム |
|---|---:|---:|---:|---:|
| train | 47 / 47 | 160 / 160 | 27,104 | 2,499 |
| val | 11 / 11 | 36 / 36 | 8,477 | 618 |
| test | 11 / 11 | 42 / 42 | 6,759 | 771 |
| 全体 | 69 / 69 | 238 / 238 | 42,340 | 3,888 |

238区間は片側のペアを1件として数えた。確定フレームはコート両側のペアが揃ったフレームを1件とする。保留は人数不足3,797フレーム、最少連続時間未達91フレーム。clip_062の混合トラックを2区間として保存し、同一性の277行の内訳は確定トラック275行と混合トラック区間2行だった。

確認済みサーバーとV4サーブのコート側から79件のアンカーが成立し、独立ラベルのペア側と一致した。78件にS2の個人打者の裏付けがある。別途、独立映像で打者を確認したvalのサーブ18件とtestの16件で、打者のGTペアと得点チームが全件一致した。Aは player_02・player_04、Bは player_01・player_03。独立ラベルが示すコートチェンジ7か所で、両ペアのキーとA/Bを保ったままコート側が反転した。15件の候補を保留した。安定ペア区間外6件、サーブ側未確認1件、先行ラリーとの点文脈の矛盾2件、試行間を説明できない6件だった。clip_026 の e001 と e031 は同じ点への対応が確認できず、保留した。

94件のサーブ試行は in 61、fault 6、let 3、unknown 24。番号は1st 3、2nd 4、unknown 87。番号保留の内訳は初期状態や遷移の根拠不足79件、先行ラリーとの点文脈の矛盾2件、試行間を説明できない6件。結果保留は明示結果なし12件、観測欠け・不確実7件、合法サーブの根拠不足2件、先行ラリーとの矛盾2件、サーブ自体が不確実1件。両番号のフォルトが確認できたポイントは0件。これは明示ラベルと確認済み文脈からの抽出件数で、独立した試行結果の正解率は今回の監査対象外。

採用打球330件のうち321件で個人、302件でペアとA/Bを取得できた。保留28件は打者未確定9件、人数不足17件、最少区間不足2件。レビュー修正前の集計と比べ、ペア側の確定・保留、コートチェンジ、打球帰属、試行の総数と結果の件数は一致した。アンカーが86件から79件に変わり、試行番号の保留は81件から87件に増えた。評価対象は同一試合の69クリップ。multiview-v6実データの評価は #2882 の公開後に行う。

## 再現

リポジトリルートで、新しいPostgreSQLデータベースに [analytics の ingest と hitter](../../../src/tennis_scene/analytics/README.md) を実行する。下の `ingest_run_id` と `owner_team_id` は実際のIDを設定し、`identity_manifest_sha256` には [監査結果](metrics.json) にある `input_sha256.v5_manifest` を指定する。

```bash
meiji=data/tennis_multiview/processed/meiji_4cam
cli=(.venv/bin/python -m src.tennis_scene.analytics)
"${cli[@]}" db upgrade
"${cli[@]}" identity --benchmark "$meiji/benchmarks/multiview-v5" \
  --manifest-sha256 "$identity_manifest_sha256" --ingest-run "$ingest_run_id" \
  --owner-team "$owner_team_id" > outputs/s3-audit-report.json
"${cli[@]}" export --ingest-run "$ingest_run_id" --owner-team "$owner_team_id" \
  > outputs/s3-audit-export.json

.venv/bin/python knowledge/runs/run-meiji-v5-identity-attribution-audit/audit.py \
  --v5-root "$meiji/benchmarks/multiview-v5" --projects "$meiji/projects.json" \
  --report outputs/s3-audit-report.json --export outputs/s3-audit-export.json
```
