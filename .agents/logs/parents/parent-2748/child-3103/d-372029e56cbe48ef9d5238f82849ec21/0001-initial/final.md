#3103 の実装を `codex/parent-2748-issue-3103-primary` にコミットしました。HEAD は `e5a9c47579c0ff891a9ab9230ff439b4df9985cd` です。push 前の規約テストをローカルジョブで実行中です。通過確認後に push し、PR 作成は親へ引き継ぎます。

**親への確認事項は、ソフトテニスのロングマッチで次セットを始めるときのサービス権とコートの側です。** JSTA 第19～21条でセットの得点規則を確認しました。第34条と公開資料からは、試合が続くセット境界での割り当てを確定できませんでした。得点計算は実装し、次セットへの状態遷移は `UnverifiedRule` で保留します。共同最適化でこの形式を扱うには、その境界に適用する公式資料が必要です。 [JSTA競技規則](https://saga-sta.com/wp-content/uploads/2022/04/%EF%BD%BF%EF%BE%8C%EF%BE%84%EF%BE%83%EF%BE%86%EF%BD%BD%EF%BE%8A%EF%BE%9D%EF%BE%84%EF%BE%9E%EF%BE%8C%EF%BE%9E%EF%BD%AF%EF%BD%B821%E6%94%B9%E8%A8%8222%E4%BF%AE%E6%AD%A3%E4%BD%90%E8%B3%80%E7%9C%8C%E7%89%88.pdf#page=10)

### 受入条件

| 条件 | 状態 |
|---|---|
| 変更前の監査 | 実装前に完了。下表と `outputs/issue-3103/audit-and-test-plan.md` に記録済み。PR 本文への転記が残っています。 |
| 設定・版・初期候補 | 実装済み。`MatchSetup` に種目と初期仮説を渡し、スコアごとにサーブ権・エンド・選手順の相関を保持します。不明な値とデュースで失われる位相は候補として展開します。設定と遷移の使い方を `src/utils/README.md` に記載しました。 |
| 合法遷移と拒否 | 21件の単体テストが通過。両競技のシングルス・ダブルス、ファイナルゲーム・タイブレーク、個人のサービス順、エンド交替、レット、矛盾と試合終了後の拒否を検証しました。硬式のゲームマッチは ITF Appendix VIII の1タイブレーク形式です。ソフトの非終端セット境界は上記の確認待ちです。 |
| 既存出力 | C3・C4・統計の回帰テストが通過。明治4cam の9ゲーム・ダブルスでは、確認済み69点の Clip Studio 表示、C4 候補レコード、統計の得点機会が変更前とバイト単位で一致しました。新しい遷移でも69点の A/B サーブ側と得点前後のスコアが一致し、ゲーム4–5で終了しました。個人サービス順は複数候補のままです。 |

プロファイルは `jsta-2021.v1` と `itf-2026.v1` です。JSTA は第18～21条、第25～29条、第33～34条、第38条とシングルス第1・4・5条、ITF は Rules 5–10、14、17、19–24 と Appendix VI・VIII を実装箇所に対応づけました。 [JSTA審判資料](https://jsta.or.jp/judge_tech/) · [ITF Rules of Tennis 2026](https://www.itftennis.com/media/7221/2026-rules-of-tennis-english.pdf)

### 変更前の監査

| 対象 | 入出力・停止条件・不足 |
|---|---|
| `tennis_scoring.py`、`MatchSettings` | 勝者と正規化カウントから次の得点と A/B のサーブ側を算出。得点目標と交替を競技別に直書きし、規則の版、種目、選手順、エンド、試行を保持していませんでした。 |
| Clip Studio `score_chain.py` | 保存されたクリップを時刻順に連鎖。未入力・勝者不明・複数点・矛盾で切れ、明示アンカーで再開します。非ポイントは通過し、候補は保持しません。 |
| C3 `rules.py`、`auto_point.py`、`inputs.py` | 3D球と接触・coverage から区間ごとの試行、勝者側、終了原因と根拠を出します。開始や接触順、再試行、終端の根拠が不足すると保留します。observed の分割は4秒の間隔と候補サーブに依存し、試合全体のサービス順は参照しません。 |
| C4 `scoring.py`、`score_candidates.py`、`auto_score.py` | 確定勝者の経路は欠測・矛盾で止まり、アンカー方針に応じて再開します。候補経路は勝者不明で両側に分岐し、同じ状態を合流させ、受理した区間内を逆順で絞ります。observed の構造欠損・矛盾・初期値不足・候補上限で後続を停止します。 |
| `analytics/profiles.py` と統計 | コート寸法のプロファイルと競技規則は別契約でした。統計に規則の別デコーダがあり、C4 にエンド交替の別計算がありました。 |

旧 `SoftTennisRules`[local path]`TennisRules`、Clip Studio の `Position`、C4 のエンド交替計算、統計の別デコーダ、C3 の試行番号更新を共通実装へ移しました。

検証はスコア・Clip Studio・analytics 433件、比較・統計・Auto 入力77件、PostgreSQL 17 の Auto・確定台帳10件が通過しました。pre-commit の Ruff と mypy も通過済みです。規約テストは初回が77.61秒で実行中だったため終了させ、同じ HEAD でローカルジョブとして起動し直しました。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261201T092712Z_984cbf6639c2_issue-3103-prepush"]}}