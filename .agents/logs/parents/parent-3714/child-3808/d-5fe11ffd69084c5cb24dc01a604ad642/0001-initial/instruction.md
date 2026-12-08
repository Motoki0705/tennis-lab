# #3808 の実装

子 issue #3808 の本文のとおりに行う。issue を書いた後に決まったことを先に書く。

## 前提の更新

- マージ済み: #3801（ペアの欠落）、#3798（得点をクリップ全体から決める）、#3802（打点と着弾点の当てはめ）、#3752（統計の採否を台帳に一本化）、#3806（ラベルなしのイベント列: バウンドの `certain` と、ラケット接触の重複の統合）、#3773（保留の由来 `hold_origin`）。この指示を受け取った時点の main を基準にする。
- **再取り込みのスクリプト**: #3773 が `scripts/prepare_meiji_v6_analytics.sh` を main に入れた。これを使う（別の取り込み手順を作らない）。足りない段があれば、このスクリプトを直す。
- **専用 DB**: 既存の `tennis-lab-3714-v6`（55616）と `tennis-lab-3714-audit-v6`（55618）は、改善前の規則で作った行を持つ比較の基準で、読み取り専用のまま残す。改善後の行は、所有者ラベル `parent-3714` の新しいコンテナに作る。#3773 の作業用コンテナ（`tennis-lab-3714-3773-v6-native` など）は、main の最終の規則で作ったものではないので、再利用せずに作り直す。
- **本文の「1. 接続」**: #3815 の正式レビューの修正で、クリップ全体の判定は当てはめ後の幾何を読むようになった。生のフレーム値で余白を判定する経路が残っているかを確かめ、残っていれば置き換え、残っていなければ該当コードの場所を示して「残っていない」と報告する。
- **ライン判定の確定数**: #3802 で、旧版の162件に対して161件（誤り0件）を親が受け入れた。再計測で数が変わる場合は報告する。
- **val の扱い**: #3802 と #3806 で、val は方式の決定に使われた（開発データ）。前後比較の表では train と val を分けて出すが、val を「独立した確認」と書かない。独立した確認は、親が行う1回限りの test 採点に残る。**test の正誤は見ない**（件数だけ）。

## 前後比較の出力の形

親が前後比較のアーティファクトを作る。次の形の JSON を1つ出す（`before_after.json`）。「前」は改善前の固定出力（#3718・#3737・#3754 の記録と、既存の専用 DB）、「後」は今回の再生成。数えられない項目は、黙って省かずに `null` と理由を入れる。

```json
{
  "schema": "parent3714_before_after.v1",
  "before": {"commit": "…", "description": "…"},
  "after": {"commit": "…", "description": "…"},
  "configurations": {
    "reviewed_sequence": {
      "facts": [
        {"kind": "point_winner", "split": "train",
         "before": {"confirmed": 0, "held": 0},
         "after": {"confirmed": 0, "held": 0},
         "confirmed_checked": {"before": {"evaluated": 0, "wrong": 0}, "after": {"evaluated": 0, "wrong": 0}}}
      ],
      "hold_reasons": [
        {"kind": "point_winner", "reason": "near_line", "split": "train", "before": 0, "after": 0}
      ],
      "hold_origins": [
        {"kind": "point_winner", "reason": "multiple_candidates", "upstream": "near_line", "split": "train", "after": 0}
      ],
      "points": [
        {"clip": "clip_000", "split": "train",
         "before": {"local_winner": true, "local_hold": null, "series_winner": true},
         "after": {"local_winner": true, "local_hold": null, "series_winner": true},
         "after_check": "correct"}
      ],
      "readings": {"strict": {"before": 0, "after": 0}, "teacher": {"before": 0, "after": 0}, "practical": {"before": 0, "after": 0}},
      "reading_checked": {"teacher": {"before": {"evaluated": 0, "wrong": 0}, "after": {"evaluated": 0, "wrong": 0}}},
      "policy_groups": [
        {"kind": "…", "reason": "…", "source": "…", "before": "relax", "after": "relax", "n_train_before": 0, "n_train_after": 0}
      ],
      "statistics": {
        "strict": {"before": {"value": 0, "interval": 0, "unavailable": 0}, "after": {"value": 0, "interval": 0, "unavailable": 0}, "changed": 0},
        "practical": {"before": {"value": 0, "interval": 0, "unavailable": 0}, "after": {"value": 0, "interval": 0, "unavailable": 0}, "changed": 0}
      },
      "qa": [
        {"question_type": "…", "split": "train", "before": 0, "after": 0, "after_checked": {"evaluated": 0, "wrong": 0}}
      ],
      "mismatches": [
        {"kind": "…", "clip": "…", "frame": 0, "split": "train", "value": "…", "reference": "…", "reference_source": "…", "new_in_after": true, "cause": "…"}
      ]
    },
    "annotated_sequence": {},
    "auto": {}
  }
}
```

- `points[].after_check` は、クリップ内で決まった勝者と得点台帳の照合で、`correct`・`wrong`・`reference_unresolved`・`held`・`not_scored`（test）のいずれか。test の点は `not_scored` にし、`before`・`after` の真偽だけを入れる。
- `confirmed_checked` と `mismatches` は train・val だけ。test の行には入れない。
- `mismatches` は、後の確定と独立な参照の不一致の全件。前にもあった不一致は `new_in_after: false`。
- `hold_origins` は、後の台帳の保留を、保留理由と上流の原因で数えたもの（#3773 の由来を使う）。
- 種類・理由のコードは、台帳の値をそのまま使う（日本語の表示名は親が付ける）。

これに加えて、保留の場面データ（`facts audit` の scenes。由来つき）を、3構成で書き出す。場所を報告に書く。

## 土台（共通）

- main は `771fa2820`（#3828 のマージ）以降。事実台帳は `src/tennis_scene/analytics/facts/`、方針は `facts/policy.py`、3つの読み出しは `facts/readings.py`、監査は `facts audit`。`db_qa` は台帳の教師の読み出しから生成される（#3754）。統計の採否は台帳の読み出しに一本化済み（#3752、PR #3799。`analytics_statistics.v19`、`ledger_practical.v2`。方針は統計モードを持ち、標準の V6 構築は方針の指定が必須）。
- 判定の改善のうち、マージ済みのもの:
  - #3801（PR #3809）: ペアとコート側の短い欠落をつなぐ（`identity/pairs.py`、`s3_court_pairs.v2`）。記録 `knowledge/runs/run-i3801-meiji-v6-court-pair-gaps/`。
  - #3798（PR #3815）: 得点をクリップ全体の観測から決める（`point_outcome/whole_clip.py`、`rules.py`、`evidence.py`、`flight_bounds.py`）。保留の予測は観測の重みで順位を付け、同点では予測を出さない。記録 `knowledge/runs/run-i3798-meiji-v6-whole-clip-outcomes/`。
  - #3802（PR #3811）: 打点と着弾点を3D軌道の当てはめで求める（`src/utils/physics/ball/localization.py`、`s4_geometry.v5`、`contact_zone.v2`、`s4_bins.v3`。ライン判定の誤差の幅は `quality` の `line_call_error_xy_m` など）。記録 `knowledge/runs/run-i3802-meiji-v6-trajectory-localization/`。
  - #3752 の記録: `knowledge/runs/run-i3752-meiji-v6-statistics-readings/`。
  - #3806（PR #3826）: ラベルなしのイベント列の補正（`analytics/contact_refinement.py`、producer `analytics.rule_contact_refinement.v2`）。物理バウンドに `certain` を付け、2視点以上の直接観測で裏付けられるラケット接触の重複だけを統合する。クリップ内で勝者が決まる点は増えていない（31点のまま）。記録 `knowledge/runs/run-i3806-meiji-v6-racket-contact-refinement/`。
  - #3773（PR #3828）: 保留の由来 `hold_origin`、原因別の監査、場面データの前後参照、`scripts/prepare_meiji_v6_analytics.sh`。記録 `knowledge/runs/run-i3773-meiji-v6-fact-hold-origins/`。
- 改善前の明治 V6 の固定出力（読み取り専用の比較基準）:
  - 監査と場面: `[local path]`（`reviewed_sequence-*.json`、`auto-*.json`）。
  - 方針と読み出し: `[local path]`。
  - サーブのやり直しの計測: `[local path]`（`report.md`、`contact-window/report.md`）。
  - knowledge: `knowledge/runs/run-i3718-meiji-v6-fact-hold-audit/`、`run-i3737-meiji-v6-fact-hold-policy/`、`run-i3754-meiji-v6-ledger-qa/`。新しい run はこれらを親にする。
- 専用 DB（所有者ラベル `parent-3714`。**行を変えない**。書き込みが要る検証は、同じラベルで別のコンテナを自分で作り、終わったら報告に名前を書く）:
  - `tennis-lab-3714-v6`（`127.0.0.1:55616`、DB `tennis_web_dev`、ユーザー `tennis_web_builder`）: reviewed_sequence。`owner_team_id=1`、`ingest_run_id=1`、`match_context_id=1`。
  - `tennis-lab-3714-audit-v6`（`127.0.0.1:55618/tennis_analytics`）: Auto は `match_context_id=1`、GT 参照は `2`。
- 本番 DB（`tennis-web-production-db`）と他の担当の `tennis-web-*` コンテナには触れない。
- 親の調査の全文: https://github.com/Motoki0705/tennis-lab/issues/3714#issuecomment-7486877474
- 親の試作（読み取り専用の参考。セッションの一時領域にあり、消える場合がある。本番のコードには使わない）: `[local path]`
  - `proto.py`: イベント列と保存済みの着弾判定だけで、最後のサーブから始まるラリーの終端から勝者を決める試作。train・val 58点で43点を決め、42点が一致（現行と併せて46点、誤り1＝clip_041）。
  - `points_r2.py`・`points_a.py`: 保留の点のイベント列と参照の一覧（reviewed、Auto）。
  - `fit.py`・`fit_eval.py`: 着弾の前後を2次式で当てはめて接地点を求める粗い試作と、イン・アウトが分かっている173件の着弾での余白の比較。根が見つからない場合が多く、精度の確認には使えない。考え方の参考。
  - `zone.py`: 打点ゾーンの保留と境界からの距離。
  - 入力の DB の表は `[local path]` に書き出してある。

## 進め方（共通）

- ブランチとワークツリーは親 CLI が用意したものを使う。PR は main を base にし、本文に `Closes #<子issue>` を書く。PR 本文は日本語。knowledge の記録は別の記録専用 PR（`Refs #<子issue>, #<実装PR>`）にする。
- PR CI は使わない。対象テスト、影響範囲の回帰、push 前の規約検査、Ruff、mypy を通してから push する。
- **誤りを増やさないことを優先する**。新しく確定した事実は、独立な参照がある限り train・val で全件照合する。不一致は保留に戻すか、参照側の誤りの根拠を示して親に返す。
- 規則の条件や閾値は train で決め、val で確かめる。**test split の正誤は見ない**（件数だけ）。1試合69点しかないので、個別の点に合わせた条件を足さない。条件は、物理かルールで説明できるものに限る。
- 静かなフォールバックを作らない。決められない場合は、理由を持つ保留にする。
- 意味のあるテストを設計してから書く（`tests/README.md`）。`src/utils` に置く部品は必須。
- 受入条件・範囲の変更が要ると判断したら、`needs_parent` で観測結果と必要な判断を返す。
