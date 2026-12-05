# #3523：採用した組み合わせ版 E012 を main に取り込む

研究 #3491 の最終 test で、組み合わせ版 E012 の採用が決まりました。この子 #3523 で、E012 を main の全試合 DP と統計経路に取り込みます。受入条件は #3523 の本文にあります。最初に読んでください。

## 根拠と入力

- 採用した実装：branch `codex/parent-3491-issue-3495-e002` の commit `d181425fe286e4f97dfaca7537799ee08d66fa56`（全部を有効にした設定）。
  - 最終 test では、`flight_gap_replay._infer_with_bounds` を全有効のまま呼び、`--clip-policy one_point_per_clip` を渡しました。
  - 定数：ε 0.12 m、`DETAILED_SERVICE_LINE_ERROR_M` 0.12 m、残差加速度の上限 800 m/s²、接触探索 ±3 フレーム、下向き加速度の上限 54.0 m/s²。
- 照合の正本（同じ branch の commit `d26b63f04d7f5d6cf07b2d0a332dcc09d41db03d`、記録 branch にも同じもの）：
  - test：`knowledge/reports/match-sequence-confirmation-final-test/candidate.json`（`SHA256SUMS` あり）
  - train・val：同じ branch の `outputs/e012/` と、val の記録 commit `d089e03916161aa6180b267b297486d752a52d5d`
- 研究記録：`knowledge/research/match-sequence-confirmation/`（記録 branch `codex/research-3491-records`）の E006〜E009・E011・E012・E014。

## 進め方

1. **設計を先に**：実験の差分（`git diff 8f0a000cd d181425fe -- src tests`）を読み、本番に入れる形を決めてください。
   - 実験だけの足場（再生スクリプト、変更ごとの切り替え、調査用のコード）は入れません。
   - 採用した挙動は、黙った既定値でなく、呼び出し側が選ぶ明示の設定として渡します（`terminal_mode` と同じ考え方）。条件を満たさないときは、理由をつけて保留します。
   - 定数は1か所にまとめ、出典（較正の方法と研究記録の実験 ID）をコメントに書きます。同じ値でも意味の違う定数（ε と `DETAILED_SERVICE_LINE_ERROR_M`）は別にします。
   - **固定記録（C18〜C23）の再現条件が変わる場合は、変える前に `needs_parent` で返してください。**
2. **実装とテスト**：各規則の単体テスト、設定を渡さない呼び出しがエラーになるテスト。
3. **再現**：本番の経路で、両モード・全14条件の train・val・test の採点を出し、E012 の保存済みの出力と、実行情報の欄を除いて一致することを SHA-256 で示してください。
   - これは採否の評価ではなく、同じ挙動であることの照合です。val・test の点の値は、照合のための比較だけに使い、新しい判断には使いません。
4. **統計の再生成**：C21（#3392、`knowledge/runs/run-i3392-match-sequence-analytics`）の統計経路で、主要チームスタッツを新しい DP で再生成し、旧版との差（点ごと、確定・保留の件数）を示してください。PostgreSQL のテストや実行が要る場合は、`uv.lock` で固定した版の依存を作業領域の外に展開し、`PYTHONPATH` で渡してください。**共有の `.venv` で `uv sync` を実行しないでください。**
5. PR を作り（本文は日本語、`Closes #3523`）、受入条件ごとの証拠を本文に書いてください。

## 条件

- 長い実行は `tl parent-local-jobs start` で独立ジョブにし、`waiting: local` で返してください。pytest は `-n 4` までにしてください。
- 判断が要ることが出たら、決めずに止めて `needs_parent` で返してください。
- 終わったら PR を ready にして、報告して `state: "done"` で返してください。CI の完了は待たなくてかまいません。
