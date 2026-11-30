# #2938 修正指示（PR #2977 の正式レビュー、major 2件）

PR #2977（HEAD `fc952d77`）と記録 PR #2978（HEAD `7530dcfc`）の正式レビューで、major が2件出ました。親はどちらも妥当と判断しました。両方を直し、検証と記録を更新してください。

## 最初に
- `git fetch origin` で、両 branch の最新を取り込みます。
- 記録 branch は、親が `7530dcfc` を push しています（下の major 2 の経緯を参照）。

## major 1: 複数のポイントやサーバーの矛盾が疑われる区間で、スコアが進む
- **指摘**
  - C3 の保留理由が `multiple_points_or_server_conflict` の区間と、その次の区間を、固定 HEAD の `reconstruct_auto_ledger` に渡しました。どちらも停止理由は `None` で、遷移がそれぞれ2件・4件生成されました。
  - `auto_score.py` の `_candidate_input` は、C3 の保留理由を観測欄に写すだけです。そのため、区間内のポイント数やサーバーに矛盾がある場合も、1点が成立した前提で A/B に分岐します。
  - #2978 の記録にも、`video_000/clip_035` で同じ理由のまま、停止なしで進んだ例が残っています。
- **親の判断**
  - 「1点の成立は分かっていて、勝者だけが不明」な場合と、「ポイント数やサーバーに矛盾がある」場合を区別します。
  - 前者は今のとおり、A/B の両方へ進めます。
  - 後者は、理由を保存して停止します。#2938 の「矛盾では理由を明示して停止し、黙って先へ進めない」に従うためです。
  - 停止の後の区間は、既存の契約どおり `score_chain_interrupted` にします。
  - 区別は、C3 が保存した保留理由の列挙で決めます。保留理由ごとに、どちらに当たるかを表で定義し、理由を書いてください。未知の保留理由は拒否します（黙って前者として扱いません）。
  - Auto には anchor がないので、停止の後はその試合の残りが中断されます。その結果、一致率が下がっても、そのまま報告します。試合の途中から再開する仕組みは作りません。
- **すること**
  - 実装と、observed 境界での回帰テスト。矛盾の区間で停止し、後続が `score_chain_interrupted` になることを確かめます。
  - 69クリップの評価と、セル比較をやり直します。split ごとの表、停止の回数と理由、停止で中断した点の数を記録します。
  - 統計の上下限・算出不可のセル数の変化を、PR 本文と記録に反映します。

## major 2: 公開した再現手順で、C3 の比較モジュールを読み込めない
- **指摘**
  - `repro-candidates.sh` は、実装 checkout のルートだけを `PYTHONPATH` に足しています。しかし `candidate_evaluation.py` の `final` は、関数の中で `from compare import ...` を実行します（245行目付近）。`compare.py` は C3 の記録の dir にあるので、`ModuleNotFoundError` になります。
  - 旧方式の `repro.sh` は、`$PWD/knowledge/runs/run-i2937-auto-point-rule-stream` を検索パスに足しています。しかし README が指定する旧実装の commit `eda332d56` の checkout には、その dir がありません。
- **経緯（親の誤り）**
  - knowledge CI は、`git show <commit>:.../compare.py > "$out/compare.py"` の手順を、追跡されていない script として拒否していました。
  - そこで親が `7530dcfc` で参照を書き換えました。その際、`candidate_evaluation.py` の先頭の import だけを見て「`compare` は不要」と判断し、`repro-candidates.sh` から取り出しを消しました。関数の中の import を見落としていました。
- **すること**
  - 両方の手順で、`compare.py` を、追跡されている記録（main に入った C3 の記録 #2971、`knowledge/runs/run-i2937-auto-point-rule-stream/`）から解決します。
  - 両手順とも、記録 checkout 内のスクリプトとして `bash "$record_checkout/knowledge/runs/run-i2938-auto-score-ledger/<script>"` の形で呼ばれます。そのため、C3 の記録は、スクリプトの dir の隣の `../run-i2937-auto-point-rule-stream` で参照できます。
    - 親が試したところ、`export PYTHONPATH="$PWD:$SCRIPT_DIR/../run-i2937-auto-point-rule-stream${PYTHONPATH:+:$PYTHONPATH}"` の形は `kg_repro_paths.py` を通りました（変数名は検査が認める `SCRIPT_DIR`）。
    - `PYTHONPATH="..." \` をコマンドの前置きに書く形は、検査が正しく分解できません。`export` の独立した行にしてください。
    - 呼び出し側の `PYTHONPATH`（analytics の依存）は、後ろに残します。
  - README が指定する checkout から最終 JSON の生成まで、両手順を実際に実行して確かめます。対象は、新しい実装の HEAD と、旧方式の `eda332d56`。出力が記録とバイト一致することも確かめます。
  - `kg_repro_paths.py` と `kg_validate.py --check-summary --base-ref origin/main` を通します。

## 終わり方
- 実装 PR #2977 と記録 PR #2978 を更新します（push。PR 本文の数値と、記録 PR の実行証拠の `head_sha` も更新）。
- 記録 PR の実行証拠の `result` などに、「未確認・未実施・未検証・未実行・未完了・未着手」の語を書かないでください。親のマージ操作が、未完了の作業として拒否します。
- 検証: analytics 単体、PostgreSQL 結合、境界検査、`db check`、pre-commit。
- 最終報告（日本語）には、次を書き、`state: "done"` で終えます。
  - 両 PR の完全な HEAD
  - 指摘ごとの対処と、代表の回帰テスト
  - 保留理由の分類表
  - 評価の新しい数値（前回からの変化）
  - 検証の件数・所要時間
