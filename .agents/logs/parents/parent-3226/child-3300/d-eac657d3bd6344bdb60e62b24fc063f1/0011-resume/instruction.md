# 親から: #3321 を待つ間に、最新のmainを取り込む

#3321（CLIPの正規化、PR #3346）は、正式レビューのmajor 2件を修正中で、まだマージされていない。その間に、先にマージされた次の2件を、このブランチに取り込んでおく。

- PR #3319（#3302、三角測量の解析ヤコビアン）: merge commit `7101bc513`
- PR #3325（#3301、DINO・ViTPoseの先読みと非同期転送）: merge commit `53ebee109`。`src/tennis_scene/pipeline/runtime/batching.py`・`src/utils/video/prefetch.py`・人物検出と特徴のcomponent・ソースidentityの対応表を変えている。

## やること

1. `origin/main` をこのブランチにmergeする（rebaseはしない）。競合は、両方の意図を保って解く。
   - #3325 の要件: 失敗のない経路では実バッチの形状と順序を保つ。書き戻しが失敗したクリップの行は、投入済みのバッチに含まれていても採用・公開しない。失敗時の経路だけは、ViTPoseのバッチ不変性に頼ってバッチの組が変わってよい。
   - この子の要件: CPU nodeとscene exportをワーカープロセスで実行し、ワーカー数1と4で公開成果物がバイト一致する（`body_placement` の計時値は正規化して比べる）。
   - 先読みのスレッド・pinned buffer・CUDA streamは、メインプロセスのGPU側にある。CPU nodeの子プロセスに渡る投入データに、これらが紛れ込まないことを確かめる（CUDA初期化0件の確認を、merge後のHEADでもう一度行う）。
2. merge後に、関連する単体・統合試験、push前の規約試験、Ruff・mypyを通す。固定7本の本番レシピでのCPU nodeの投入リクエストのシリアライズ確認も、merge後のHEADでやり直す（前回の `declarations-v3` と同じ方法）。
3. まだpushとPR作成はしない。実データでの1・4ワーカーの比較は、#3321 のマージ後に行う。
4. 終わったら `needs_parent` で返す。merge commitのSHA、解いた競合の一覧と解き方、試験の結果を書く。
