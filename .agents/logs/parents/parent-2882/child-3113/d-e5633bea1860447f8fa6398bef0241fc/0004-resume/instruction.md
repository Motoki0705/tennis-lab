# #3113 の再開（API の 429 で前のターンが中断）

前のターンは、push 前の規約テスト（local job `20261201T144503Z_3f18ddeb0b80_i3113-prepush-inventory`）を宣言した後、Codex の API が 429 Too Many Requests を返して runtime_failed で終わりました。runner の終了と回収は確認済みです。local job の結果は下に添えます。結果を確かめ、前のターンの計画（通過したら draft PR を作り、3クリップのパイロットへ進む）を続けてください。

local job の結果（completion.json）: `20261201T144503Z_3f18ddeb0b80_i3113-prepush-inventory`（`.venv/bin/python -m scripts.ci_metrics.prepush`、worktree の HEAD c68b81571ceb 時点）は state=done、exit_code=0、214.0秒。ログ末尾は「280 passed in 209.21s」「Pre-push pytest exited 0 in 213.87s」。

## 兄弟 #3114（PR #3139）の正式レビューで、#3113 側に回った指摘

PR #3139 の正式レビューは、あなたのローカル実装（`meiji_v6/release.py` と `publish_auto_sidecars`）も読んだうえで、次の2点を挙げました。どちらも採用します。#3139 側の API は、いま #3114 のワーカーが作っています。

1. **公開 manifest と Auto が使用した追跡の照合**（major 2）
   > `publish_auto_sidecars` は公開側の追跡参照と公開側シーンのP軸を確認しますが、#3139が出力する `auto_link_inputs.json` は読みません。同じローカルtrack ID順で元検出行が変わったT2成果物のリンクに公開版のSHA-256を指定すると、現行の公開処理とanalyticsの読み込みを通過し得ます。

   公開時に、リンク文書の digest で固定した入力記録を、公開 manifest の全クリップの追跡参照と照合する。照合 API は #3139 が用意するので、公開処理からそれを呼ぶ。
2. **V6 の GT を analytics の標準入口で読み戻す**（major 3）
   > `meiji_v6/release.py:505` は、公開manifestの `player_identities` にGTのSHA-256を記録する一方、`identity_registry` と `player_identity_links` の参照を生成しません。#2748のGT経路は `analytics/identity/benchmark.py:219` でその参照を必須とするため、選手帰属の読み込みが `KeyError` で止まります。

   v5 と同じく、公開版に標準の注釈サイドカー（source=annotation の registry と links）を置く。manifest の参照と各 scene の `links_manifest_sha256` を同じリンク文書に結び付ける。版2の GT から注釈サイドカーを作る API は #3139 が用意する。`src/tennis_scene/analytics/` は #2748 の担当なので変更しない。

統合のしかた: #3139 がマージされたら、#3113 のブランチを main に載せ替えてその API を使う。それまでは、上の2点に対応する口・検証・テスト（合成 fixture）だけを用意し、#3139 のコードを複製しない。#3139 のマージ前にパイロットを進めるのはかまわない。パイロットの scene の identity は、前の指示どおり「未結合」と明記する。

## #2742 の進捗（#2742 の親からの連絡）
- 既定の切替 PR #3124（子 #3112）が main の `809ee45fa` でマージされた。`src/tennis_scene/configs/pipeline.yaml` の `player_reconstruction.placement.max_nfev` が 800 になり、コードの既定 `TemporalPlacementConfig().max_nfev` も 800 になった。他の配置設定は変わらない。
- 保存バッチ（progress.json）と v5 の replay は、記録された値（200）をそのまま読む。記録に `max_nfev` がなければ、既定で補わずにエラーにする。V6 のビルダーは、これまでどおり明示の配置プロファイルで上書きする。
- 標準設定から組み立てるレシピでは、body_placement の設定ハッシュが変わり、body_placement 以降のキャッシュが新しく計算される。HMR2・GVHMR までのキャッシュの実行キーは変わらないはず。GVHMR の先行計算の前に、実行キーが main（`809ee45fa` 以降）と一致することを確かめる。ブランチを main に載せ替えるときに、この変更を取り込む。
- #2742 の V6 向けの結論で残っているのは、T2×S1 の組合せ確認だけ。#2742 の親はパイロットの store（T2 追跡・身体入力・GVHMR）を待っている。パイロットの来歴目録ができたら、最終メッセージですぐ知らせる。プロファイルはまだ確定扱いにしない。

## 以降の作業の区切り
- 最初の指示の 2〜6 に従う（パイロット → 記録と、#2742 の親に渡す来歴目録 → GVHMR の先行計算 → 69クリップ分の来歴目録 → ready PR）。ready にする前に、#3139 のマージと上の2点の統合を済ませる。#3139 のマージ待ちだけが残った場合は、`needs_parent` で返す。
- API のレート制限で中断しても、成果物と local job・queue job は残るので、同じ計画を続ければよい。
