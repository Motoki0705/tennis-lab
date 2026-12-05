# 追加指示: 土台のプロトタイプPRがmainにマージされた

#3564 は正式レビューの指摘を受けて修正され（HEAD `7dc900a5cff6ce3b862558600b57007a32028011`）、mainにマージされた（merge commit `6298b51eff92fcfbe1f9ce6fb81bb70183c672a9`）。`origin/main` を取り込み（merge）、PRのbaseは `main` にする（#3564 の上に積む必要はなくなった）。そのうえで次の契約変更に合わせる。

1. 契約に `MatchDetail.pointEndings`（原因ごとの失点数 `causes[].lost` と除外数 `excludedPoints`）が加わった。backendはこれを返す。数え方はanalyticsの確定した結果（勝者と終了原因が確定したポイント）だけを使い、推定・不明は除外数に入れる。analytics側に同等の集計があればそれを使い、無ければ確定済みの行の数え上げにとどめて、その旨をREADMEに書く。
2. 推定（`estimated`）の勝敗・結果は「確定していない」として扱う。範囲・参考値の未確定の数に入れ、確定値として範囲を狭めない。
3. `landing.call` は `in` / `out` / `unknown`。判定できない着地を `in` にしない。
4. frontendの読み先は、サーバー起動時（`src/instrumentation.ts`）にビルド時と同じ値かを検査するようになった。`api` の読み先を実装する場合も、この検査を保つ。
5. frontendに `npm test` / `npm run test:startup` / `npm run test:e2e` と CI（`.github/workflows/tennis-web.yml`）が加わった。契約を変えたら `npm test` と `build:demo` を通す。

## エンドの解決（報告の「V6で322打球すべての座標がnull」への対応）

全打球が `null` では、実データのコート分析が空になる。理由付きの `null` は正しい扱いだが、確定した情報源を使い切れているかを確認する。

- `match_sequence_points` は、各フィールドの確定値・候補・保留を保存している（analytics README の「match sequence」節）。`bounded_single_point` の規則では、先攻のチームと開始時のエンドは最初のクリップで計測したサーブから決まる。ポイントごとのエンド（`team_a_end` / `serve_end` に当たる値）が確定値として得られるなら、それを使う。
- 次に、C16のplayer observations（`team_a_end` / `team_b_end` の `status: resolved`）を、取り込み時に固定したものと同じ入力で使えるか確認する。`ambiguous` / `missing` は使わない。
- スコアとルール（エンド交代）からの推論は、確定したスコアと確定した開始エンドがそろうポイントに限る。新しい推論規則を作る場合は、analytics側の読み取り関数として置き、根拠を残す。
- それでも解決できない打球は、これまでどおり理由付きの `null` にする。PRには、解決できた打球数・解決元の内訳・残った `null` の理由別の件数を書く。
- どの情報源も確定値を持たない、またはanalytics側の変更が大きくなる場合は、実装を止めて `needs_parent` で選択肢を返す。
