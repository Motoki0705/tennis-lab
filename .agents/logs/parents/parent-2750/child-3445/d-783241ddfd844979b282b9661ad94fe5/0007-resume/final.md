A1 の前処理を視覚テンソルとテキストに分離しました。#3474 の共通描画を差し替えると、保存済みの視覚 grid からテキストだけを再生成できます。JSON は短時間の計測に使い、本番学習は `tool_call` 形式を要求します。 [#3474](https://github.com/Motoki0705/tennis-lab/issues/3474)

- 既存キャッシュは train 3,349 件、入力 8,687,200 token、監督 51,765 token です。実データ 2 件では、分離前後で全テンソルが完全に一致し、学習用バッチに読み込めました。全件の移行と照合は CPU LSF 3495 で実行中です。 [検証記録](https://github.com/Motoki0705/tennis-lab/issues/3445#issuecomment-7399209048)
- 関連 pytest は追加 1 件を含む 26 件が成功（6.07 秒）。pre-commit も通過しました。HEAD は `38022b9d39c583a2115ff92f8e03e9ab80aae66b`。push 前規約テストの成功後に既存 draft PR へ反映します。 [PR #3452](https://github.com/Motoki0705/tennis-lab/pull/3452)
- FlashAttention の固定版ビルドは CPU LSF 3490 で継続中です。GPU 使用は 0 時間です。計測は 1 更新を仮に 1〜2 分と置くと、20 更新を 6〜7 条件で約 2〜5 GPU 時間です。モデル読み込みとキュー待ちは別で、初回の実測で見積もりを更新します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261204T023741Z_7e43abbc767b_i3445-split-prepush","20261204T023900Z_b012829b6640_i3445-meiji-split","20261204T013111Z_89009c079cbf_i3445-meiji-flash20"]}}