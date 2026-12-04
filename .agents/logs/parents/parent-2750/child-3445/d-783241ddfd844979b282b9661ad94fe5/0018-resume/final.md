計測で最速だった構成は **BF16・micro-batch 1・全層 gradient checkpointing・FlashAttention 2** です。同じ 14 更新で平均 **57.17 秒／更新、748.39 token／秒、ピーク VRAM 60,839 MiB** でした。SDPA より平均 1.29% 速く、14 更新すべてで短縮しました。HEAD は `38022b9d39c583a2115ff92f8e03e9ab80aae66b` です。 [実測と SHA-256](https://github.com/Motoki0705/tennis-lab/issues/3445#issuecomment-7409221512) [PR #3452](https://github.com/Motoki0705/tennis-lab/pull/3452)

本番の tool call 形式は 3 epoch で 29,487,627 入力 token です。実測の処理量を当てはめると更新に約 **10.9 GPU 時間**、checkpoint 保存と再読み込みを含めて **約 13〜14 GPU 時間**を見込みます。

#3477 のマージ後に main を取り込み、共有 `render_contact_chat` で既存の視覚 grid からテキストを再生成する案です。採用構成で短時間の tool call 学習と再開を確認してから本番に進みます。#3474 の比較は 64 件なので、A1 と同条件の A0 val 848 件を計測する判断も必要です。 [#3477](https://github.com/Motoki0705/tennis-lab/pull/3477) [#3474](https://github.com/Motoki0705/tennis-lab/issues/3474)

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}