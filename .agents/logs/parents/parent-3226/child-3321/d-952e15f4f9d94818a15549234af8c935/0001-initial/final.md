#3321 の CLIP-ReID 正規化を固定16行の FP32 計算に変更しました。端数をゼロ行で埋め、正規化後に元の行数へ戻します。TensorRT と PyTorch の CLIP-ReID が同じヘルパーを使います。

CPU ではバッチサイズ1〜16の全行位置でバイト一致を確認しました。追加18件を含む関連 pytest 65件が成功（15.42秒）し、pre-commit の Ruff・mypy も通過しました。 [子issueの検証記録](https://github.com/Motoki0705/tennis-lab/issues/3321#issuecomment-7364654597)

- Branch `codex/parent-3226-issue-3321-primary`
- HEAD `ae4cad2951933d204881163356d6adce87a65505`

共有GPU queueに、固定7本の観測と人物対応付けの再cropでのバイト比較、および変更前後の全観測行の再生成を投入しました。結果受領後に埋め込み差を集計し、追跡・選別・対応付けのIDと下流座標を検証します。push前の規約テストとPR作成はその後です。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203737835061261126_2026-12-03T01-42-44-938738873Z_137935_i3321-clip-normalization-v1.job"]}}