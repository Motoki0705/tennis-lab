初回GPUジョブは69クリップすべての出力後、計測JSONの保存エラーで終了値1になりました。元のstoreを検証し、69クリップ×4視点、184,912 camera-frame、552 artifact、7,176配列のSHA-256とフレーム軸を照合しました。NMS先頭とraw argmaxのnative cellが異なったのは、同点の1件でした。[完全性manifest]([local path])

valの外部2D参照 `observed` 22,747件では、recall@1/@8は閾値前 **18.52% / 23.20%**、閾値後 **15.48% / 15.55%** でした。閾値後に正解候補がなかったのは **84.45%**。raw誤検出10,132件のうち、閾値後のtop-8に正解候補が残ったのは17件（0.17%）でした。現行処理はraw正解3,521件中43件を棄却し、採用点のLOESS変位は中央値3.17 px、p95 9.85 pxでした。

固定規則でval/test各300件を抽出し、各4層75件とハッシュを記録しました。目視シート生成は起動済みです。ピークRAM・VRAMの計測、目視ラベル、記録PRが残っています。

計測JSONの変換を修正し、同じ入力・設定で別storeへの再計測を登録しました。`codex/parent-2741-issue-2832-primary` のHEAD `0f08e018f611f845ec3e833ffd9ee94734596c75` をpush済みです。pytest 9件、Ruff、mypy、knowledge検査が通過しました。[Knowledge library CI](https://github.com/Motoki0705/tennis-lab/actions/runs/46228901406)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8204071119700321657_2026-11-29T05-08-00-299678342Z_3203458_i2832-meiji4-ball-resources.job"]}}