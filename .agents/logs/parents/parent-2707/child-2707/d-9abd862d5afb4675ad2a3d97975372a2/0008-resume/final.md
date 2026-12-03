`codex/parent-2707-issue-2707-assets` に `e6ecc84f91a18ebad48849752f723b849cb8bb3f` をpushしました。リモートHEADの一致を確認し、同じコミットでCIを起動しました。 [CI実行 #46890489648](https://github.com/Motoki0705/tennis-lab/actions/runs/46890489648)

prepushは **212件合格**、実行335.13秒でした。ブランチ差分に基づき、アーキテクチャ、構成契約、preflight、再現性などが検査対象になりました。対象ユニットテストは15件合格、CUDAテスト1件skipで、ruff・mypyも通過しました。

- **MeMOTR TRT16**は交差を含む61フレームで合格しました。raw・trackともIoU P05は **0.988826** で、native IDとリセット後の再実行は完全一致しました。`memotr-trt16-stride1` の全件評価に渡すframe・memory planのSHA-256と実行引数を記録済みです。 [全件評価への引き継ぎ](https://github.com/Motoki0705/tennis-lab/blob/e6ecc84f91a18ebad48849752f723b849cb8bb3f/knowledge/runs/run-meiji-temporal-detr-detection/TRT16.md#L197)
- **TAQ-MOTR Mix TRT16**は2回目の試行で全フレームが有限になりましたが、raw・trackのIoU P05は **0.975206 / 0.975198** で、基準の0.98に未達でした。最初にNaNを生じた演算は未特定です。比較から外す判断は親に返します。 [試行結果とplan SHA-256](https://github.com/Motoki0705/tennis-lab/blob/e6ecc84f91a18ebad48849752f723b849cb8bb3f/knowledge/runs/run-meiji-temporal-detr-detection/TRT16.md#L161)

PARENT_RESULT {"schema_version":1,"state":"done","wait":null}