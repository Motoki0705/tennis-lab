RF-DETR-L と RTMPose-X を標準の既定に切り替え、試合再構成では CUDA autocast FP16 を使うようにしました。重み2点の SHA-256 を照合し、[PR #4328](https://github.com/Motoki0705/tennis-lab/pull/4328) をレビュー可能な状態で作成しました。

最終 HEAD `ed859de9cc546ec3f3ca1f40b70ba3c07f72e79f` で、受入条件に対応するCPUテスト226件と push 前の規約テスト272件が合格しました。規約テストの所要は231.49秒です。広域テストで残った15件の失敗は変更前の版でも再現しました。

`clip_027` の標準再構成は共有キューに登録済みです。ワーカーが停止しているため、training-queue スキルに従って親側の復旧を待っています。GPUでの完走、所要時間、成果物は未確認です。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203025884695116287_2026-12-11T07-28-35-304883712Z_318657_i3476-clip027-default-people.job"]},"pr":4328,"head":"ed859de9cc546ec3f3ca1f40b70ba3c07f72e79f","verification":[{"status":"passed","summary":"最終HEADで受入CPUテスト226件、pre-commit、knowledge検査に合格。重み2点のSHA-256を照合済み。"},{"status":"passed","summary":"同じHEADでpush前の規約テスト272件に合格。終了値0、231.49秒。"},{"status":"failed","summary":"広域CPUテストで残った15件の失敗は変更前の版でも再現。"},{"status":"not_run","summary":"clip_027のGPU再構成を共有キューに登録済み。ワーカー停止のため開始待ち。"}]}