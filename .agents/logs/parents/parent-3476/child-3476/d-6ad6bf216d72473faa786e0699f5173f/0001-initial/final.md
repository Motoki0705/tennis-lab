RF-DETR-L と RTMPose-X を標準の既定に切り替え、試合再構成では両モデルに CUDA autocast FP16 を設定しました。重み2点は配置済みで、SHA-256 を照合しました。

- 最終 HEAD `ed859de9cc546ec3f3ca1f40b70ba3c07f72e79f` で関連CPUテスト226件、pre-commit、knowledge 検査が合格しました。広域テストで残った15件の失敗は変更前でも再現しました。
- 登録済み試合は `clips/<clip>[local path]` の公開先を使い、成果物の identity でモデルを区別します。単独入力はモデル別ディレクトリに保存します。
- push 前の規約テストが実行中です。PR作成はその結果待ちです。

`clip_027` の標準再構成は共有キューに登録済みです。キューワーカーが停止しており、training-queue スキルに従って親側の復旧を待っています。GPUでの完走、wall、成果物は未確認です。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261211T072848Z_3cecd566bb14_i3476-prepush"]},"pr":null,"head":"ed859de9cc546ec3f3ca1f40b70ba3c07f72e79f","verification":[{"status":"passed","summary":"最終HEADで関連CPUテスト226件、Ruff・mypy、knowledge検査が合格。新しい重み2点のSHA-256を照合。"},{"status":"failed","summary":"広域CPUテストで残った15件の失敗は変更前のHEADでも再現。"},{"status":"not_run","summary":"clip_027のGPU確認は共有キューに登録済み。ワーカー停止のため待機中。job IDは0-8203025884695116287_2026-12-11T07-28-35-304883712Z_318657_i3476-clip027-default-people.job。"}]}