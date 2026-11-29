# PR #2851 修正指示（正式レビュー round 1: major 4件 + 親の追加2件）

正式レビュー（run `parent-2711-0fcc3e25a2c64a5f8b2fa18108b1f411`、HEAD `5b3a408f3be288428f51be4e1ab3164633b30538`）の判定はmajorでした。親は4件すべてを採用します。同じbranch・PRで修正してください。

## 採用するmajor

### M1. 共有 `outputs/` に同意なしで書き込む

bootstrapの共有link検査が `.venv`・`ckpt`・`data` だけで、`outputs/` を見ていない。ストレージ規約（`.agents/ops/storage_tier/README.md` の表）には、worktreeの `outputs` がmainの `outputs/` を指す形がある。この場合、ログやsceneのCUDAビルドを、同意なしに共有先へ書き込んでしまう。

- 書き込みを始める前（ログディレクトリ作成を含む）に、setupが書く全パス（少なくとも `.venv`・`ckpt`・`data`・`outputs`。`.spin/scene.env` の親ディレクトリも確認する）の実体を解決する。symlinkなら実体を表示し、`--allow-shared` なしでは停止する。
- 標準のworktreeの `outputs` は `.worktree-outputs/<name>` へのlinkである。ほかの3パスも常にlinkなので、worktreeでは結果として必ず `--allow-shared` が必要になる。この挙動で構わない。文書の記述と一致させること。
- 既存の拒否テストに、「`outputs/` だけが共有」のケースを追加する。停止時に何も書き込まれないこと（ログディレクトリも作られないこと）も確認する。

### M2. sceneセットアップが既存submoduleの作業checkoutを切り替える

`git submodule update --init --checkout` が、DINO・dinov3で作業中のbranchやローカルcommitを固定commitへ切り替えてしまう。逆に、HEADが固定commitと一致していれば、作業ツリーの変更は検査を通り、変更済みソースでビルドされてしまう。

- 更新前に両submoduleの状態を検査する。未初期化なら固定commitで初期化してよい。初期化済みでHEADが固定commitと異なる場合、または作業ツリー・indexに変更や未追跡ファイルがある場合は、操作案内を出して停止する。案内は、固定commitへ戻す具体的なコマンドと、変更を退避すべき旨にする。`git submodule update` も実行しない。
- `doctor --profile scene` も同じ基準で、変更ありのsubmoduleをエラーにする。
- 実Gitの小さなfixture（一時ディレクトリの親repoとsubmodule）で、次をテストする。拒否時にsubmoduleのHEADと作業ファイルが変わらないこと。未初期化のケースでは固定commitで初期化されること。

### M3. 実行対象GPUと互換性のないCUDA構成を準備完了と判定する

- **scene**: 明示指定・自動判定のどちらでも、`TORCH_CUDA_ARCH_LIST` の各要素と、NVMLで見える全GPUのcompute capabilityを照合する。どのGPUでも実行可能なコードを含まない構成はエラーにする。互換規則（SASSは同じmajorで、指定以上のminorに互換。`+PTX` は指定以上のcapabilityでJIT可能）は、実装とテストで明示する。GPUが1台も見えない場合は、sceneでは既存どおりdriver診断のエラーにする。暗黙の既定値へ切り替えない。
- **dev-gpu / scene**: Torchから実際にCUDAデバイスが見えること（`torch.cuda.is_available()` とデバイス数 > 0）をsetupとdoctorで診断し、見えない場合はエラーにする。`CUDA_VISIBLE_DEVICES` が空のときは、それが原因だと分かる案内を出す。推論は動かさない。sceneのビルド・拡張検証・preflightは、既存どおり `CUDA_VISIBLE_DEVICES=''` のサブプロセスで行う。
- テスト: GPUのcompute capabilityが12.0だけの環境で `--cuda-arch 8.6` を渡すとエラー、`12.0` / `8.6+PTX` は成功。dev-gpuでTorchがデバイスを見られない場合はエラー。

### M4. doctorが古いlockfileを正常と報告する

- mainのdoctorにあった `uv lock --check` 相当の読み取り専用の整合確認を復元する。`pyproject.toml` と `uv.lock` が不一致なら、doctorを非0で終了させる。
- `version = 1` だけのlockfileで成功を期待している既存のCLIテストを直す。そのうえで、不一致を検出するテストを追加する（uvを偽装する場合は、実際の `uv lock --check` の終了コードの意味に合わせる）。
- doctorの読み取り専用テストは、この確認を含めて維持する。

## 親からの追加指示

### P1. `src/utils` から `src/tennis_scene` への依存をなくす

現状は、`src/utils/checkout_setup.py` が `src.tennis_scene.installation` を遅延importし、`src/tennis_scene/installation.py` が `src.utils.checkout_setup` をimportしている。`src/utils` は下流への影響が大きい共通部品の層なので、sceneを知るprofileの振り分け（`main`・`diagnose` のscene分岐）を `src/utils` の外へ移すこと。

- `src/utils` に残すのは、scene固有の知識を持たない部品だけにする。例: `Diagnostic`・`SetupLog`・`TorchBuild`・開発環境の診断・`cuda_setup`。
- 振り分けの置き場所は任意。例: `src/tennis_scene` 配下の導入用パッケージ、または `.spin/` 配下のモジュール。理由をPRに書く。bootstrapの起動先と、テストのimportも合わせて直す。

### P2. doctorの任意機能の警告を戻す

旧doctorにあったNHT（`nht-reconstruct`・`nht-render`、`spin setup-nht` への案内）の不足を、どのprofileでも失敗にしない警告（WARN）として戻す。`--strict` の意味（警告も失敗にする）は維持する。

## 再検証

対象外の変更を混ぜないこと。修正後は、次を新しいHEADで行い、PR本文の「実行証拠」を新HEADの内容に更新してください（旧HEADの記載は残さず置き換える）。

1. 関連pytest、pre-commit（Ruff・mypy）、`bash -n .spin/bootstrap.sh`。
2. dev-cpu: 新規の独立cloneで `bash .spin/bootstrap.sh --profile dev-cpu` を実行し、`doctor --profile dev-cpu` と、profile省略の再実行でbackendが変わらないことを確認する。lockfileの不一致（一時的に `pyproject.toml` を変更したclone）で、doctorが非0になること。
3. dev-gpu: 明示切替後のdoctorが終了0になること。`CUDA_VISIBLE_DEVICES=''` では非0になり、案内が出ること。
4. scene: 新しいworkspaceで、更新した `prepare_clean_install.py` を実行する（受入3・6の証拠を新HEADで取り直す）。新しいシェルで `source .spin/scene.env` してから、preflightの `status` と終了コードを確認する。構築済みcloneでの `doctor --profile scene` が終了0になること。`--cuda-arch 8.6` では非0になること。
5. 失敗系: 実worktreeでの共有linkの停止（`outputs` を含めて表示されること）。submoduleの変更・別commitでの停止（構築済みcloneで一時的に変更し、確認後に戻す）。doctorの前後で環境に変化がないこと。

メインcheckoutの `.venv`・`ckpt`・`data`・`outputs` を変更しないこと（`ckpt/` はread-onlyの取込み元としてのみ使う）、GPU推論を行わないことは前回と同じです。新HEADの検証が成功したら、旧HEADの検証workspace（`outputs/2711-verification/*-5b3a408f3be2`）は、`logs/` と `preparation.json` を残して、`repo/`・`.venv`・`cache/` などの大きなディレクトリを削除してかまいません。

## 完了時

commit・pushし、PR番号・完全なHEAD・各指摘への対処と検証結果を報告してください。PR CIの完了前に `state: "done"` を返してください。
