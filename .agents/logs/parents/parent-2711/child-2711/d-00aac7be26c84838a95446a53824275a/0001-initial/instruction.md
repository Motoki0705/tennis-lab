# #2711 実装指示: .spinで初期環境構築を一本化する

Issue #2711 の本文（提案・スコープ・Acceptance checklist 6項目）が仕様の正本です。以下は親が確定した判断と、実装・検証の進め方です。1つのready PR（`Closes #2711`、本文は日本語）にまとめてください。

## 人間の判断（確定）

- **第三者資産は自動ダウンロードしない。** Google Drive・GitHub配布物（DINO、ViTPose-H、HMR2、GVHMR、AFLink、CLIP-ReID、SMPL補助5点）も、登録・申請が必要なもの（SMPL-X、SMPL-H、DINOv3）も同じ扱いにする。scene profileは、利用者が明示した場所（例 `--assets-from DIR`）から既存catalog（`src/tennis_scene/installation_assets.py`）とSHA-256検証でコピーして取り込む。不足分は、名称・配置先・公式取得先・取得手順（導入ガイドの該当節へのリンクや、そのまま使えるコマンド）を一覧で表示し、非0で終了する。この状態をscene準備完了にしない。
- 自動取得するのは、プロジェクト公開物（`src.utils.model_weights`・`src.utils.sample_dataset`）だけ。

## 親の設計判断

1. **`uv run` の扱い**: `pyproject.toml` の `default-groups = ["dev", "gpu"]` は変えない。CI・Colab・ops・既存文書の、group未指定の `uv sync --locked` の意味を維持する。bootstrap・setupの経路では、group未指定の `uv run`・`uv sync` を一切呼ばない。CPU環境の後続コマンドは `.venv/bin/python -m spin ...` を正規の入口とし、文書に明記する。group未指定の `uv run` を使うとGPU版へ同期し直される旨も書く。`doctor` は、記録したprofileと実際のTorch backend（`+cpu` か CUDA版か）の不一致をエラーにする。`UV_NO_SYNC` など、uv全体の挙動を変える変数を環境ファイルでexportしない。
2. **profileの記録**: 初回は `--profile` を必須にする。再実行で省略した場合は記録済みのprofileを使う。記録がない既存環境で省略した場合はエラーにし、指定方法を示す。インストール済みのTorchからprofileを推測しない。記録の置き場所は任意だが、共有された `.venv` 実体とprofileの対応が崩れない場所にする（worktreeの `.venv` はmainへのlink）。
3. **clean-install検証との共通化**: `scripts/prepare_clean_install.py` は、独立clone（`git clone --no-local`、新規workspace、独立venv、隔離したcache、継承環境変数の除去）を作り、記録（`preparation.json`）を残す役割を維持する。セットアップ工程そのものは、clone内で新しいbootstrap（scene profile）を呼ぶ形にして、通常導入と同じ部品を使う。工程の重複実装（uv sync・submodule・ビルド・資産コピー・取得・preflight）を残さない。`ready_for_gpu` で止まりGPUを使わない契約、生成する `run_pipeline.sh`・`visualize.sh` は維持する。
4. **共通部品の置き場所**: venv生成後に動くsetup処理は、`.spin/cmds.py` に詰め込まず、テストできるモジュールに分ける。置き場所はAGENTS.mdの「モジュラーに作る」とREADMEの住み分けに従い、PRで理由を説明する。bootstrap（bash）は、前提の検査・profile決定・1回の `uv sync --locked`（profile別のgroup指定）・生成した `.venv/bin/python` での後続処理の起動だけを担う薄い入口にする。
5. **CUDA**: driver（`nvidia-smi`）とtoolkit（`$CUDA_HOME/bin/nvcc`）を区別して診断する。`CUDA_HOME`・`TORCH_CUDA_ARCH_LIST` は、明示指定を優先する。自動判定する場合は、判定した値と根拠を表示する。判定が曖昧・不能なとき（複数候補、compute capabilityの不一致、nvcc不在、torchとtoolkitのCUDA major不一致）はエラーにし、`--cuda-home` / `--cuda-arch` 等の指定方法を示す。暗黙の既定値（RTX 5060 Tiの12.0など）へ切り替えない。
6. **DINO拡張の再利用**: 既存の `scripts/build_dino_extension.sh` を使う。コード（DINO gitlinkと拡張ソース・ビルド契約）・Torch/CUDA・`TORCH_CUDA_ARCH_LIST`・nvccの整合を、`build.json` と `validate_dino_extension()` で確認できたビルドは再利用する。不一致なら、別の出力ディレクトリへ再ビルドする。既存のビルド出力は消さない。
7. **新しいシェルでの再現**: `PYTHONPATH`・`TENNIS_LAB_DINO_EXTENSION` 等を、checkout単位の生成ファイル（`source` する環境ファイル、または実行ラッパー）で再現できるようにする。生成物はgitignore対象にし、絶対パスで書く。
8. **既存資産の保護**: `data/`・`ckpt/`・`outputs/` を削除しない。配置先に同一内容のファイルがあれば再利用する。異なる内容なら上書きせずエラーにする。worktreeで `.venv`・`ckpt`・`data` が共有実体へのlinkなら、変更される実体のパスを示して停止する。続行は明示オプション（名前は任意）がある場合だけにする。
9. **doctor**: `spin doctor --profile ...` は読み取り専用のまま、profile別の必須条件を診断する。dev-cpuでは、CUDA・NHT・DINO拡張がないことを失敗にしない。sceneでは、必須条件の不足を非0終了にする。doctorが環境（ファイル・venv・lock）を変更しないことをテストで固定する。
10. **文書**: `.spin/README.md` はコマンド仕様、`docs/installation/README.md`・`README.ja.md`・`README.zh-CN.md` は導入手順の正本として相互リンクする。英語を既定とし、3言語の内容を一致させる。ルートREADMEには短い入口だけを置く。導入ガイドのサンプル成功判定にあるschema versionの本文とコード例の不一致を、現行のcanonical reader・schemaに合わせて解消する。新しい所要時間・容量の実測値を文書に追加しない（必要なら親へ報告する）。NHTは `spin setup-nht`、運用unitは `spin ops install/on` への案内に留める。

上記と食い違う事実をコードや実データで見つけたら、影響を説明して親へ返してください（`needs_parent`）。

## テスト

`tests/README.md` の「テスト作成方針」に沿って設計してください。少なくとも、次の契約を検出力のある形で固定します。

- profileからuv sync引数への対応（dev-cpuは `--no-group gpu --group cpu`、GPU系はgpu group）と、profileの記録・維持・未記録時のエラー
- bootstrapが同期を1回だけ行い、以後は `.venv/bin/python` を使うこと（uvを偽装したPATHで呼び出し記録を検査するなど）。uvが見つからないときの案内と終了コード
- CUDA判定（明示優先、曖昧時のエラー、major不一致）、拡張再利用の判定と、不一致時に別出力を使うこと
- 資産取込みの非上書き（同一ならskip、不一致ならエラー、不足は一覧）、共有link検出による停止
- doctorのprofile別判定と、読み取り専用であること
- clean-install側が共通部品を使うこと

## 実環境での検証（PRに証拠を残す）

**禁止事項**: メインcheckout（`[local path]`）の `.venv`・`ckpt`・`data`・`outputs` を変更する操作は行わない。worktreeから共有linkへのsetupも、停止経路の確認だけにする。`ckpt/` は、第三者資産の取込み元としてread-onlyで参照してよい。GPU推論（pipeline実行）は行わない。

独立cloneは、担当worktreeの `outputs/` 配下（D:上のworktree出力）に新規workspaceとして作り、検証したHEADを `git clone --no-local` で固定してください。1分以上かかるコマンドは `parent.local_jobs` で起動し、`waiting: local` で宣言します。

1. **dev-cpu（受入1・2）**: `.venv` もspinもない独立cloneで、文書化した入口を実行する。環境確認（`sys.prefix`、`torch.__version__` が `+cpu`）、`spin doctor --profile dev-cpu` の終了コード、対象CPU smoke testのログを残す。続けて同じ設定で再実行し、前後でTorch backendが変わらないこと、`uv.lock` に差分がないこと（`git status`）を示す。
2. **dev-gpu（受入2・4）**: profileを明示して切り替え、doctorでdriver・Torchの整合を診断した結果を示す（GPUの利用は可用性の確認程度に留める）。
3. **scene（受入3・6）**: 更新した `prepare_clean_install.py` で、新規workspaceにscene準備を行う。第三者資産はメインcheckoutの `ckpt/` から、`--local-checkpoint-root` 等で取り込む。新しいシェルで環境ファイル（またはラッパー）だけを使って既存preflightを実行し、`status` と終了コードを示す。GPU推論は未実施と明記する。
4. **代表的な失敗・再実行（受入4・5）**: uv未導入（PATHから除外）、CUDA不整合（偽のCUDA_HOMEなど）、必須資産不足（取込み元から1点除いた一時ディレクトリ）、重み不一致（改変コピー → 上書きされないこと）、途中失敗後の再開（完了工程が再利用されること）、同一設定での2回目の実行、共有venv検出（実際の `.claude/worktrees/` worktreeで停止すること）。doctorの前後で環境に変化がないことも示す。

大きなworkspaceは削除せず、パスと容量を報告してください（後片付けは親が判断します）。

## 完了時

必要なローカル検証とpre-commitを通してcommit・pushし、ready PRを作成してください。PR本文には、変更内容、受入条件6項目ごとの証拠（コマンド・終了コード・ログの要点）、テストの増分と実測、未実施・残課題を書きます。PR番号・完全なHEAD・検証結果を報告し、PR CIの完了前に `state: "done"` を返してください。
