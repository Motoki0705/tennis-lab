# meiji-ia の実行環境

RHEL 8.10 x86-64 の A100 80 GB（compute capability 8.0）で、repo のロックどおりの Python 環境を uv で作る。Torch 2.15.0+cu132 は CUDA 13.2 を使う。ドライバー 570.195.03 に対し、NVIDIA の RHEL 8 x86-64 用 CUDA 13.2 互換ライブラリをユーザー領域へ展開する。実行時は互換ライブラリのディレクトリを `LD_LIBRARY_PATH` の先頭に置く。Torch が使う CUDA ランタイムと数値演算ライブラリはロック済み wheel から読み込む。[NVIDIA の対応表](https://docs.nvidia.com/deploy/cuda-compatibility/latest/forward-compatibility.html)

拡張は公式 RPM から展開した nvcc 13.2.86 と、サーバーにある GCC Toolset 11（GCC 11.2.1）・固定版 Ninja でビルドする。Torch のヘッダーが参照する cuBLAS・cuSOLVER・cuSPARSE のヘッダーは同じロック済み wheel に含まれる。DINO と dinov3 は checkout の gitlink で固定し、DINO 拡張のビルド・再利用には [標準 pipeline のビルド処理](../../../../src/tennis_scene/installation.py)を使う。ffmpeg と rclone は [CI と共通の配布元・チェックサム](../../../../scripts/ci_metrics/system-deps.json)で固定する。

## 方式を選んだ根拠

| 候補 | 観測と判断 |
| --- | --- |
| Docker 互換の Podman 4.9.4 | `podman unshare true` は終了値 0。別の所有者のファイルを含む tar は、ユーザー領域にストレージを指定した rootless `podman import` で所有者の変換に失敗した（終了値 125、1 秒）。この構成で標準の rootless コンテナを使うには管理者側の設定が必要。 |
| Apptainer / Singularity | `command -v` で利用可能な実行ファイルを確認できなかった。 |
| uv/venv ＋ CUDA 13.2 互換ライブラリ | 公式アーカイブと RPM をユーザー領域に展開して構築できた。LSF の排他 GPU ジョブで、互換ライブラリの適用前は Torch の初期化が driver API 12080 で失敗し、適用後は API 13020 で FP32・BF16 行列積が通った。 |
| CUDA 12.8 用の別 lock / ドライバー更新 | 別 lock には Torch と torchvision のバージョン制約を含む解決と依存の再検証が要る。ドライバー更新は管理者作業になる。既存 lock の CUDA 13.2 で動作を確認できたため、uv/venv を採用した。 |

## 構築と再構築

```bash
.venv/bin/python scripts/meiji_ia.py bootstrap --root "$root" --commit "$commit"
```

指定した commit の `bootstrap.sh` を CPU キューに投入し、使えるようになるまで待つ。所要は約10分。`--commit` を省略すると HEAD を使う。待機が途中で切れても構築は続くので、同じコマンドで続きを待つ。ログは作業ルートの `cache/bootstrap/` に残り、失敗したときは末尾が返る。

作業ルートには `checkout/`、`venv/`、`opt/`、`cache/`、`data/`、`runs/` ができる。実行中のジョブが `checkout/` と `venv/` を使い続けるため、1つの作業ルートでは1つの commit の環境だけを作り、`checkout/` はその commit のままにする。環境の入力（`uv.lock`、`pyproject.toml`、拡張のビルド入力など）が同じ commit は、同じ作業ルートで実行できる。

Python 3.11.15 は checkout の `.python-version` と照合する。`checkout/.venv` は同じ作業ルートの `venv/` を指す。uv 0.13.10 の `export --locked` で `uv.lock` の `dev`・`gpu` group と、標準の人物モデルが使う `rfdetr`・`tensorrt` extra を一時的な `pylock.toml` に出力し、配布 URL と SHA-256 を使って `pip sync` する。隔離ビルドには、setuptools・wheel・packaging・pip・wheel-stub のバージョンと wheel の SHA-256 を渡す。TensorRT の本体は、wheel-stub が lock と同じバージョンの wheel を NVIDIA から取得し、配布元の SHA-256 と照合する。依存パッケージのソースビルドと repo の editable インストールの両方に `--require-build-hashes` を適用し、実行時とビルド時の依存をそれぞれ固定する。torchreid の既存ビルドキャッシュは同期前に除去し、editable のビルドも今回の固定依存を使う。[ビルド依存の固定値](../scripts/remote/build-constraints.txt)・[uv のビルドハッシュ仕様](https://docs.astral.sh/uv/concepts/projects/build/#build-constraints)

最後に、構築に使った commit と Git オブジェクト ID を `cache/environment-commit` と `cache/environment-inputs` に記録し、`cache/job-artifacts.sha256` を公開する。対象のパスは [environment_inputs.py](../scripts/remote/environment_inputs.py) が決める。投入時は、構築時と実行する commit の両方を記録と照合する。ジョブの開始時には、venv の Python と設定、互換ディレクトリ内の共有ライブラリ、DINO の CUDA 拡張、ffmpeg・rclone、uv・Ninja・nvcc の存在、必要な実行権限と SHA-256 を照合する。大容量の Python パッケージは同期時にロックのハッシュで検証し、ホストの C/C++ コンパイラは構築時に実行ファイルの存在を確認する。

`env.sh`・`bootstrap.sh`・`build-constraints.txt`・`environment_inputs.py` 自体も照合の対象に含まれる。どれかを変えると、それまでの作業ルートはすべて使えなくなる。

標準パイプラインで使う重み、body model、動画と checkpoint の一覧は [導入案内](../../../../docs/installation/README.ja.md#required-assets)を参照する。
