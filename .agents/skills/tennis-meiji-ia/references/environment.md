# meiji-ia の実行環境

RHEL 8.10 x86-64 の A100 80 GB（compute capability 8.0）で、repo のロックどおりの Python 環境を uv で作る。Torch 2.15.0+cu132 は CUDA 13.2 を使う。ドライバー 570.195.03 に対し、NVIDIA の RHEL 8 x86-64 用 CUDA 13.2 互換ライブラリをユーザー領域へ展開する。実行時は互換ライブラリのディレクトリを `LD_LIBRARY_PATH` の先頭に置く。Torch が使う CUDA ランタイムと数値演算ライブラリはロック済み wheel から読み込む。[NVIDIA の対応表](https://docs.nvidia.com/deploy/cuda-compatibility/latest/forward-compatibility.html)

拡張は公式 RPM から展開した nvcc 13.2.86 と、サーバーにある GCC Toolset 11（GCC 11.2.1）・固定版 Ninja でビルドする。Torch のヘッダーが参照する cuBLAS・cuSOLVER・cuSPARSE のヘッダーは同じロック済み wheel に含まれる。DINO と dinov3 は checkout の gitlink で固定し、DINO と compressed time-local attention のビルド・再利用には [標準 pipeline のビルド処理](../../../../src/tennis_scene/installation.py)を使う。ffmpeg と rclone は [CI と共通の配布元・チェックサム](../../../../scripts/ci_metrics/system-deps.json)で固定する。

## 方式を選んだ根拠

| 候補 | 観測と判断 |
| --- | --- |
| Docker 互換の Podman 4.9.4 | `podman unshare true` は終了値 0。別の所有者のファイルを含む tar は、ユーザー領域にストレージを指定した rootless `podman import` で所有者の変換に失敗した（終了値 125、1 秒）。この構成で標準の rootless コンテナを使うには管理者側の設定が必要。 |
| Apptainer / Singularity | `command -v` で利用可能な実行ファイルを確認できなかった。 |
| uv/venv ＋ CUDA 13.2 互換ライブラリ | 公式アーカイブと RPM をユーザー領域に展開して構築できた。LSF の排他 GPU ジョブで、互換ライブラリの適用前は Torch の初期化が driver API 12080 で失敗し、適用後は API 13020 で FP32・BF16 行列積が通った。 |
| CUDA 12.8 用の別 lock / ドライバー更新 | 別 lock には Torch と torchvision のバージョン制約を含む解決と依存の再検証が要る。ドライバー更新は管理者作業になる。既存 lock の CUDA 13.2 で動作を確認できたため、uv/venv を採用した。 |

## 構築と再構築

`bootstrap.sh` の引数は完全な commit SHA。既定の作業ルートは `/hpc_share/$USER` で、`TENNIS_MEIJI_IA_ROOT` に絶対パスを指定すると分離できる。ルート内に `checkout/`、`venv/`、`opt/`、`cache/`、`data/`、`runs/` を置く。Python 3.11.15 は checkout の `.python-version` と照合する。`checkout/.venv` は同じルート内の `venv/` を指す。

uv 0.13.10 の `export --locked` で `uv.lock` の `dev`・`gpu` group を一時的な `pylock.toml` に出力し、配布 URL と SHA-256 を使って `pip sync` する。隔離ビルドには、setuptools・wheel・packaging のバージョンと wheel の SHA-256 を渡す。依存パッケージのソースビルドと repo の editable インストールの両方に `--require-build-hashes` を適用し、実行時とビルド時の依存をそれぞれ固定する。torchreid の既存ビルドキャッシュは同期前に除去し、editable のビルドも今回の固定依存を使う。[ビルド依存の固定値](../scripts/remote/build-constraints.txt)・[uv のビルドハッシュ仕様](https://docs.astral.sh/uv/concepts/projects/build/#build-constraints)

WSL の repo で対象 commit を選び、同じ commit のスクリプトを送って LSF の CPU キューへ投入する。下の SSH は投入時に戻る。

```bash
commit=$(git rev-parse HEAD)
entry=.agents/skills/tennis-meiji-ia/scripts/remote/bootstrap.sh
bootstrap=$(git show "$commit:$entry") || exit 1
{
    cat <<'REMOTE'
set -euo pipefail
umask 077
base="/hpc_share/$USER"
mkdir -p "$base"
input_dir=$(mktemp -d "$base/bootstrap-input.XXXXXXXX")
cat > "$input_dir/bootstrap.sh" <<'BOOTSTRAP'
REMOTE
    printf '%s\nBOOTSTRAP\ncommit=%s\n' "$bootstrap" "$commit"
    cat <<'REMOTE'
bsub -q cpu -n 4 -J tennis-env -o "$input_dir/lsf.out" -e "$input_dir/lsf.err" \
    "MAX_JOBS=4 bash -s -- $commit < '$input_dir/bootstrap.sh'"
REMOTE
} | ssh -o BatchMode=yes meiji-ia 'bash -s'
```

標準入力から起動した bootstrap は対象 commit の checkout を準備し、その checkout にあるビルド手順を実行する。同じルート・同じ commit で再投入すると、同期済みの配布 wheel と、ビルド入力・ハッシュが合う拡張を再利用する。実行中のジョブがその checkout と venv を使い続けるため、別 commit で環境を構築するときは別ルートを選ぶ。構築をやり直す場合は、投入側の `input_dir` を作った直後に次の行を追加する。

```bash
export TENNIS_MEIJI_IA_ROOT="$(mktemp -d "$base/rebuild-test.XXXXXXXX")"
```

2026-12-01 の初回検証では、CPU キューでの通常ルートの構築に 515 秒、同じパッケージと拡張を再利用する実行に 44 秒かかった。所要は bootstrap の開始から終了まで。初回構築には Git、Python、wheel、RPM とシステム実行ファイルの取得、および拡張ビルドを含む。空ルートでの再構築と GPU ジョブの出力は [#3085](https://github.com/Motoki0705/tennis-lab/issues/3085) に記録する。

ジョブの Bash では `env.sh` を source してから checkout に移る。LSF が設定した `CUDA_VISIBLE_DEVICES` を引き継ぎ、仮想環境、互換ライブラリ、拡張とキャッシュのパスを設定する。

bootstrap の最後に構築に使った commit と Git オブジェクト ID を `cache/environment-commit` と `cache/environment-inputs` に記録し、`cache/job-artifacts.sha256` を公開する。対象パスは [environment_inputs.py](../scripts/remote/environment_inputs.py) が定義する。投入時は bootstrap と実行 commit の双方を記録と照合する。ジョブの起動時には、venv の Python と設定、互換ディレクトリ内の共有ライブラリ、両 CUDA 拡張、ffmpeg・rclone、uv・Ninja・nvcc の存在、必要な実行権限と SHA-256 を照合する。互換ライブラリの別名が同じファイルを指す場合は、一度読んだハッシュを使う。大容量の Python パッケージは同期時にロックのハッシュで検証し、ホストの C/C++ コンパイラは bootstrap 時に実行ファイルの存在を確認する。

```bash
export TENNIS_MEIJI_IA_ROOT="/hpc_share/$USER"
source "$TENNIS_MEIJI_IA_ROOT/checkout/.agents/skills/tennis-meiji-ia/scripts/remote/env.sh" --job || exit 1
cd "$TENNIS_MEIJI_IA_ROOT/checkout"
```

標準パイプラインで使う重み、body model、動画と checkpoint の一覧は [導入案内](../../../../docs/installation/README.ja.md#required-assets)を参照する。
