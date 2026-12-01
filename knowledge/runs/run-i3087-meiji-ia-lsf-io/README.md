# meiji-ia の LSF・I/O 試験の再現手順

2026-12-01 に Bash とシステムの Python 3.6 で実施した。計測時のスクリプトは [gpu-job.sh](gpu-job.sh)、[gpu-signal.py](gpu-signal.py)、[io-probe.py](io-probe.py)、[io-run.sh](io-run.sh)、[io-passes.sh](io-passes.sh)、[drive-run.sh](drive-run.sh)。[計測値と採用した入力の既定](../../nodes/tennis_scene/000164-run-i3087-meiji-ia-lsf-io.md)

## 試験ディレクトリ

meiji-ia の Bash で、計測スクリプトを置いたディレクトリから準備する。`mkdir` が失敗した場合は、既存の試験ディレクトリを確認してから進む。

```bash
set -euo pipefail
umask 077
probe="/hpc_share/$USER/probe-3087"
mkdir -p -- "/hpc_share/$USER"
mkdir -m 700 -- "$probe"
cp -- gpu-job.sh gpu-signal.py io-probe.py io-run.sh io-passes.sh drive-run.sh "$probe/"
```

## LSF の排他とシグナル

投入前の compute mode と計算プロセスを照会し、GPU が空いている場合に投入する。`hold` の Bash と Python が `signals.<job-id>` に `READY` を出したら、2本目を `case_name=once` で同じ GPU 要求のまま投入する。

```bash
export LC_ALL=C TZ=UTC
hostname >"$probe/submit-host"
bparams -a
bqueues -l gpu
nvidia-smi --query-gpu=index,compute_mode,memory.used,utilization.gpu --format=csv,noheader
nvidia-smi --query-compute-apps=pid --format=csv,noheader

case_name=hold
bsub -q gpu -n 1 -W 2 -J "probe-3087-$case_name" \
    -gpu "num=1:mode=exclusive_process:j_exclusive=yes" \
    -o "$probe/gpu.%J.out" -e "$probe/gpu.%J.err" \
    bash "$probe/gpu-job.sh" "$probe" "$case_name" </dev/null
```

投入した2本の ID を `hold_id` と `once_id` に設定する。1本目が `RUN`、2本目が `PEND` のときに理由と割り当てを取得して、試験の1本目だけを通常の `bkill` で取り消す。

```bash
bjobs -l "$once_id"
bjobs -l "$hold_id"
bjobs -o "jobid stat queue gpu_num j_exclusive" "$hold_id" "$once_id"
nvidia-smi --query-gpu=index,compute_mode,memory.used,utilization.gpu --format=csv,noheader
date -u '+%s.%N'
bkill "$hold_id"
```

2本とも終端になった時点で GPU の compute mode、終了値、シグナルと生存記録を照合する。

```bash
bjobs -a -o "jobid stat exit_code gpu_num j_exclusive finish_time" "$hold_id" "$once_id"
bjobs -a -o "jobid stat gpu_num gpu_mode j_exclusive gpu_alloc" "$hold_id" "$once_id"
bhist -l "$hold_id" "$once_id"
awk '$3 != "tick" {print; next} {last=$0} END {print last}' "$probe/signals.$hold_id"
nvidia-smi --query-gpu=index,compute_mode,memory.used,utilization.gpu --format=csv,noheader
```

`gpu.%J.out` の `execution_is_login_host=yes` で実行ホストがログイン先と同じことを確かめた。公開する出力の抜粋には、ホスト名とアカウント識別子の代わりに `<host>` と `<user>` を使う。

## NFS とローカルディスク

ログイン先で両方の置き場所に専用の乱数データを生成する。小ファイルの読み出し順には固定シードを使った。各サイズで NFS → `/tmp`、次に `/tmp` → NFS の順で読み出した。

```bash
scratch=$(mktemp -d /tmp/probe-3087.XXXXXXXX)
printf '%s\n' "$scratch" >"$probe/local-path"
findmnt -T /hpc_share -n -o FSTYPE
findmnt -T /tmp -n -o FSTYPE
bash "$probe/io-run.sh" "$probe" prepare nfs small nfs
bash "$probe/io-run.sh" "$probe" prepare nfs large nfs
bash "$probe/io-run.sh" "$probe" prepare tmp small tmp
bash "$probe/io-run.sh" "$probe" prepare tmp large tmp
bash "$probe/io-passes.sh" "$probe"
```

出力の `resident_bytes` は読み出し直前のクライアント側ページキャッシュ。計測時は全8回で 0 B だった。

## Drive の往復

同じローカルディレクトリに公式バイナリを取得し、配布先の `SHA256SUMS` で照合した。[rclone v1.76.0 の配布先](https://downloads.rclone.org/v1.76.0/)

```bash
version=v1.76.0
archive="rclone-$version-linux-amd64.zip"
url="https://downloads.rclone.org/$version"
(
    cd "$scratch"
    curl -fsSL --connect-timeout 8 --max-time 25 -o "$archive" "$url/$archive"
    curl -fsSL --connect-timeout 8 --max-time 10 -o SHA256SUMS "$url/SHA256SUMS"
    awk -v archive="$archive" '$2 == archive || $2 == "*" archive {print; n++} END {if (n != 1) exit 1}' SHA256SUMS >"$archive.sum"
    sha256sum -c "$archive.sum"
    unzip -q "$archive" "rclone-$version-linux-amd64/rclone"
    mv "rclone-$version-linux-amd64/rclone" ./rclone
)
```

サーバー専用の認証済み rclone 設定を使い、各コマンドを前のコマンドの正常終了後に実行する。`prepare` が試験用 Drive ディレクトリを新設し、`verify` が元ファイルと回収ファイルの SHA-256、Drive 側の件数とサイズを照合する。

```bash
bash "$probe/drive-run.sh" "$probe" prepare
bash "$probe/drive-run.sh" "$probe" up-large
bash "$probe/drive-run.sh" "$probe" up-small
bash "$probe/drive-run.sh" "$probe" down-large
bash "$probe/drive-run.sh" "$probe" down-small
bash "$probe/drive-run.sh" "$probe" verify
bash "$probe/drive-run.sh" "$probe" cleanup
```

`cleanup` は Drive の試験ディレクトリの ID と内容を照合して永久削除し、再一覧で消失を確認する。試験で作成したサーバーの `$scratch` と `$probe` も削除して、消失を確認する。
