# ボール2D登録検査での実行ルート境界

実行したコードは `a9ebc43b9a6f85d40c18983cac1a9c6b69864847`。独立ジョブ `20261209T011308Z_4061f5c98b04_i3786-ball-registration` は227.691秒、終了値1だった。

既に生成した `match_001` の3クリップ（`clip_000`、`clip_001`、`clip_033`）を使った。再構成の完了段が参照した1,606ファイルのチェックサムを読み、進捗台帳と一致したことを確認した。登録先の `TENNIS_ANNOTATION_RUNTIME_ROOT` は、保管ディスク上の専用ディレクトリに設定した。

ボール2D段が型検証を通過した後、ワークフローの構築が `AnnotationLayout.path("campaigns", ...)` のパス検証で停止した。明示した実行ルートは構築時に許可されていた。要求ファイルの生成時にはリポジトリが境界に使われ、ルート外として拒否された。Codex呼び出しは0回。

修正では注釈出力、キャッシュ、登録DBを明示した実行ルートの配下に束縛し、データ、チェックポイント、その他の成果物の参照はそれぞれの役割のルートを引き続き使う。

再構成を実行したworktreeの保管ディスク上の出力と進捗台帳を使用する。上記のコードをcheckoutし、新しい注釈実行ディレクトリでスクリプトを実行する。

```bash
export TENNIS_ANNOTATION_RUNTIME_ROOT="$(realpath -m outputs/issue-3786/ball-registration-check/annotation)"
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH="$PWD" \
  timeout --kill-after=15s 1800s .venv/bin/python \
  knowledge/runs/run-i3786-annotation-runtime-boundary/check_registration.py
```
