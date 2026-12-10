# 別ディスクへのボール2Dの登録

対象コードは `dc6f5bea1d8768742f1d7bdaeb1017ef793e8a10`。独立ジョブ `20261209T012154Z_fab9694303cf_i3786-external-ball-registration` は、1,325.881秒で終了値0だった。入力は先行の [元動画からの再構成](../run-i3786-match-entry-before-ball-registration/README.md) が生成した作業中の3クリップ。共有コートや身体の再処理は必要としない。

対象コードのcheckoutから、保管ディスク上の生成済みの映像と台帳を読み、空の登録先を指定する。

```bash
export TENNIS_ANNOTATION_RUNTIME_ROOT="$(realpath -m outputs/issue-3786/ball-registration-confirmed/annotation)"
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH="$PWD" \
  timeout --kill-after=15s 1800s .venv/bin/python \
  knowledge/runs/run-i3786-ball-registration-acceptance/check_registration.py
```

入力19ファイルのチェックサムが台帳と一致した。標準の登録処理で各カメラの媒体、フレーム列、ポリシー、実行設定を確定した。ワーカー起動の直前まで実行したため、Codex呼び出しは0回だった。

| クリップ | 視点数 | 各視点のフレーム数 |
| --- | ---: | ---: |
| `clip_000` | 4 | 356 |
| `clip_001` | 4 | 561 |
| `clip_033` | 4 | 415 |

登録用に保管ディスク側で4.264 GBを使用した。うち2.679 GBは資源計測用の初期目録、1.584 GBは保持した媒体と画像だった。次の全工程では `--annotation-storage-mib 8192` を設定する。 [登録計画のハッシュとモデル設定](registration.json)
