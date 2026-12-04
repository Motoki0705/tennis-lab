承認された1回の CPU 再試行（LSF 3533）は `EXIT`、終了値125でした。今回追加した `--cgroups=disabled` を meiji-ia の runc 1.2.9 が拒否し、Qwen4 パーサーの検証に到達しませんでした。 [Draft PR #3479](https://github.com/Motoki0705/tennis-lab/pull/3479)

Podman が権限0700のジョブ専用領域に `XDG_RUNTIME_DIR`、`graphroot`、`runroot`、`tmpdir` を置いたことと、終了時に専用 pause とディレクトリを削除したことは確認できました。開始時と終了時にはログインセッションが2つあり、ログインなしでの実行と VPN 切断が FUSE 障害を起こしたかは未確認です。

HEAD `3794bf5696b3bd80b5f29795b8678167f3521e12` の評価単体テスト25件が通過し、親が再実行した Python CI も成功しました。 [CI 結果](https://github.com/Motoki0705/tennis-lab/actions/runs/47301685014)

残り3条件の GPU 投入は保留しています。次はジョブ専用領域を使い、`--cgroups=enabled` と `cgroupfs` を明示して、監視用も含めて SSH 接続を閉じた状態で CPU 検証を行う案です。追加の再試行には親の判断が必要です。

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}