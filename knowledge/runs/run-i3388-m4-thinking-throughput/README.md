# LSF 3514 のM4思考性能計測

meiji-iaの排他A100で実行した4ファイルを、実行時のSHA-256のまま保存しました。集計の入力は `event-vlm-sft-v1` のval専用配布です。LSF 3501の64件を除外し、残る784件を固定順に並べて、暖機後の時間窓で計測します。映像・重み・生出力はこのディレクトリに含めません。

repro.commit のチェックアウト、ジョブ環境、固定M4 snapshot、val専用manifestを、[meiji-iaの準備](../../../.agents/skills/tennis-meiji-ia/references/jobs.md)に沿って用意します。実行ファイル4点と `workload-sha256.txt` を実行ルートの `preparation/m4-profile-47702d3ea4e6/` に置きます。ハッシュ一覧は配置先で `workload.sha256` とします。先行64件を除外する `preparation/m4-nonthinking-3484-matched-64.jsonl` のSHA-256は `edad465068dddc03058b91e29ba05c2a3653de29f16ac55522be7df713afff00` です。

LSFの排他GPUを `-n 1 -W 75` で要求し、通常の `TENNIS_MEIJI_IA_ROOT`、`TENNIS_MEIJI_IA_OUTPUT_DIR` とDrive出力の環境で `workload.sh` を実行します。実行時の準備と投入は、固定コミットの照合が通った同じ作業ツリーを使いました。元のコマンドと終端状態はDriveの `operations/meiji-ia/event-vlm-a0/20261204T051122Z-6c85/` にあります。

CPU側だけの事前検証で候補784件の読込とカスタムスケジューラの解決を確認しました。終了後はDriveの26成果物と終端状態を照合し、`profile-summary.json` と時系列を固定しました。 [実行証拠](https://github.com/Motoki0705/tennis-lab/issues/3388#issuecomment-7403526482)
