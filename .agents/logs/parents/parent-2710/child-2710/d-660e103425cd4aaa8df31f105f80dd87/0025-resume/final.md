30,000更新のgeometryと共通天候箱を固定し、8光条件のv2判定をGPUキューに投入しました。各床点を遮ったGaussianのIDを影mapから直接取得し、自己遮蔽・浮遊成分・実在物の割合を撮影視点での寄与と照合します。

固定入力の照合とCPUテスト16件が通過しました。ローカルHEADは `53299316a79f03444f7765e68a56ab5987d8e28f` です。[判定用GS-IR fork](https://github.com/Motoki0705/GS-IR/tree/110a99f417142f19f748c4b4576f4fa89491b0a5) · [PR #3193](https://github.com/Motoki0705/tennis-lab/pull/3193)

後段は、現行のGS-IR実装で材質分解が完成済みのAO bakeを入力に取るため、指示の順序と実装の依存関係に差があります。まず直射の合否を回収します。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"queue","job_ids":["0-8203604671802133009_2026-12-04T14-42-08-197866990Z_3896986_i2710-gsir-shadow-v2-baseline.job"]}}