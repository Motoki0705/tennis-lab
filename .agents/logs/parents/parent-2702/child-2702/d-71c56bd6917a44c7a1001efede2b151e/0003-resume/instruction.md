## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261201T170947Z_8db956cae2e2_codino-vit-l-cpu-smoke",
      "name": "codino-vit-l-cpu-smoke",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 2748.934,
      "log": "[local path]",
      "log_excerpt": "The value is the same before and after calling `init_weights` of CoATSSHead  \n \n2026-12-02 02:49:37,780 - mmcv - INFO - \nscales.4.scale - torch.Size([]): \nThe value is the same before and after calling `init_weights` of CoATSSHead  \n \n2026-12-02 02:49:37,780 - mmcv - INFO - \nscales.5.scale - torch.Size([]): \nThe value is the same before and after calling `init_weights` of CoATSSHead  \n \n./.venv/lib/python3.11/site-packages/torch/functional.py:504: UserWarning: torch.meshgrid: in an upcoming release, it will be required to pass the indexing argument. (Triggered internally at [local path])\n  return _VF.meshgrid(tensors, **kwargs)  # type: ignore[attr-defined]"
    },
    {
      "job_id": "20261201T171229Z_3c845412f7b9_codino-vit-l-onnx-b1",
      "name": "codino-vit-l-onnx-b1",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 2198.993,
      "log": "[local path]",
      "log_excerpt": "ta/home/kamimura/projects/tennis-lab/.worktree-outputs/parent-2702-issue-2702-primary/tennis_scene/evaluate/co-detr-dinov3/assets/Co-DETR/mmdet/models/utils/transformer.py:844: TracerWarning: Iterating over a tensor might cause the trace to be incorrect. Passing a tensor of different shape won't change the number of iterations executed (and might lead to errors or silently give incorrect results).\ne/kamimura/projects/tennis-lab/.worktree-outputs/parent-2702-issue-2702-primary/tennis_scene/evaluate/co-detr-dinov3/assets/mmcv-v1.5.0/mmcv/ops/multi_scale_deform_attn.py:117: TracerWarning: Iterating over a tensor might cause the trace to be incorrect. Passing a tensor of different shape won't change the number of iterations executed (and might lead to errors or silently give incorrect results).\ne/kamimura/projects/tennis-lab/.worktree-outputs/parent-2702-issue-2702-primary/tennis_scene/evaluate/co-detr-dinov3/assets/mmcv-v1.5.0/mmcv/ops/multi_scale_deform_attn.py:121: TracerWarning: Iterating over a tensor might cause the trace to be incorrect. Passing a tensor of different shape won't change the number of iterations executed (and might lead to errors or silently give incorrect results).\nta/home/kamimura/projects/tennis-lab/.worktree-outputs/parent-2702-issue-2702-primary/tennis_scene/evaluate/co-detr-dinov3/assets/Co-DETR/mmdet/models/utils/transformer.py:788: TracerWarning: Iterating over a tensor might cause the trace to be incorrect. Passing a tensor of different shape won't change the number of iterations executed (and might lead to errors or silently give incorrect results)."
    }
  ]
}
