## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261129T063702Z_6afaac7b8e6d_spin2711-ci-tests",
      "name": "spin2711-ci-tests",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 408.798,
      "log": "[local path]",
      "log_excerpt": "0.29s call     tests/unit/utils/configuration/test_audit.py::test_unvalidated_runtime_paths_fail_closed"
    },
    {
      "job_id": "20261129T063702Z_17b1b618e98d_spin2711-ci-dev",
      "name": "spin2711-ci-dev",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 131.49,
      "log": "[local path]",
      "log_excerpt": "ERROR  Torch CUDA devices: CUDA_VISIBLE_DEVICES is empty and hides all GPUs. Unset it or set it to the GPU IDs for this process."
    },
    {
      "job_id": "20261129T063702Z_b5bacea8d3d9_spin2711-ci-scene",
      "name": "spin2711-ci-scene",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 420.634,
      "log": "[local path]",
      "log_excerpt": "[dino] Reusing [local path] preparation complete. Preflight status=ok (log [local path]). GPU inference was not run.\noutputs/dino_extension/4f16056a56683fd0-nuj6k_z0/build.json: OK\npin/scene.env\\ [local path] CUDA_VISIBLE_DEVICES=[local path]'[local path]'[local path] .venv/bin/python\\ -B[local path] -m[local path] src.tennis_scene.scripts.preflight\\ event_detection.method=rule\\ hydra.run.dir=.\\ hydra/job_logging=disabled\\ hydra/hydra_logging=disabled\\ [local path]>[local path] [local path]"[local path]" _ [local path] exit=0 log=[local path] shell preflight ok checks: 28\n[scene-doctor] .venv/bin/python -B -m spin doctor --profile scene\n[scene-doctor] exit=0 log=[local path]   OK  Torch CUDA devices: torch.cuda.is_available()=True, device_count()=1\n   OK  CUDA toolkit: CUDA 13.0 at [local path] (nvcc in PATH or [local path]); architectures 12.0 (nvidia-smi compute capability)\n   OK  Scene submodules: third_party/DINO, third_party/dinov3\n   OK  Preflight: status=ok; no inference executed"
    }
  ]
}
