## parent CLI が確認した待機結果

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認し、失敗や取消があれば原因を修正して再実行する。問題がなければ commit・push・CI待ち、または後続jobの登録へ進む。
親の判断が必要なら、理由と必要な判断を返す。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261202T050534Z_0c6a6ac51c8e_temporal-gpu-qualification-prepush",
      "name": "temporal-gpu-qualification-prepush",
      "state": "failed",
      "exit_code": 1,
      "duration_seconds": 5868.731,
      "log": "[local path]",
      "log_excerpt": "ERROR: ./knowledge/runs/run-meiji-temporal-detr-detection/__pycache__/export_temporal_onnx.cpython-311.pyc: run storage policy: unsupported-file-type (17269 bytes)\nERROR: ./knowledge/runs/run-meiji-temporal-detr-detection/__pycache__/memotr.cpython-311.pyc: run storage policy: unsupported-file-type (14788 bytes)\nERROR: ./knowledge/runs/run-meiji-temporal-detr-detection/__pycache__/msda.cpython-311.pyc: run storage policy: unsupported-file-type (17647 bytes)\nERROR: ./knowledge/runs/run-meiji-temporal-detr-detection/__pycache__/paired_speed.cpython-311.pyc: run storage policy: unsupported-file-type (28187 bytes)\nERROR: ./knowledge/runs/run-meiji-temporal-detr-detection/__pycache__/pareto.cpython-311.pyc: run storage policy: unsupported-file-type (13535 bytes)\nERROR: ./knowledge/runs/run-meiji-temporal-detr-detection/__pycache__/render_overlay.cpython-311.pyc: run storage policy: unsupported-file-type (24497 bytes)\nERROR: ./knowledge/runs/run-meiji-temporal-detr-detection/__pycache__/sequence_contract.cpython-311.pyc: run storage policy: unsupported-file-type (13101 bytes)\nERROR: ./knowledge/runs/run-meiji-temporal-detr-detection/__pycache__/taq_motr.cpython-311.pyc: run storage policy: unsupported-file-type (13712 bytes)\nERROR: ./knowledge/runs/run-meiji-temporal-detr-detection/__pycache__/temporal_onnx.cpython-311.pyc: run storage policy: unsupported-file-type (29911 bytes)\nERROR: ./knowledge/runs/run-meiji-temporal-detr-detection/__pycache__/test_temporal_adapters.cpython-311-pytest-9.2.0.pyc: run storage policy: unsupported-file-type (47621 bytes)\nERROR: ./knowledge/runs/run-meiji-temporal-detr-detection/__pycache__/test_temporal_onnx.cpython-311-pytest-9.2.0.pyc: run storage policy: unsupported-file-type (31312 bytes)\n838 nodes (787 run, 51 group) in ./knowledge/nodes — 11 error(s), 0 warning(s)."
    }
  ]
}
