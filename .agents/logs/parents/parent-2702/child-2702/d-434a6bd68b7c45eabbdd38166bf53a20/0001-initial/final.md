DINOv3 ViT-7B/16＋Plain-DETRのアダプター、CPUテスト、資産と所要の記録をコミットしました。ブランチは `codex/parent-2702-issue-2702-dinov3`、HEADは `b0341c8c139932336257f9f3eb3da685e82c045e` です。 [実装と再現手順](https://github.com/Motoki0705/tennis-lab/blob/b0341c8c139932336257f9f3eb3da685e82c045e/knowledge/runs/run-meiji-codetr-dinov3-detection/DINOV3.md)

- **PT16**のVRAM下限は短辺2048でB=1が **17.30 GiB**、B=2が **21.86 GiB**。B=1でもRTX 5060 Tiの16,311 MiBを超えるため、GPU試行は見送りました。
- **TRT16**は、小型公式構成のCPU exportで既存のONNX opset 19経路が `aten::_upsample_bilinear2d_aa` を拒否しました。7Bのexport・engine・parityは未確認です。
- 公式コードを `6876159a11b4df116f30f667f8c9888617df0751` に固定し、全体 **6,845,114,009パラメータ**を確認しました。公式checkpoint 2本の完全SHA-256・実サイズ・保存dtypeは受領待ちです。
- 関連pytest **71件通過**（新規8件を含む、9.35秒）。pre-commitとナレッジ検査も通過しました。固定参照6,844画像・26,276人と速度用96画像のハッシュを照合しました。

push前の規約検査5件は直接起動後に長時間と判明したため、指定のローカルjobに切り替えました。結果を受領したターンで確認し、pushとready PR作成を進めます。

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261201T171010Z_39489e8f9d22_dinov3-prepush"]}}