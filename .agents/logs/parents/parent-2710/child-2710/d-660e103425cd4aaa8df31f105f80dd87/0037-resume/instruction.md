## parent CLI が確認した待機結果

委任時に宣言された分岐・再試行上限・停止条件を優先する。上限を超える再試行や宣言外の判断が必要なら、該当する操作を止め、`needs_parent` で理由と必要な判断を返す。

全ローカルコマンドが終了した。各jobの exit_code・log・log_excerpt を確認する。失敗・取消時の再試行は、委任時に許可された条件の範囲で行う。後続の条件を満たしたら commit・push・CI待ち、または後続jobの登録へ進む。

{
  "kind": "local",
  "jobs": [
    {
      "job_id": "20261204T180226Z_ac15dd5c2689_i2710-gsir-floor-ratio-qa",
      "name": "i2710-gsir-floor-ratio-qa",
      "state": "done",
      "exit_code": 0,
      "duration_seconds": 37.41,
      "log": "[local path]",
      "log_excerpt": "els\": 16540832, \"region_counts\": {\"outside_projected_floor\": 7466820, \"no_alpha_supported_depth\": 0, \"gsir_depth_off_floor\": 6869726, \"no_shadow_coverage\": 0, \"pbr_below_luminance_floor\": 0, \"edited\": 2204286}, \"unedited_fraction\": 0.8667366913586935, \"unedited_projected_floor_fraction\": 0.7570770239228248, \"changed_rgb8_pixels\": 2184699}, \"missing_reasons\": {\"line_fit_low_correlation_line_1\": 4}}"
    }
  ]
}
