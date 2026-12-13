[全体CIの比較](https://github.com/Motoki0705/tennis-lab/issues/4721#issuecomment-7670012413)が完了しました。PR・main ともに209件の失敗があり、**PR固有の失敗は0件**です。収集エラーと PostgreSQL も一致しました。

1080p原資料の保全・全件検証ジョブを起動しました。対象は470クリップ、234,060フレーム、約72.9 GBです。保全後の解放見込みは約3.64 GBになります。

旧データは未削除です。ジョブ完了後に全件の照合結果とタイマー復元を確認し、承認済みの削除と事後検証へ進みます。

PARENT_RESULT {"schema_version":2,"state":"waiting","wait":{"kind":"local","job_ids":["20261213T095457Z_7d5e172cad38_i4721-preserve-web1080-470"]},"pr":4730,"head":"1ba8c01836b44bc027257e25ae06315277780868","verification":[{"status":"passed","summary":"全体CIはPR・mainともCPU失敗200件、収集エラー8ファイル、PostgreSQL失敗1件。PR固有の失敗0件"},{"status":"passed","summary":"1080p原資料470クリップ、234060フレームの索引・時刻・生成記録・Web対応を照合。単独読出しツールの実画像復号と改変拒否を確認"},{"status":"not_run","summary":"archive全件検証ジョブを起動済み。完了確認後に承認範囲の削除、3 dataset全検証、台帳再登録、容量実測とPR証拠更新を実施"}]}