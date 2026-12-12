前のターンは最終報告（ローカルジョブ待ち）を出して正常に終わっていた。ただし実行中に「Selected model is at capacity」による再接続エラーが記録されたため、ランナーが runtime_failed 扱いにした。作業内容に問題はない。

待っていたローカルジョブ（issue-4440-prepush-ci-fixes、issue-4440-compare-ci-baseline）の結果を確認し、計画どおり続けてください。PR #4475 のCIで残っている失敗は、mainでも起きる既存の失敗か、このPRで生じたものかを区別してPRに記録してください。
