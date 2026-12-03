復旧訓練は完了しました。LSF `3453`（run `20261202T070900Z-8431`）は、Drive の checkpoint の **step `2210`** から再開し、**step `3315`** で `completed`、終了値 `0` になりました。消失時の step `2425` との差は215更新です。消失前と再開後の LSF `RUN` は合計 **29分59秒** でした。再開後のログに checkpoint 保存失敗や `moveto` 再試行はありません。 [復旧の証拠と成果物](https://github.com/Motoki0705/tennis-lab/issues/3093#issuecomment-7338221980)

VPN 切断試験は同じ入力とモデルで2エポック・2,210更新に設定し、WSL で設定と実データローダーを確認しました。GPU が空いていれば投入から Drive の `running` 確認まで約6〜7分、学習は約14〜16分の見込みです。

**人間が VPN を切断できる時刻が決まったら、このセッションを再開してください。** その時刻に合わせて投入します。VPN 切断中の確認と knowledge 記録PRが残っています。

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}