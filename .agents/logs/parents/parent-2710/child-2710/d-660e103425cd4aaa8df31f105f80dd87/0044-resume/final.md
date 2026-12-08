**A1がプレー面内で編集できたのは23.86%（1,501,806 / 6,293,261画素）です。** 対象外の99.94%では、GS-IRの深度が床面より手前にあり、0.188 mの許容差を超えていました。手前方向の差の中央値は0.479 mでした。

同じ画素群でNHTの深度も手前の許容外だったのは4.18%でした。プレー面に絞ってもA1の適用率は全投影床面の24.29%と同程度です。浮遊成分、実物の遮蔽、床面合わせそれぞれの寄与は特定できていません。

領域別の集計と代表4視点のマスクを記録し、`c2a299deb8f260830461a28619bd8577349318fd` にコミットしました。追加2件を含むCPUテスト29件が5.18秒で合格し、knowledge検証はエラー・警告ともに0件でした。既存図2点は同一内容を参照できる固定コミットへのリンクに切り替えました。 [集計と比較図の記録](https://github.com/Motoki0705/tennis-lab/blob/c2a299deb8f260830461a28619bd8577349318fd/knowledge/runs/run-court-weather-sun-gsir/README.md#L654)

追加GPU使用は0秒で、本番1,024枚は未投入です。pre-push規約テストを登録しました。合格後にpushと下書きPR本文の更新が残っています。 [PR #3193](https://github.com/Motoki0705/tennis-lab/pull/3193)

PARENT_RESULT {"schema_version":1,"state":"waiting","wait":{"kind":"local","job_ids":["20261205T011838Z_3fe98dffccf4_i2710-gsir-floor-coverage-prepush"]}}