**A1がプレー面内で編集できたのは23.86%（1,501,806 / 6,293,261画素）です。** 対象外の99.94%は、GS-IRの描画深度が床面より手前にあり、0.188 mの許容差を超えた画素でした。手前方向の差の中央値は0.479 mです。

両方式でプレー面に属する同じ画素を照合すると、NHTでも手前側の許容外だったのは4.18%、許容内は34.43%、奥側の許容外は61.39%でした。浮遊成分、実物の遮蔽、床面合わせそれぞれの寄与は特定できていません。領域別の集計と代表4視点の比較図を追加し、保存上限に合わせて旧図2点を同じ内容の固定コミットへの参照に切り替えました。 [集計と比較図](https://github.com/Motoki0705/tennis-lab/blob/c2a299deb8f260830461a28619bd8577349318fd/knowledge/runs/run-court-weather-sun-gsir/README.md#プレー面と周辺での編集範囲)

- `codex/parent-2710-issue-2710-sun` の `c2a299deb8f260830461a28619bd8577349318fd` をpushし、下書きPRの実行証拠を更新しました。追加2件を含むCPUテスト29件、pre-push規約テスト113件が合格しました。CIとKnowledge libraryは起動済みで、ラベル付けは起動時に失敗しました。 [PR #3193](https://github.com/Motoki0705/tennis-lab/pull/3193) · [ラベル付けの実行記録](https://github.com/Motoki0705/tennis-lab/actions/runs/47460607339)
- A1は32視点の幾何QAに合格し、欠損4/88点、変位p95は0.033 pxでした。今回の集計はCPUのみで19.697秒。S1累計のGPUキュー占有は2.203時間で、A1採用時の1,024枚生成は0.27〜1.03時間の見積もりです。 [A1のGS-IR固定コミット](https://github.com/Motoki0705/GS-IR/commit/51d78266a16ed90dd019b7c3a31b036465ea6618)

本番生成は未投入です。A2は不採用となり、A1を採用するかS1を未成立として記録するかの判断が残っています。

PARENT_RESULT {"schema_version":1,"state":"needs_parent","wait":null}