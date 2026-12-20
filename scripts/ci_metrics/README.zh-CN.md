# CPU CI 测量

[English](README.md) · [日本語](README.ja.md)

[CI](../../.github/workflows/ci.yml) 通过测量工具运行 `spin test --unit-ci`。
范围由[测试方针](../../tests/README.md#ci-とローカル実行)规定。
[Spin](../../.spin/cmds.py) 提供路径和 marker 表达式。每个 worker 上的 [unit_plugin.py](unit_plugin.py)
核对收集到的文件和筛选前后应执行的 node ID。测量工具核对各 worker 的清单、执行阶段及 JUnit 结果。
`Python` 要求 `Lint` 和 `CPU Unit` 均成功。

收集规则必须与 `pyproject.toml` 一致。[运行时检查](unit_boundaries.py) 会拒绝启动子进程、
套接字连接与监听，以及 Lightning 训练和评估循环。
即使环境准备失败、pytest 未启动，也会上传记录运行环境和各步骤结果的 `preparation.md`。

[#4762 测试迁移、故障注入和超出预算的实测结果（日语）](4762/evidence.md)

## 通道注册表与计划

[本地推送前检查](prepush.py) 从 [lanes.json](lanes.json) 读取按文件分组的规则。
[分片工具](sharding.zh-CN.md) 可验证历史测量。
`cpu-file-times.json` 只保留存储恢复收集测试所需的两个文件的实测值。
比较时请明确指定当时的测量文件。CI 不读取这两个文件。

## Push 前的规范测试

提交后，在工作树根目录运行与改动相关的规范测试。

```bash
.venv/bin/python -m scripts.ci_metrics.prepush
.venv/bin/python -m scripts.ci_metrics.prepush --list src/tennis_scene/installation.py docs/installation/README.ja.md
```

默认输入是 `origin/main...HEAD` 的已提交差异。可用 `--base REF` 指定其他比较基准，
也可直接传入仓库相对路径。重命名时检查新旧路径。选择器使用注册表中的规范测试依赖关系，
并对架构、配置、安装文档与复现流程应用[本地规则](prepush.py)。输出包含 HEAD、比较基准或
输入路径、各 suite 的选择理由，以及 pytest 退出码和耗时。用 `--list` 查看选择结果。
pytest 使用[本地任务的共享资源配额](../../.agents/ops/lib/README.md#ローカルジョブ)。

如果未选中的规范测试在 PR CI 中失败，在 PR 中记录为选择规则缺陷，并附上失败的 node ID、
CI run 与 attempt 的 URL，以及该 HEAD 的选择输出。

## 额外的测试运行环境

在本地验证发布版 loss 时，先初始化固定版本的 `third_party/DINO`，再运行
`.venv/bin/python -m scripts.ci_metrics.prepare_dino_cpu --output .ci-dino-cpu`。
将 `TENNIS_LAB_DINO_EXTENSION` 设为 `.ci-dino-cpu/MultiScaleDeformableAttention.so` 的绝对路径。
此构建允许在 CPU 加载真实的 matcher 和 loss。attention 的 forward 和 backward 仍会抛出异常。
浏览器测试使用 `npm ci --prefix scripts/ci_metrics` 和
`scripts/ci_metrics/node_modules/.bin/playwright install chromium --only-shell`。
在仓库根目录运行以下命令。

```bash
PLAYWRIGHT_MODULE="$PWD/scripts/ci_metrics/node_modules/playwright" \
  bash .agents/ops/pytest_locked.sh -n 0 tests/e2e/development/test_javascript.py::test_detection_refresh_race_in_chromium
```

GPU 和本地资源测试参见[本地 runner 说明](../github_actions/README.md#使い方)。

## 固定的系统运行环境

版本、URL和预期SHA-256只在 [`system-deps.json`](system-deps.json) 中定义。
即使host已有其他版本，installer也使用固定版本。

- ffmpeg: [FFmpeg-Builds月末GPL静态Linux x86-64版本](https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/tag/autobuild-2026-10-31-12-59)，n8.1.3，包含libx264。原BtbN项目现重定向至FFmpeg-Builds。月末asset保留两年，须在2028年10月前更新。
- rclone: [官方v1.76.0](https://downloads.rclone.org/v1.76.0/)，签名SHA256SUMS和release公钥与manifest一起保存。每次准备在隔离的GPG keyring中核对签名和固定fingerprint，再将archive pin与已签名entry核对。不使用keyserver或运行时checksum发现；参见[上游签名说明](https://rclone.org/release_signing/)。

下载限制为连接15秒、curl总计180秒、不retry。解包和执行前检查SHA-256，
包括 `.ci-system-deps-cache` 中已有的archive。
cache损坏时明确失败，不改用其他下载。只提取指定binary member；验证版本和libx264后才向
`GITHUB_PATH` 发布bin。不使用sudo/apt、其他供应源或host binary回退。

更新负责人为 `Motoki0705`。更新pin时检查上游release/digest、rclone签名/fingerprint，
必要时更新签名sums，并重新执行所有真实binary case、获取故障注入。
checksum不符时不得自动改写。 本地准备：

```bash
bash scripts/ci_metrics/install_system_deps.sh
export PATH="$PWD/.ci-system-deps/bin:$PATH"
```

## 测试增减与成本警告

旧分片汇总包含 `growth.json` 和 `growth-summary.json`。
当前测量可将 `inventory-details.json`、`results.json` 及 `summary.json` 内的 fixture 时间
与[测试预算](../../tests/README.md#ケース数と実行時間)进行比较。

## 暂停和恢复自动 CI

获得暂停批准后，在 `ci.yml` 的 `name: CI` 后添加以下 `run-name` 并替换 `on` 部分。保留所有任务和 Python 成功条件。在暂停 PR 中记录原因、负责人和恢复条件。

```yaml
run-name: Manual CI (automatic runs paused)
on:
  workflow_dispatch:
```

1. 每次提交后执行下列检查。没有暂停标记的纯手动配置、仅保留一种自动触发方式或添加路径过滤都会被拒绝。如果必需检查阻止变更，请停止并联系管理员。
2. 暂停版本进入 main 后，在 Actions 中选择修复分支手动运行 CI。核对 SHA，确认 Lint、CPU Unit、Python 均成功，选中数量大于零，且收集错误、跳过和审计问题均为零。若失败，保持暂停并继续修复。
3. 在恢复 PR 中仅撤销暂停变更，重新执行检查。核对 PR 和 main push 对应的新 SHA 均自动运行且汇总成功。同步更新暂停期间创建且仍保留暂停配置的分支。

```bash
actionlint .github/workflows/ci.yml
.venv/bin/python -m scripts.ci_metrics.prepush --base origin/main
```

## 执行与中断恢复

使用与 CI 相同的四个 worker 测量 CPU Unit。本地有并行限制时调整 `--workers`。

```bash
.venv/bin/python -m scripts.ci_metrics run --output /absolute/new/output --workers 4 -- --unit-ci
```

去掉末尾的 `-- --unit-ci` 会测量包含 Integration 和 E2E 的完整 CPU 范围。此模式不执行 Unit 专用的清单审计和跳过拒绝检查。

输出目录必须为空。遵循仓库的 pytest 并行运行规则，默认不取得主机共享锁，
也不使用 `PYTEST_LOCK`。显式协调的性能比较可用 `--lock /absolute/path`，
仅串行化指定相同路径的测量。普通 pytest 不受该锁约束；须记录主机竞争负载并在相同条件下比较。

从启动起（包括锁等待）须固定源码。等待期间发生变化时，应重新启动进程，避免已导入的
测量代码仍是旧版本。

部分测试可放在 `--` 后，例如 `-- tests/unit/utils/geometry/test_angles.py`。任何额外参数都会使
`full_cpu_target` 为 false，部分执行不能建立完整 CPU baseline。不要覆盖 worker、marker、
JUnit、输出目录或 plugin 参数。

runner 仅从测试子进程移除真实 agent 的 Herdr/session 标识及外层 pytest 的 worker 标识和
选项，不修改调用者环境。setup 失败或 skip 时没有 call report 属于正常情况，仍分别记录
失败或 skip，与 phase 缺失区分。信号会转发到整个 pytest 进程组并记录为 cancelled。
强制 kill 或 runner 丢失可能没有结束记录；可从已有证据重新汇总，而不重跑测试：

```bash
.venv/bin/python -m scripts.ci_metrics report --output /absolute/partial/output
```

`run` 保留 pytest 的非零退出值；pytest 成功但测量不完整时返回 2。`report` 无法确认成功
观测时也返回 2，不用另一次执行填补缺失证据。
若取消或启动失败导致测试命令尚未开始，`run.json` 的测试退出值保持 null，
与 CLI 自身的信号或错误退出值分开。

## 产物与时间定义

| 文件 | 内容 |
|---|---|
| `environment.json` | revision、本地改动、命令、依赖版本、OS/image、CPU/affinity、RAM、worker/thread、run/attempt、cache、起始主机负载 |
| `run.json` | 请求/开始/结束时间、独立锁等待、退出值/信号、执行期间源码一致性 |
| `events-*.jsonl` | 每进程及时 flush 的收集/排除 nodeid、收集失败/skip、worker 收集、fixture setup、测试 phase、结束记录 |
| `inventory.json` | 被选中的 nodeid，逐 worker 检查顺序与内容一致 |
| `inventory-details.json` | schema 1收集详情（含originalname/callspec）或缺失原因；lane执行时保留U |
| `lane-plan.json`, `shard-*.json`, `cpu_universe` event | 固定请求、U/R/D和通道选择前的独立收集证据，见[分片](sharding.zh-CN.md#证据与失败语义) |
| `results.json` | 每个 node 的 passed/skipped/failed/xfail/xpass/incomplete 及 phase 时间 |
| `junit.xml`, `pytest.log` | 独立核对的 JUnit 数量、标识与时间，以及标准 durations 输出 |
| `summary.json`, `summary.md` | 完整性检查、进程启动/收集、file/fixture 时间贡献、结果数量 |
| 汇总 `coverage.json`, `artifacts.json` | coverage结论、plan/shard/汇总attempt，以及检查过的REST artifact ID、name、创建时间、size或清单错误，见[分片](sharding.zh-CN.md#证据与失败语义) |
| 汇总 `growth.json`, `growth-summary.json`, `growth-summary.md` | 经审计的要求范围观测与参考增减/成本比较，见[警告](#测试增减与成本警告) |

`full_cpu_baseline` 同时要求默认完整 CPU 集合及成功观测。runner/session/JUnit 缺失、worker
收集不一致、phase 缺失/重复、JUnit 数量/标识/时间不一致或运行中源码变化，都会使其无效。
失败和取消不会变成成功。收集时的 module skip/error 可能没有对应的选中 nodeid，因此另存
事件。

UTC 时间戳用于关联 Actions。命令、锁等待、启动、收集和后处理区间使用同一主机的
`time.perf_counter`，使经过时间不受主机时钟校正影响。后处理从最后一个 worker phase
报告开始。另存 UTC 差值与单调时钟经过时间的差异。缺少单调时钟观测时，相应区间保持
未知且不能构成成功 baseline，不用 UTC 相减作为回退。

phase 时间是**各 worker 的经过时间之和**，不是 CPU 时间或 job 墙钟时间。启动区间为
Python/spin/pytest 到 plugin import；worker 收集为 session 开始到收集结束，同时保留原始
时间戳及 controller 接收最后一个 worker 清单的时刻。后处理为最后一个 phase 到命令退出。
fixture 统计依赖解析后实际执行的 setup 次数、时间和错误；finalizer 仍在测试 teardown 中。
fixture setup 包含在测试 setup 内，不可相加。共享 fixture 归属其 scope node，不重复分摊
给每个 consumer。

RSS 为 pytest controller/worker 中**单进程的最大 high-water RSS**，单位 Linux KiB；不含
测试子进程，也不是进程树的同时峰值或总内存需求。记录事件序列化/flush 和报告生成时间，
其中写入时间仅是观测开销的下限。整体开销应以相同锁和环境交替运行小测试集的开/关观测
版本，保存全部命令、样本及失败。不要从启动主导的小样本推断全套测试的开销。

## Actions attempt

每次尝试都会保存 `cpu-unit-<run>-<attempt>` 并显示 `summary.md`，包括测试失败的情况。
在 workflow 结束后获取完整的 runner 和后处理时间。

```bash
.venv/bin/python -m scripts.ci_metrics fetch-actions --repo Motoki0705/tennis-lab \
  --run-id 39767861734 --output /absolute/new/actions
.venv/bin/python -m scripts.ci_metrics actions --input /absolute/new/actions/actions-raw.json \
  --output /absolute/new/actions
```

`fetch-actions` 使用只读 `gh api` 获取所有 attempt 及各自 job 的所有分页；`--attempt`
指定一次暂定 snapshot。获取成功不代表测量完整，须检查 `complete_measurement` 和
`successful_observed_checks`。`actions` 遇到缺失/不完整数据返回 2。输入是含 attempt
原始 REST 字段的 `{run, jobs}` 数组，可附带 `requested_at`、`cache_condition` 和来源。
重复 attempt 被拒绝；缺少较早 attempt 时列出缺项，并将累计 runner 时间设为未知。

queue 分别记录 attempt 起点到首个 job，以及每个 job 创建到启动。attempt 1 起点为
`created_at`；重试通常无法取得请求时刻，因此 `run_started_at` **明确标为代理值**。
仅在独立观测到真实请求时刻时提供 `requested_at`。check 完成时间是起点到所有指定
check 完成（默认 `--check Python`，可重复）；它与包含失败/取消 attempt 及其他并行 job
的**所有 job runner 时间之和**分开。

step 分类区分 checkout、uv/cache/install、apt、lint、pytest、post 和其他工作，保留原始
时间戳及结论。时间缺失产生带原因的未知总量，不会作为零耗时成功；skip 保持为 skip。

中位数及 p95 只使用成功且测量完整的 attempt，同时记录 n 和 nearest-rank 公式
`sorted[ceil(0.95*n)-1]`；n<20 的 p95 仅供参考。结果数量及 runner 累计仍包含失败/取消。
不同 revision、runner、cache 或 inventory 的观测只能描述现状，不能证明前后改善；后续
成功不会悄悄取代先前失败。

## 比较条件

比较 job 构成时固定源码、inventory、runner image/CPU/RAM、依赖、worker/thread、cache
和竞争负载。合并测试会改变 inventory，须保留删除 case 到保留的缺陷/边界契约的对应，
以及初始化、fixture/CLI 次数与 setup/call/teardown 时间。时间贡献可能重叠，不能直接当成
job 墙钟缩短量。保留上述完整 CPU 执行入口。候选决策和 baseline 证据见
[baseline.zh-CN.md](baseline.zh-CN.md)。

API 依据：[pytest hooks](https://docs.pytest.org/en/stable/reference/reference.html#hooks)、
[Actions attempt API](https://docs.github.com/en/rest/actions/workflow-runs#get-a-workflow-run-attempt)、
[`setup-uv` outputs](https://github.com/astral-sh/setup-uv#outputs)。
