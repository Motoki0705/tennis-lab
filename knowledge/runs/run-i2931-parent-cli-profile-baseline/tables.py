"""Tables of the i2931 node, computed only from the files of this run directory.

usage (from the repository root, with the driver of the measured revision):
    .venv/bin/python knowledge/runs/run-i2931-parent-cli-profile-baseline/tables.py \
        knowledge/runs/run-i2931-parent-cli-profile-baseline
It also checks that the saved summaries equal the ones recomputed from rows.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

DRIVER = Path("tests/benchmarks/agents_ops/parent_profile.py").resolve()
spec = importlib.util.spec_from_file_location("parent_profile", DRIVER)
assert spec and spec.loader
driver = importlib.util.module_from_spec(spec)
sys.modules["parent_profile"] = driver
spec.loader.exec_module(driver)

COMMANDS = driver.COMMANDS
run = Path(sys.argv[1])


def rows(pattern: str) -> list[dict]:
    return [
        json.loads(line)
        for path in sorted(run.glob(pattern))
        for line in path.read_text().splitlines()
    ]


branch_rows = rows("rows-branch*.jsonl")
main_rows = rows("rows-main*.jsonl")
branch = driver.summarize(branch_rows)["conditions"]
main = driver.summarize(main_rows)["conditions"]
saved = json.loads((run / "summary-branch.json").read_text())
assert saved["conditions"] == branch, "summary-branch.json differs from its rows"
saved_main = json.loads((run / "summary-main.json").read_text())
assert saved_main["conditions"] == main, "summary-main.json differs from its rows"


def pick(conditions, command, c, latency, cache="warm", overhead_=False, enabled=True):
    (entry,) = [
        x
        for x in conditions
        if (x["command"], x["concurrency"], x["latency_ms"], x["cache"])
        == (command, c, latency, cache)
        and x["overhead"] == overhead_
        and x["metrics_enabled"] == enabled
    ]
    return entry


def f2(v):
    return "—" if v is None else f"{v:.2f}"


out = []
w = out.append
w("### c5 l50 warm")
w(
    "| コマンド | CPU p50 / p95 (s) | 壁時計 p50 / p95 (s) | GitHub要求 p50 | registry索引の読込 p50 | registryの読込量 p50 | lock待ち p95 (s) | peak RSS p95 |"
)
w("|---|---|---|---|---|---|---|---|")
for command in COMMANDS:
    x = pick(branch, command, 5, 50)
    w(
        f"| {command} | {f2(x['cpu_p50'])} / {f2(x['cpu_p95'])} | {f2(x['wall_p50'])} / {f2(x['wall_p95'])} | "
        f"{x['github_requests_p50']:.0f} | {x['registry_reads_p50']:.0f} | {x['registry_bytes_p50'] / 1e6:,.0f} MB | "
        f"{f2(x['lock_wait_p95'])} | {x['rss_mib_p95']:.0f} MiB |"
    )
errors = sum(c["errors"] for c in branch)
processes = sum(c["processes"] for c in branch)
w(
    f"\nerrors {errors} / {processes} (+ profiled {sum(1 for r in branch_rows if r['profile_clock'])})"
)

# Component table at the p95 process, with the github split.
w("\n### p95 components")
label = {
    "registry": "registry",
    "github.http": "GitHub HTTP client",
    "github.other": "GitHub応答の処理",
    "import": "import",
    "interpreter_startup": "interpreterの起動",
    "subprocess": "子プロセス",
    "other_sections": "その他の区間",
    "unattributed": "unattributed",
    "children_and_exit": "子のCPUと終了処理",
}
w("| 部品 | " + " | ".join(COMMANDS) + " |")
w("|---" * (len(COMMANDS) + 1) + "|")
p95rows = {}
for command in COMMANDS:
    members = [
        r
        for r in branch_rows
        if r["command"] == command
        and (r["concurrency"], r["latency_ms"], r["cache"]) == (5, 50, "warm")
        and not r["overhead"]
        and r["profile_clock"] is None
        and not r["error"]
    ]
    p95rows[command] = driver.at_rank(members, 0.95)
    assert (
        driver.groups_of(p95rows[command])
        == pick(branch, command, 5, 50)["at_cpu_p95"]["groups"]
    )


def split(row):
    g = dict(driver.groups_of(row))
    comps = row["metrics"]["components_cpu"]
    http = comps.get("github.http", 0.0)
    g["github.http"] = http
    g["github.other"] = g.pop("github") - http
    return g


for key in label:
    cells = []
    for command in COMMANDS:
        row = p95rows[command]
        v = split(row)[key]
        cells.append(f"{v:.2f} ({v / row['cpu_seconds']:.0%})")
    w(f"| {label[key]} | " + " | ".join(cells) + " |")
w("| 合計 | " + " | ".join(f"{p95rows[c]['cpu_seconds']:.2f}" for c in COMMANDS) + " |")
w(
    "| 壁時計 | "
    + " | ".join(f"{p95rows[c]['wall_seconds']:.2f}" for c in COMMANDS)
    + " |"
)
for command in ("register", "delegate", "review-request"):
    comps = p95rows[command]["metrics"]["components_cpu"]
    reg = {
        k: round(v, 2)
        for k, v in sorted(comps.items(), key=lambda i: -i[1])
        if k.startswith("registry.") or k == "state.serialize"
    }
    w(f"{command} registry parts: {reg}")
    w(f"{command} p95 row locks: {p95rows[command]['metrics']['locks']}")

# Means over all processes for comparison.
w(
    "\nmean groups (c5 l50 warm): "
    + json.dumps({c: pick(branch, c, 5, 50)["groups_mean"] for c in COMMANDS})
)

w("\n### conditions: CPU p95 / wall p95")
keys = [
    (1, 50, "warm"),
    (5, 0, "warm"),
    (5, 50, "warm"),
    (5, 200, "warm"),
    (10, 50, "warm"),
    (5, 50, "cold"),
]
w(
    "| コマンド | "
    + " | ".join(
        f"c{c}・{lat} ms{'・cold' if k == 'cold' else ''}" for c, lat, k in keys
    )
    + " |"
)
w("|---" * (len(keys) + 1) + "|")
for command in COMMANDS:
    cells = []
    for c, lat, k in keys:
        x = pick(branch, command, c, lat, k)
        cells.append(f"{f2(x['cpu_p95'])} / {f2(x['wall_p95'])}")
    w(f"| {command} | " + " | ".join(cells) + " |")
w(
    "c1 l50 cpu p50: "
    + ", ".join(f"{c} {pick(branch, c, 1, 50)['cpu_p50']:.2f}" for c in COMMANDS)
)
for c in (5, 1, 10):
    x = pick(branch, "delegate", c, 50)
    w(f"delegate c{c} locks: {json.dumps(x['locks'])}")
x = pick(branch, "register", 5, 0)
w(f"register c5 l0 locks: {json.dumps(x['locks'])}")
w(
    "register github p50 by concurrency: "
    + ", ".join(
        f"c{c} {pick(branch, 'register', c, 50)['github_requests_p50']}"
        for c in (1, 5, 10)
    )
)

w("\n### main vs branch: CPU p50 / wall p50")
w("| コマンド | main c1 | branch c1 | main c5 | branch c5 | main c10 | branch c10 |")
w("|---|---|---|---|---|---|---|")
for command in COMMANDS:
    cells = []
    for c in (1, 5, 10):
        for conds in (main, branch):
            x = pick(conds, command, c, 50)
            cells.append(f"{f2(x['cpu_p50'])} / {f2(x['wall_p50'])}")
    w(f"| {command} | " + " | ".join(cells) + " |")
w(
    "github p50 equal: "
    + str(
        all(
            pick(main, c, n, 50)["github_requests_p50"]
            == pick(branch, c, n, 50)["github_requests_p50"]
            for c in COMMANDS
            for n in (1, 5, 10)
        )
    )
)

# Metrics on/off rounds: rows-overhead-<pass><round>.jsonl, one file per round;
# each pass is summarized on its own.
passes = {}
for path in sorted(run.glob("rows-overhead-*.jsonl")):
    label = path.stem.removeprefix("rows-overhead-")
    passes.setdefault(label[0], []).append((int(label[1:]), path))
for name, files in sorted(passes.items()):
    files.sort()
    members = [
        json.loads(line) for _, path in files for line in path.read_text().splitlines()
    ]
    summary = driver.summarize(members)["conditions"]
    # Revisions in the order their rounds ran.
    revisions = list(dict.fromkeys(r["revision"] for r in members))
    w(f"\n### overhead pass {name} (c1 l0 warm): CPU p50 off / on (s), faults p50")
    w("| コマンド | " + " | ".join(r[:9] for r in revisions) + " |")
    w("|---" * (1 + len(revisions)) + "|")
    for command in ("status", "merge-status", "wait-worker"):
        cells = []
        for r in revisions:
            off, on = (
                next(
                    x
                    for x in summary
                    if x["revision"] == r
                    and x["command"] == command
                    and x["metrics_enabled"] == e
                    and x["overhead"]
                )
                for e in (False, True)
            )
            cells.append(
                f"{off['cpu_p50']:.3f} / {on['cpu_p50']:.3f} "
                f"({on['cpu_p50'] / off['cpu_p50'] - 1:+.1%}; "
                f"flt {on['minflt_p50'] - off['minflt_p50']:+,.0f}; "
                f"n={off['processes']}/{on['processes']})"
            )
        w(f"| {command} | " + " | ".join(cells) + " |")
    for number, path in files:
        rows_ = [json.loads(line) for line in path.read_text().splitlines()]
        cells = []
        for command in ("status", "merge-status", "wait-worker"):
            pair = [
                driver.percentile(
                    sorted(
                        r["cpu_seconds"]
                        for r in rows_
                        if r["command"] == command and r["metrics_enabled"] == e
                    ),
                    0.5,
                )
                for e in (False, True)
            ]
            cells.append(f"{command} {pair[0]:.3f}/{pair[1]:.3f}")
        w(f"  {path.name} {rows_[0]['revision'][:9]}: " + ", ".join(cells))

# Branch baseline's own overhead batches (all six commands, c1 l0, 3 repeats).
w("\nbranch baseline overhead batches CPU p50 off/on:")
for command in COMMANDS:
    off, on = (pick(branch, command, 1, 0, "warm", True, e) for e in (False, True))
    w(
        f"  {command}: {off['cpu_p50']:.3f} / {on['cpu_p50']:.3f} ({on['cpu_p50'] / off['cpu_p50'] - 1:+.1%}) faults {off['minflt_p50']:.0f} / {on['minflt_p50']:.0f} n={off['processes']}/{on['processes']}"
    )

profile = json.loads((run / "profile-branch.json").read_text())
w("\n### profiles")
for name, p in profile.items():
    groups = {k: round(v["share"], 3) for k, v in list(p["groups"].items())[:8]}
    w(
        f"{name} clock={p['clock']} n={p['processes']} total={p['total_tottime']:.2f}: {groups}"
    )
# Hardware counters (counters.py): c1, full-scale state, metrics off and on.
counters = rows("counters.jsonl")


def median(values):
    ordered = sorted(values)
    return driver.percentile(ordered, 0.5)


w("\n### counters (median of 3; instructions and cycles in millions)")
w(
    "| コマンド | 版 | 命令 off / on | cycles off / on | page fault off / on | CPU off / on (s) |"
)
w("|---|---|---|---|---|---|")
revs = list(dict.fromkeys(r["revision"] for r in counters))
for command in COMMANDS:
    for rev in revs:
        sel = [r for r in counters if r["revision"] == rev and r["command"] == command]
        if not sel:
            continue
        cell = {}
        for key in ("instructions", "cycles", "page_faults", "cpu"):
            pair = []
            for enabled in (False, True):
                values = [
                    r["user_seconds"] + r["system_seconds"] if key == "cpu" else r[key]
                    for r in sel
                    if r["metrics_enabled"] == enabled
                ]
                pair.append(median(values))
            cell[key] = pair
        i, c, f, t = (cell[k] for k in ("instructions", "cycles", "page_faults", "cpu"))
        w(
            f"| {command} | {rev[:9]} | {i[0] / 1e6:,.0f} / {i[1] / 1e6:,.0f} ({i[1] / i[0] - 1:+.1%}) | "
            f"{c[0] / 1e6:,.0f} / {c[1] / 1e6:,.0f} ({c[1] / c[0] - 1:+.1%}) | "
            f"{f[0]:,.0f} / {f[1]:,.0f} ({f[1] - f[0]:+,.0f}) | {t[0]:.2f} / {t[1]:.2f} |"
        )


# Projection: the p95 process with its registry CPU replaced by one full read
# and one save of the largest record, in Rust and in Python (primitives.jsonl).
primitives = rows("primitives.jsonl")


def best(impl, key):
    return min(r[key] for r in primitives if r["impl"] == impl and key in r)


one_pass = {
    impl: best(impl, "read_all_seconds")
    + best(impl, "utf8_all_seconds")
    + best(impl, "parse_all_seconds")
    + best(impl, "serialize_largest_seconds")
    for impl in ("rust", "python")
}
w(
    "\n### projection (registry -> one read and one save): "
    + ", ".join(f"{k} {v:.3f} s" for k, v in one_pass.items())
)
w("| コマンド | 今 | 見込み（Rust） | 倍率 | 読み方だけ直したPython版 |")
w("|---|---|---|---|---|")
for command in COMMANDS:
    row = p95rows[command]
    rest = row["cpu_seconds"] - driver.groups_of(row)["registry"]
    rust, python = rest + one_pass["rust"], rest + one_pass["python"]
    w(
        f"| {command} | {row['cpu_seconds']:.2f} | {rust:.2f} | "
        f"{row['cpu_seconds'] / rust:.1f} | {python:.2f} |"
    )

# Real host, read-only commands (host-metrics.jsonl): ranges over the runs.
host = rows("host-metrics.jsonl")


def span(values):
    low, high = min(values), max(values)
    return f"{low:.2f}" if f"{low:.2f}" == f"{high:.2f}" else f"{low:.2f}〜{high:.2f}"


w("\n### host")
w(
    "| コマンド | CPU (s) | 壁時計 (s) | registry | import | GitHub | unattributed | "
    "GitHub要求 | GitHubの待ち (s) | progression_state |"
)
w("|---|---|---|---|---|---|---|---|---|---|")
for command in ("status", "merge-status"):
    sel = [r for r in host if r["command"] == command]
    cpu = [
        r["resources"]["self"]["user_seconds"]
        + r["resources"]["self"]["system_seconds"]
        for r in sel
    ]

    def part(prefix, sel=sel):
        return [
            sum(
                v["cpu_seconds"]
                for k, v in r["components"].items()
                if k == prefix or k.startswith(prefix + ".")
            )
            for r in sel
        ]

    progression = {
        (
            r["files"].get("progression_state", {}).get("count", 0),
            r["files"].get("progression_state", {}).get("bytes", 0),
        )
        for r in sel
    }
    w(
        f"| {command} | {span(cpu)} | {span([r['elapsed_seconds'] for r in sel])} | "
        f"{span(part('registry'))} | {span(part('import'))} | {span(part('github'))} | "
        f"{span([r['unattributed_cpu_seconds'] for r in sel])} | "
        f"{sorted({r['github_requests'] for r in sel})} | "
        f"{span([r['github_seconds'] for r in sel])} | {sorted(progression)} |"
    )
print("\n".join(out))
