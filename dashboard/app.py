"""Local Streamlit viewer. Only run.py imports PyTorch and trains models."""

import json
import math
import os
import re
import subprocess
import sys
from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yaml


ROOT = Path(__file__).resolve().parents[1]
RUNS = Path(os.environ.get("SCIML_RUNS_DIR", ROOT / "runs")).resolve()
DEFAULTS = yaml.safe_load((ROOT / "configs/default.yaml").read_text(encoding="utf-8"))
NAMES = {
    "poisson_1d": "Poisson",
    "multiscale_1d": "Multiscale",
    "burgers_1d": "Burgers",
    "single_pinn": "SinglePINN",
    "fbpinn": "FBPINN",
    "uniform": "Uniform",
    "global_rad": "Global RAD",
    "subdomain_quota_rad": "Subdomain Quota RAD",
}
COLORS = ["#3187E4", "#E87534", "#0CA38F", "#A173DB", "#D84A87", "#8AAB32", "#4F9DB9", "#CB920B"]


def tr(zh, en):
    return en if st.session_state.get("language") == "English" else zh


def select(key, label, options, *, column=st, index=0, format_func=str):
    """Remember the logical choice even when a translated widget gets a new label."""
    saved = st.session_state.get(key)
    if saved in options:
        index = options.index(saved)
    value = column.selectbox(label, options, index=index, format_func=format_func)
    st.session_state[key] = value
    return value


def read_runs():
    """Read summaries only. Open the larger NPZ files for the selected run on demand."""
    runs, skipped = [], []
    for file in sorted(RUNS.glob("*/*/config.json"), key=lambda f: f.parent.name, reverse=True):
        path = file.parent
        try:
            cfg = json.loads(file.read_text(encoding="utf-8"))
            if cfg["status"] != "completed":
                skipped.append(f"{path.name} · {cfg['status']}")
                continue
            if not all((path / name).is_file() for name in ("sampling_history.npz", "final_eval.npz")):
                raise ValueError(tr("缺少 NPZ 文件", "Missing NPZ files"))
            metrics = pd.read_csv(path / "metrics.csv")
            last = metrics.iloc[-1]
            wall = cfg["total_wall_time_sec"]
            row = {
                "问题": cfg["problem"]["name"],
                "实验组": cfg["exp_group"],
                "种子": cfg["seed"],
                "运行 ID": path.name,
                "Rel-L2": last["rel_l2"],
                "中心最大误差": last["center_max_err"],
                "参数量": cfg["num_parameters"],
                "总耗时 (s)": wall,
                "筛点占比 (%)": 100 * cfg["total_sampling_time_sec"] / wall,
            }
            # An optional cumulative evaluation timer, never inferred by subtraction.
            evaluation = cfg.get("total_eval_time_sec", cfg.get("total_evaluation_time_sec"))
            if evaluation is not None:
                row["评估耗时 (s)"] = evaluation
            runs.append(dict(path=path, cfg=cfg, metrics=metrics, row=row))
        except (KeyError, IndexError, OSError, TypeError, ValueError, ZeroDivisionError) as exc:
            skipped.append(f"{path.name} · {exc}")
    return runs, skipped


def choose_run(runs, skipped):
    with st.sidebar:
        st.subheader(tr("诊断记录", "Run selection"))
        st.caption(tr("选择前两个页面使用的实验", "For diagnostics and subdomain monitoring"))
        if skipped:
            with st.expander(tr(f"未纳入的运行 · {len(skipped)}", f"Excluded runs · {len(skipped)}")):
                st.text("\n".join(skipped))
        if not runs:
            st.caption(tr("尚无已完成的实验。", "No completed runs yet."))
            return None
        groups = list(dict.fromkeys((r["row"]["问题"], r["row"]["实验组"]) for r in runs))
        problem, group = select(
            "diagnosis_group",
            tr("实验组", "Experiment group"),
            groups,
            format_func=lambda pair: f"{NAMES[pair[0]]} · {pair[1]}",
        )
        choices = {r["path"].name: r for r in runs if (r["row"]["问题"], r["row"]["实验组"]) == (problem, group)}

        def run_label(name):
            stamp = pd.to_datetime(name.split("_")[0], format="%Y%m%dT%H%M%S%fZ", errors="coerce")
            date = name if pd.isna(stamp) else stamp.strftime("%m-%d %H:%M:%S")
            return f"Seed {choices[name]['row']['种子']} · {date}"

        run_id = select("diagnosis_run", tr("运行记录（UTC）", "Run (UTC)"), list(choices), format_func=run_label)
        run = choices[run_id]
        c = run["cfg"]
        st.divider()
        st.markdown(f"**{NAMES[c['model']['name']]}**  ·  {NAMES[c['sampler']['name']]}")
        st.caption(
            f"{c['model']['activation']}  ·  {c['problem']['bc_mode']} {tr('边界','BC')}  ·  "
            f"{c['num_parameters']:,} {tr('个参数','parameters')}"
        )
        st.caption(
            f"{c['training']['num_points']} {tr('点 / 轮','points per round')}  ·  "
            f"{int(run['metrics'].iloc[-1]['step']):,} {tr('步','steps')}"
        )
        with st.expander(tr("完整配置与计时", "Configuration and timing")):
            st.json(c)
        return run


def chart(fig, title, xlabel, ylabel, *, log=False, height=320):
    fig.update_layout(
        title=dict(text=title, x=0.02, font_size=16),
        height=height,
        colorway=COLORS,
        font=dict(family="Segoe UI, Microsoft YaHei, sans-serif", size=12),
        margin=dict(l=15, r=16, b=15, t=72),
        hovermode="x unified",
        legend=dict(orientation="h", y=1.01, yanchor="bottom", font_size=11),
        xaxis=dict(title=xlabel, automargin=True, showgrid=False, zeroline=False),
        yaxis=dict(
            title=ylabel,
            automargin=True,
            gridcolor="rgba(139,155,176,0.24)",
            zeroline=False,
            type="log" if log else "linear",
        ),
    )
    if log:
        fig.update_yaxes(tickformat=".3~g")
    if any(trace.mode == "markers" for trace in fig.select_traces(selector=dict(type="scatter"))):
        fig.update_layout(hovermode="closest")
    st.plotly_chart(fig, use_container_width=True, theme="streamlit", config={"displaylogo": False})


def line(fig, x, y, label, color=0, *, dash="solid", markers=False, steps=None):
    hover = label + " · %{y:.5g}"
    if steps is not None:
        hover += " · step %{customdata}"
    # Plain lists keep Plotly 6's binary arrays out of Streamlit 1.33's older JS renderer.
    fig.add_scatter(
        x=x.tolist(),
        y=y.tolist(),
        name=label,
        customdata=steps.tolist() if steps is not None else None,
        hovertemplate=hover + "<extra></extra>",
        mode="lines+markers" if markers or len(x) == 1 else "lines",
        marker_size=5,
        line=dict(color=COLORS[color % len(COLORS)], width=2, dash=dash),
    )


def diagnostics(run, final, history):
    m, row = run["metrics"], run["row"]
    a, b, c, d = st.columns(4)
    a.metric("Rel-L2", f"{row['Rel-L2']:.3e}")
    b.metric(tr("中心最大误差", "Peak center error"), f"{row['中心最大误差']:.3e}")
    c.metric(tr("总耗时", "Wall time"), f"{row['总耗时 (s)']:.3f} s")
    d.metric(tr("筛点占比", "Sampling share"), f"{row['筛点占比 (%)']:.2f}%")

    left, right = st.columns(2)
    with left:
        axes = {"step": tr("训练步数", "Steps"), "wall_time_sec": tr("实际耗时 (s)", "Wall time (s)")}
        axis = st.radio(
            tr("收敛曲线横轴", "Convergence axis"),
            list(axes),
            horizontal=True,
            index=int(st.session_state.get("axis") == "wall_time_sec"),
            format_func=axes.get,
        )
        st.session_state["axis"] = axis
    with right:
        steps = history["steps"]
        label = tr("第 {} 轮", "Round {}")
        i = select(
            "round",
            tr("采样密度对应轮次", "Sampling round"),
            range(len(steps)),
            index=len(steps) - 1,
            format_func=lambda j, fmt=label: fmt.format(j + 1) + f" · step {steps[j]}",
        )
    x = final["x"]
    left, right = st.columns(2)
    with left:
        fig = go.Figure()
        for key, label, color in [
            ("loss", tr("总损失", "Loss"), 0),
            ("rel_l2", "Rel-L2", 1),
            ("val_pde_loss", tr("验证集 PDE", "Validation PDE"), 2),
            ("bc_loss", tr("边界损失", "BC loss"), 3),
        ]:
            if (m[key] > 0).any():
                line(fig, m[axis], m[key].where(m[key] > 0), label, color, markers=len(m) < 60)
        chart(
            fig,
            tr("训练损失与真实误差", "Training loss and true error"),
            axes[axis],
            tr("对数尺度", "Log scale"),
            log=True,
        )
        st.caption(
            tr(
                "误差在固定的 1,001 个验证点上计算。对数图只显示正值。",
                "Errors use 1,001 fixed validation points. Only positive values appear on the log scale.",
            )
        )
    with right:
        fig = go.Figure()
        line(fig, x, final["u_exact"], tr("解析解", "Exact"), 0)
        line(fig, x, final["u_pred"], tr("预测解", "Prediction"), 1, dash="dash")
        chart(fig, tr("最终解", "Final solution"), "x", "u(x)")
        st.caption(
            tr(f"全域最大绝对误差 {m.iloc[-1]['max_err']:.3e}", f"Maximum absolute error {m.iloc[-1]['max_err']:.3e}")
        )
    left, right = st.columns(2)
    with left:
        fig = go.Figure()
        for j, (key, label) in enumerate(
            [("residual", tr("绝对残差", "Absolute residual")), ("abs_error", tr("绝对误差", "Absolute error"))]
        ):
            v = np.abs(final[key])
            line(fig, x, v / v.max() if v.max() else v, label, j)
        chart(
            fig, tr("残差与误差的空间分布", "Residual and error profiles"), "x", tr("各自峰值归一化", "Fraction of own peak")
        )
        st.caption(
            tr(
                "仅比峰值位置与分布，不比绝对量级。",
                "Compare peak locations and spatial patterns only. Magnitudes are scaled independently.",
            )
        )
    with right:
        points = history["x_colloc"][i]
        fig = go.Figure(
            go.Histogram(
                x=points.tolist(),
                histnorm="probability density",
                xbins=dict(start=x[0], end=x[-1], size=(x[-1] - x[0]) / 32),
                marker_color=COLORS[2],
            )
        )
        fig.update_layout(bargap=0.08)
        fig.update_xaxes(range=[x[0], x[-1]])
        chart(fig, tr("采样点空间密度", "Sampling density"), "x", tr("概率密度", "Probability density"))
        ms = history["sampling_time_sec"][i] * 1000
        st.caption(
            tr(
                f"第 {i+1} 轮共 {len(points)} 点，采样用时 {ms:.2f} ms。",
                f"Round {i+1} · {len(points)} points sampled in {ms:.2f} ms.",
            )
        )


def starvation(final, history):
    counts = history["counts"]
    expected = history["uniform_expected_counts"]
    if expected.shape != (counts.shape[1],) or not np.isfinite(expected).all() or np.any(expected <= 0):
        st.warning(tr("均匀预期点数无效，无法计算归一化负载。", "Invalid expected counts. Normalized load is unavailable."))
        return
    load = counts / expected
    steps = history["steps"]
    rounds = np.arange(1, len(steps) + 1)
    labels = [tr(f"子域 {j}", f"D{j}") for j in range(counts.shape[1])]
    st.caption(
        tr(
            "归一化负载比 = 实际点数 / 均匀预期点数。虚线 1 表示均匀基准，持续低于 1 的子域值得关注。" "重叠区的点分别计入各支集，因此各子域点数之和可能超过总采样点数。",
            "Normalized load = actual count / expected count under uniform sampling. "
            "Look for subdomains consistently below the dashed baseline at 1. "
            "A point in overlapping supports counts toward each, so counts can sum to more than the sample size.",
        )
    )
    left, right = st.columns(2)
    for col, values, title, unit in [
        (left, counts, tr("各子域实际点数", "Points per subdomain"), tr("点数", "Points")),
        (right, load, tr("归一化负载比", "Normalized load ratio"), tr("相对均匀预期", "Actual / expected")),
    ]:
        with col:
            fig = go.Figure()
            for j, label in enumerate(labels):
                line(fig, rounds, values[:, j], label, j, markers=True, steps=steps)
                if values is load:
                    fig.data[-1].customdata = np.column_stack([steps, counts[:, j]]).tolist()
                    fig.data[-1].hovertemplate = (
                        label
                        + " · %{y:.3f} (%{customdata[1]} / "
                        + f"{expected[j]:.2f}"
                        + ") · step %{customdata[0]}<extra></extra>"
                    )
            if values is load:
                fig.add_hline(y=1.0, line_dash="dash", line_color="#8999B1", line_width=2)
            fig.update_yaxes(rangemode="tozero")
            fig.update_xaxes(
                tickformat="d",
                tick0=1,
                dtick=max(1, math.ceil(len(rounds) / 8)),
                range=[0.7, len(rounds) + 0.3],
            )
            chart(fig, title, tr("采样轮次", "Sampling round"), unit)
    with left:
        fig = go.Figure()
        line(
            fig,
            rounds,
            history["min_fraction"],
            tr("最少点数 / 总点数", "Min / total"),
            1,
            markers=True,
            steps=steps,
        )
        line(fig, rounds, history["min_max_ratio"], tr("最少 / 最多", "Min / max"), 0, markers=True, steps=steps)
        fig.update_xaxes(
            tickformat="d", tick0=1, dtick=max(1, math.ceil(len(rounds) / 8)), range=[0.7, len(rounds) + 0.3]
        )
        fig.update_yaxes(tickformat=".0%", range=[0, 1.04])
        chart(
            fig,
            tr("子域饥饿指标", "Starvation indicators"),
            tr("采样轮次", "Sampling round"),
            tr("点数占比", "Point fraction"),
        )
    with right:
        fig = go.Figure()
        for j, label in enumerate(labels):
            line(fig, final["x"], final["window_weights"][:, j], label, j)
        chart(fig, tr("窗函数重叠", "Window overlap"), "x", "ωⱼ(x)")
    for col, key, title in [
        (left, "local_max_err", tr("局部最大绝对误差", "Local maximum absolute error")),
        (right, "local_l2", tr("局部 L2 误差", "Local L2 error")),
    ]:
        with col:
            fig = go.Figure(
                go.Bar(
                    x=labels,
                    y=final[key].tolist(),
                    marker_color=[COLORS[j % len(COLORS)] for j in range(len(labels))],
                )
            )
            chart(fig, title, tr("子域", "Subdomain"), tr("误差", "Error"), height=260)
    st.caption(
        tr(
            "局部 L2 为支集内验证点误差向量的二范数。不同支集包含的验证点数量可能不同。",
            "Local L2 is the Euclidean norm of the error vector on each support. The number of validation points can vary by support.",
        )
    )


def result_table(frame):
    formats = {"Rel-L2": "%.4e", "中心最大误差": "%.4e", "总耗时 (s)": "%.4f", "评估耗时 (s)": "%.4f", "筛点占比 (%)": "%.2f"}
    names = {
        "实验组": "Group",
        "运行 ID": "Run ID",
        "种子": "Seed",
        "种子数": "Seeds",
        "中心最大误差": "Peak center error",
        "参数量": "Parameters",
        "总耗时 (s)": "Wall time (s)",
        "筛点占比 (%)": "Sampling (%)",
        "评估耗时 (s)": "Evaluation (s)",
        "参与汇总": "Included",
    }
    translate = lambda k: tr(k, names.get(k, k))
    st.dataframe(
        frame.rename(columns=translate),
        hide_index=True,
        use_container_width=True,
        column_config={
            translate(k): st.column_config.NumberColumn(format=v) for k, v in formats.items() if k in frame
        },
    )


def leaderboard(runs):
    data = pd.DataFrame([r["row"] for r in runs])
    left, right = st.columns([1, 3])
    problem = select(
        "ranking_problem",
        tr("问题（Problem）", "Problem"),
        data["问题"].unique().tolist(),
        column=left,
        format_func=NAMES.get,
    )
    data = data[data["问题"] == problem]
    groups = sorted(data["实验组"].unique())
    key = f"groups_{problem}"
    saved = [g for g in st.session_state.get(key, groups) if g in groups]
    chosen = right.multiselect(tr("对比实验组", "Compare groups"), groups, default=saved)
    st.session_state[key] = chosen
    if not chosen:
        st.info(tr("请选择至少一个实验组。", "Select at least one experiment group."))
        return
    raw = data[data["实验组"].isin(chosen)].drop(columns="问题").copy()
    # read_runs returns newest first. Replays must not overweight one seed.
    included = ~raw.duplicated(["实验组", "种子"])
    latest = raw[included]
    fields = ["Rel-L2", "中心最大误差", "参数量", "总耗时 (s)", "筛点占比 (%)"]
    if "评估耗时 (s)" in raw and raw["评估耗时 (s)"].notna().any():
        fields.append("评估耗时 (s)")
        note = tr(
            "评估耗时已计入总耗时。缺失值留空，该列中位数只取有记录的种子。",
            "Evaluation is included in wall time. Missing evaluation times are blank and excluded from that column's median.",
        )
    else:
        note = tr("所选日志未单独记录评估耗时。", "The selected runs do not report evaluation time separately.")
    grouped = latest.groupby("实验组")
    medians = grouped[fields].median().sort_values("Rel-L2")
    medians.insert(0, "种子数", grouped.size())
    st.markdown(tr("#### 实验组中位数", "#### Group medians"))
    st.caption(
        tr(
            "总耗时从首次采样前计至末次评估结束，包含训练、筛点和评估，不含模型与 Adam 初始化、最终文件写入。" "筛点占比 = 累计采样耗时 / 总耗时。",
            "Wall time runs from the first sampling call through the last evaluation. It includes training, "
            "sampling and evaluation, excluding model and Adam setup and final file writes. "
            "Sampling share = cumulative sampling time / wall time. ",
        )
        + note
    )
    if not included.all():
        raw["参与汇总"] = included
        st.info(
            tr(
                "同组同种子重复运行时，仅最新结果进入中位数和散点图。下方保留全部原始记录。",
                "For repeated seeds within a group, the medians and chart use only the latest run. The table below includes every run.",
            )
        )
    configs = {}
    for run in runs:
        c = run["cfg"]
        if c["problem"]["name"] == problem and c["exp_group"] in chosen:
            settings = [c[k] for k in ("problem", "model", "sampler", "training")]
            configs.setdefault(c["exp_group"], set()).add(json.dumps(settings, sort_keys=True))
    mixed = [name for name, settings in configs.items() if len(settings) > 1]
    if mixed:
        st.warning(tr("请核对以下组内的多套配置。", "Check the mixed configurations in these groups. ") + ", ".join(mixed))
    result_table(medians.reset_index())

    fig = go.Figure()
    for j, (name, row) in enumerate(medians.iterrows()):
        part = latest[latest["实验组"] == name]
        color = COLORS[j % len(COLORS)]
        fig.add_scatter(
            x=part["总耗时 (s)"].tolist(),
            y=part["Rel-L2"].tolist(),
            mode="markers",
            name=name,
            legendgroup=name,
            marker=dict(size=10, color=color, opacity=0.72),
            text=[f"Seed {s}" for s in part["种子"]],
            hovertemplate="%{text} · %{x:.4f} s · Rel-L2 %{y:.4e}",
        )
        fig.add_scatter(
            x=[row["总耗时 (s)"]],
            y=[row["Rel-L2"]],
            mode="markers",
            name=name,
            legendgroup=name,
            showlegend=False,
            marker=dict(size=17, symbol="diamond-open", color=color, line_width=2),
            hovertemplate=tr(
                "组中位数 · %{x:.4f} s · Rel-L2 %{y:.4e}", "Group median · %{x:.4f} s · Rel-L2 %{y:.4e}"
            ),
        )
    chart(
        fig,
        tr("精度与总耗时", "Accuracy vs. wall time"),
        tr("总耗时 (s，含筛点与评估)", "Wall time (s, including sampling and evaluation)"),
        "Rel-L2",
        log=(latest["Rel-L2"] > 0).all(),
        height=385,
    )
    st.caption(
        tr(
            "圆点表示单个种子，空心菱形表示各组的耗时中位数和误差中位数。越靠左下，耗时越短、误差越小。",
            "Dots show individual seeds. Open diamonds mark group medians for time and error. Lower left means faster runs with lower error.",
        )
    )
    st.markdown(tr("#### 逐种子原始结果", "#### Individual seed results"))
    cols = ["实验组", "种子", *fields, "运行 ID"]
    if "参与汇总" in raw:
        cols.append("参与汇总")
    result_table(raw.sort_values(["实验组", "种子"])[cols])


def parse_seeds(text):
    try:
        seeds = [int(v) for v in re.split(r"[\s,，]+", text.strip()) if v]
    except ValueError as exc:
        raise ValueError(tr("请用空格或逗号分隔整数种子。", "Separate integer seeds with spaces or commas.")) from exc
    if not seeds or not all(0 <= s < 2**32 for s in seeds):
        raise ValueError(
            tr("种子必须是 0 到 4294967295 之间的整数。", "Enter one or more integer seeds between 0 and 4294967295.")
        )
    if len(set(seeds)) != len(seeds):
        raise ValueError(tr("同一批次中存在重复种子，请移除重复项。", "Remove duplicate seeds from this batch."))
    return seeds


def launch(cfg, seeds):
    """Stream unbuffered CLI output. Close the temporary YAML before Windows reopens it."""
    log = st.empty()
    lines = deque(maxlen=30)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "config.yaml"
        path.write_text(yaml.safe_dump(cfg, allow_unicode=True), encoding="utf-8")
        cmd = [
            sys.executable,
            "-X",
            "utf8",
            "-u",
            str(ROOT / "run.py"),
            "--config",
            str(path),
            "--runs-dir",
            str(RUNS),
            "--seeds",
            *map(str, seeds),
        ]
        with st.spinner(
            tr(
                f"正在运行 {len(seeds)} 个种子，请等待本批次结束…",
                f"Running {len(seeds)} seed(s). Please wait for the batch to finish…",
            )
        ):
            with subprocess.Popen(
                cmd,
                cwd=ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            ) as process:
                for line_text in process.stdout:
                    lines.append(line_text.rstrip())
                    log.code("\n".join(lines), language="text")
    if process.returncode:
        st.error(
            tr(
                f"训练进程退出，返回码 {process.returncode}。请检查日志。",
                f"Training exited with code {process.returncode}. Check the log.",
            )
        )
        return
    st.session_state["last_batch"] = (cfg["exp_group"], seeds, "\n".join(lines))
    problem, group = cfg["problem"]["name"], cfg["exp_group"]
    st.session_state["diagnosis_group"] = (problem, group)
    st.session_state.pop("diagnosis_run", None)
    st.session_state["ranking_problem"] = problem
    groups = st.session_state.get(f"groups_{problem}")
    if groups is not None and group not in groups:
        st.session_state[f"groups_{problem}"] = [*groups, group]
    st.rerun()


def new_experiment():
    if "last_batch" in st.session_state:
        group, seeds, log = st.session_state["last_batch"]
        st.success(
            tr(
                f"已完成 {group}，种子 {seeds}。实验记录已刷新。",
                f"Completed {group} with seeds {seeds}. Results refreshed.",
            )
        )
        with st.expander(tr("最近一次训练日志", "Latest training log")):
            st.code(log, language="text")
    p, m, s, t = [DEFAULTS[k].copy() for k in ("problem", "model", "sampler", "training")]
    cols = st.columns(3)
    for col, cfg, title, options in [
        (cols[0], p, tr("方程", "Equation"), ["poisson_1d", "multiscale_1d", "burgers_1d"]),
        (cols[1], m, tr("模型", "Model"), ["single_pinn", "fbpinn"]),
        (cols[2], s, tr("采样器", "Sampler"), ["uniform", "global_rad", "subdomain_quota_rad"]),
    ]:
        cfg["name"] = select(
            "setup_" + options[0],
            title,
            options,
            column=col,
            index=options.index(cfg["name"]),
            format_func=NAMES.get,
        )
    auto_group = f"{p['name']}_{m['name']}_{s['name']}"
    if all(cfg["name"] == DEFAULTS[k]["name"] for cfg, k in zip((p, m, s), ("problem", "model", "sampler"))):
        auto_group = DEFAULTS["exp_group"]

    with st.form("training_form"):
        a, b = st.columns(2)
        group = (
            a.text_input(
                tr("实验组名（留空自动命名）", "Group name (blank for automatic)"), placeholder=auto_group
            ).strip()
            or auto_group
        )
        seed_text = b.text_input(
            tr("种子（多个用空格或逗号分隔）", "Seeds (space or comma separated)"), str(DEFAULTS["seed"])
        )
        a, b, c = st.columns(3)
        t["adam_steps"] = a.number_input(tr("Adam 步数", "Adam steps"), 1, value=t["adam_steps"])
        t["num_points"] = b.number_input(tr("每轮采样点数", "Points per round"), 1, value=t["num_points"])
        t["lr"] = c.number_input(
            tr("学习率", "Learning rate"), min_value=1e-10, value=float(t["lr"]), step=0.001, format="%.6g"
        )
        a, b, c = st.columns(3)
        m["num_subdomains"] = a.number_input(
            tr("子域数", "Subdomains") if m["name"] == "fbpinn" else tr("等分区间数", "Equal intervals"),
            1,
            value=m["num_subdomains"],
        )
        if m["name"] == "fbpinn":
            m["overlap_ratio"] = b.number_input(
                tr("重叠系数", "Overlap ratio"), 1.0001, value=m["overlap_ratio"], step=0.1
            )
        if p["name"] == "burgers_1d":
            p["nu"] = c.number_input(
                tr("黏性系数 ν", "Viscosity ν"), 1e-8, value=p["nu"], step=0.01, format="%.6g"
            )
        elif p["name"] == "multiscale_1d":
            u, v = st.columns(2)
            p["omega1"] = math.pi * u.number_input("ω₁ / π", value=p["omega1"] / math.pi, step=1.0)
            p["omega2"] = math.pi * v.number_input("ω₂ / π", value=p["omega2"] / math.pi, step=1.0)
        a, b, c = st.columns(3)
        s["resample_every"] = a.number_input(tr("重采样间隔", "Resample every"), 1, value=s["resample_every"])
        if s["name"] != "uniform":
            s["warmup_steps"] = b.number_input(
                tr("均匀预热步数", "Uniform warm-up steps"), 0, value=s["warmup_steps"]
            )
            if s["name"] == "subdomain_quota_rad":
                s["min_quota_ratio"] = c.number_input(
                    tr("保底配额比例", "Minimum quota ratio"), 0.0, 1.0, s["min_quota_ratio"], 0.05
                )
        with st.expander(tr("网络、边界与训练细节", "Network, boundary and training settings")):
            a, b, c = st.columns(3)
            m["hidden_dim"] = a.number_input(tr("隐藏层宽度", "Hidden width"), 1, value=m["hidden_dim"])
            m["num_layers"] = b.number_input(tr("隐藏层数", "Hidden layers"), 1, value=m["num_layers"])
            acts = ["tanh", "relu", "silu"]
            m["activation"] = c.selectbox(
                tr("激活函数", "Activation"), acts, index=acts.index(m["activation"].lower())
            )
            p["bc_mode"] = a.selectbox(
                tr("边界条件", "Boundary mode"), ["hard", "soft"], index=int(p["bc_mode"] == "soft")
            )
            t["bc_weight"] = b.number_input(tr("软边界权重", "Soft BC weight"), 0.0, value=t["bc_weight"])
            t["center_fraction"] = c.number_input(
                tr("中心区宽度占比", "Center width fraction"), 0.0001, 1.0, t["center_fraction"]
            )
            t["eval_every"] = a.number_input(tr("评估间隔", "Evaluate every"), 1, value=t["eval_every"])
            t["lbfgs_steps"] = b.number_input(tr("L-BFGS 步数", "L-BFGS steps"), 0, value=t["lbfgs_steps"])
            t["num_threads"] = c.number_input(tr("CPU 线程数", "CPU threads"), 1, value=t["num_threads"])
            if s["name"] != "uniform":
                a, b, c, d = st.columns(4)
                s["candidate_pool_size"] = a.number_input(
                    tr("候选池大小", "Candidate pool size"), 1, value=s["candidate_pool_size"]
                )
                s["k"] = b.number_input(tr("残差指数 k", "Residual exponent k"), 0.0, value=s["k"])
                s["c"] = c.number_input(tr("均匀偏置 c", "Uniform offset c"), 0.0, value=s["c"])
                s["grad_alpha"] = d.number_input(
                    tr("梯度权重 α", "Gradient weight α"), 0.0, value=s["grad_alpha"]
                )
        submitted = st.form_submit_button(tr("启动训练", "Start training"), type="primary")
    if not submitted:
        return
    try:
        if re.search(r'[<>:"/\\|?*\x00-\x1f]', group) or group.endswith(".") or Path(group).is_reserved():
            raise ValueError(tr("请使用有效的单层目录名作为实验组名。", "Use a valid single folder name for the group."))
        seeds = parse_seeds(seed_text)
        if s["name"] != "uniform" and t["adam_steps"] <= s["warmup_steps"]:
            st.warning(
                tr(
                    "预热步数覆盖全部 Adam 步数，本次不会触发自适应筛点。",
                    "Warm-up covers all Adam steps. Adaptive sampling will not run.",
                )
            )
        cfg = dict(exp_group=group, seed=seeds[0], problem=p, model=m, sampler=s, training=t)
        launch(cfg, seeds)
    except (ValueError, OSError) as exc:
        st.error(str(exc))


def main():
    st.set_page_config(page_title="SciML Bench · PINN & FBPINN", page_icon="∿", layout="wide")
    st.markdown(
        """
    <style>
    .block-container {padding:3.9rem clamp(1rem,3vw,3rem) 2rem; max-width:1520px}
    .brand {display:flex; gap:12px; align-items:center; font-weight:720; font-size:26px}
    .brand svg {border-radius:10px; background:#116DCA}
    .brand small {font-weight:400; font-size:14px; opacity:.7}
    [data-testid="stMetric"] {padding:12px 16px; border-radius:12px;
      border:1px solid rgba(118,142,163,.27); background:rgba(108,144,184,.05)}
    [data-testid="stMetricValue"] {font-size:1.5rem; font-variant-numeric:tabular-nums}
    [data-baseweb="tab-list"] {gap:1.6rem}
    [data-baseweb="tab"][aria-selected="true"] {color:#378DE5}
    [data-baseweb="tab-highlight"],[data-baseweb="tag"] {background:#146EC4}
    [data-testid="stPlotlyChart"],.stPlotlyChart {border:1px solid rgba(118,142,163,.27);
        border-radius:12px; overflow:hidden}
    button[kind="primary"],button[kind="primaryFormSubmit"] {background:#146EC4; border-color:#146EC4}
    @media (max-width:700px) {.brand small {display:none} [data-baseweb="tab-list"] {gap:.75rem}}
    </style>
    """,
        unsafe_allow_html=True,
    )
    top, languages, action = st.columns([4, 1.35, 1])
    languages.selectbox("语言 / Language", ["简体中文", "English"], key="language", label_visibility="collapsed")
    top.markdown(
        f"""
    <div class="brand"><svg width="38" height="38" viewBox="0 0 38 38">
    <path d="M5 21 Q11 -3 19 19 T33 17" fill="none" stroke="white" stroke-width="2.6"
      stroke-linecap="round"/><circle cx="19" cy="19" r="3" fill="#91E8DA"/></svg>
    SciML Bench <small>{tr("一维 PINN 实验室","1D PINN Lab")}</small></div>
    """,
        unsafe_allow_html=True,
    )
    action.button(tr("刷新记录", "Refresh"), use_container_width=True)
    runs, skipped = read_runs()
    run = choose_run(runs, skipped) if runs or skipped else None
    first, second, third, fourth = st.tabs(
        [
            tr("单次实验诊断", "Diagnostics"),
            tr("子域饥饿监控", "Subdomain starvation"),
            tr("多实验排行榜", "Leaderboard"),
            tr("发起新实验", "New experiment"),
        ]
    )
    if run is None:
        with first, st.container(border=True):
            st.subheader(tr("开始第一次实验", "Start your first experiment"))
            st.write(
                tr(
                    "可以直接运行默认配置，或在「发起新实验」中自定义方程、网络与采样策略。",
                    "Run the default configuration or choose the equation, network and sampler under New experiment.",
                )
            )
            p, m, s, t = (DEFAULTS[k] for k in ("problem", "model", "sampler", "training"))
            st.caption(
                f"{NAMES[p['name']]}  ·  {NAMES[m['name']]}  ·  {NAMES[s['name']]}  ·  "
                f"Adam {t['adam_steps']} {tr('步','steps')}  ·  Seed {DEFAULTS['seed']}"
            )
            if st.button(tr("运行默认实验", "Run default experiment"), type="primary"):
                launch(DEFAULTS, [DEFAULTS["seed"]])
        second.info(
            tr(
                "完成一次 FBPINN 训练后，即可查看子域负载与局部误差。",
                "Complete an FBPINN run to inspect subdomain loads and local errors.",
            )
        )
        third.info(
            tr("完成实验后，可按问题筛选多个实验组进行对比。", "After training, filter by problem and compare experiment groups.")
        )
    else:
        try:
            with np.load(run["path"] / "final_eval.npz", allow_pickle=False) as f:
                final = dict(f)
            with np.load(run["path"] / "sampling_history.npz", allow_pickle=False) as f:
                history = dict(f)
            with first:
                diagnostics(run, final, history)
            with second:
                if run["cfg"]["model"]["name"] == "fbpinn":
                    starvation(final, history)
                else:
                    st.info(
                        tr(
                            "子域监控仅用于 FBPINN。请从侧栏选择一条 FBPINN 记录。",
                            "Subdomain monitoring is available for FBPINN only. Select an FBPINN run in the sidebar.",
                        )
                    )
        except (OSError, KeyError, ValueError, IndexError, BadZipFile, EOFError) as exc:
            st.error(
                tr(f"无法读取所选记录的诊断数据，文件可能不完整。{exc}", f"Could not read diagnostics. Check the run files. {exc}")
            )
        with third:
            leaderboard(runs)
    with fourth:
        new_experiment()


if __name__ == "__main__":
    main()
