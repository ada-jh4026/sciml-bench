# SciML Bench

在普通 CPU 上训练一维 PINN 和 FBPINN，对比均匀采样、全局 RAD 与子域配额 RAD，观察自适应采样是否让部分子域长期缺少训练点。

Train 1D PINNs and FBPINNs on a CPU. Compare uniform sampling, global RAD and subdomain quota RAD to see which subdomains consistently receive too few training points.

![Burgers · FBPINN · Subdomain Quota RAD · Seed 11](docs/dashboard.png)

## 快速启动 / Quick start

在项目根目录使用 Python 3.10+。第一阶段测试已通过的环境可跳过安装。
Use Python 3.10+ from the project root. Skip installation if the stage-one tests already pass.

```powershell
git clone https://github.com/ada-jh4026/sciml-bench.git
Set-Location sciml-bench
python -m pip install -r requirements.txt
python -m streamlit run dashboard/app.py --server.address 127.0.0.1
```

打开终端打印的地址（通常为 [http://127.0.0.1:8501](http://127.0.0.1:8501)）。右上角切换简体中文或 English。按 Ctrl+C 停止服务。
Open the URL printed in the terminal, usually [http://127.0.0.1:8501](http://127.0.0.1:8501). Choose the language at the top right. Press Ctrl+C to stop.

## 使用

1. **发起新实验**。首次可直接运行默认实验。自定义时先选方程、模型、采样器，再填写组名、超参和种子（如 `11 23 37`）。建议每套配置使用独立组名。训练期间页面显示最近 30 行日志，完成后自动刷新。
2. **单次实验诊断**。侧栏选择实验组与运行，切换训练步数或实际耗时，查看指定轮次的采样密度。若从命令行训练，完成后点击「刷新记录」。
3. **子域饥饿监控**。选择 FBPINN。归一化负载比等于实际点数除以该支集的均匀预期点数。虚线为 1，持续偏低才值得进一步排查。重叠区的点分别计入每个覆盖它的子域。
4. **多实验排行榜**。先选问题，再选实验组。表格和散点图均使用各组每个种子的最新一次运行，原始表保留全部记录。总耗时含采样、训练和评估，不含模型与 Adam 初始化、最终文件写入。第一阶段未单独计时评估。

## Usage

1. **New experiment**. Run the defaults or choose an equation, model and sampler before entering a group, settings and seeds such as `11 23 37`. Use a separate group for each configuration. The last 30 log lines stream during training. Results refresh on completion.
2. **Diagnostics**. Choose a group and run in the sidebar. Switch between steps and wall time or inspect the sampling density for a particular round. Click Refresh after a CLI run finishes.
3. **Subdomain starvation**. Choose an FBPINN run. Normalized load divides each count by its expected count under uniform sampling. Look for sustained dips below the dashed line at 1. Overlapping supports each count shared points.
4. **Leaderboard**. Select one problem, then the groups to compare. Medians and scatter points use the latest run per group and seed. The raw table retains every run. Wall time includes sampling, training and evaluation. It excludes model and Adam setup and final file writes. Stage one does not time evaluation separately.

## 命令行与测试 / CLI and tests

```powershell
python run.py --config configs/default.yaml --seeds 11 23 37
python -m pytest -q
```

默认读写 `runs/<exp_group>/<run_id>/`。如 CLI 使用了 `--runs-dir`，启动看板前将环境变量 `SCIML_RUNS_DIR` 指向相同目录。
Runs live in `runs/<exp_group>/<run_id>/`. For a custom CLI `--runs-dir`, set `SCIML_RUNS_DIR` to that directory before starting the dashboard.
