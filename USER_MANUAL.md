# AlphaCraft 用户手册 / User Manual

> 多智能体因子挖掘与评审系统 | Multi-Agent Factor Mining & Review System

---

## 目录 / TOC

- [快速开始 / Quick Start](#快速开始--quick-start)
- [核心概念 / Core Concepts](#核心概念--core-concepts)
- [CLI 命令 / CLI Commands](#cli-命令--cli-commands)
- [Dashboard 面板 / Dashboard Panels](#dashboard-面板--dashboard-panels)
- [因子表达式语法 / Factor Expression Syntax](#因子表达式语法--factor-expression-syntax)
- [配置 / Configuration](#配置--configuration)
- [FAQ](#faq)

---

## 快速开始 / Quick Start

### 安装 / Install

```bash
cd alphacraft
pip install -e .
```

### 设置 API Key / Set API Key

AlphaCraft 使用 LLM 驱动因子发现和辩论。支持 DeepSeek（推荐）、OpenAI、SiliconFlow、智谱。

```bash
# Windows PowerShell
$env:OPENAI_API_KEY="sk-your-key-here"

# Linux / Mac
export OPENAI_API_KEY="sk-your-key-here"
```

### 启动 / Launch

```bash
# CLI 演示（不需要 LLM）
alphacraft demo

# CLI 演示 + 跨市场验证
alphacraft demo --cross-market

# CLI 因子挖掘（需要 LLM）
alphacraft mine -d "Short-term reversal in CSI 300"

# Dashboard（需要 LLM）
streamlit run web/app.py
# 浏览器打开 http://localhost:8501
```

---

## 核心概念 / Core Concepts

### 因子表达式 / Factor Expression

AlphaCraft 使用函数调用语法描述因子：

```
rank(winsorize(ts_delta(close, 20), 0.01, 0.99))
```

这条表达式表示：
1. `ts_delta(close, 20)` — 计算收盘价 20 日变化
2. `winsorize(..., 0.01, 0.99)` — 在 1% 和 99% 分位数处截尾
3. `rank(...)` — 横截面排名，得到 [0, 1] 之间的因子值

### 因子生命周期 / Factor Lifecycle

```
出生(BIRTH) → 成长(GROWTH) → 成熟(MATURITY) → 衰退(DECLINE) → 死亡(DEAD)
```

- **出生**：首次发现，尚未验证
- **成长**：IC 稳定 > 0.02
- **成熟**：IC > 0.03 且波动可控，可投入生产
- **衰退**：IC < 0.015，发出警告
- **死亡**：IC < 0，自动退役

### 因子议会 / Factor Parliament

多头评审团（Bull Bench）、空头评审团（Bear Bench）和议长（Speaker）对候选因子进行多轮辩论：

| 轮次 | 主题 | 多头论证 | 空头质疑 |
|------|------|---------|---------|
| 1 | 统计有效性 | IC 显著，IR 达标 | p-hacking，多重检验 |
| 2 | 经济学逻辑 | 行为金融/风险溢价理论 | 伪相关，无因果 |
| 3 | 增量信息 | 与现有因子低相关 | 已被已有因子覆盖 |
| 4 | 稳健性 | 跨期/跨行业稳定 | 仅特定子集有效 |
| 5 | 实盘可行 | 换手可控，容量足够 | 交易成本侵蚀收益 |

### 三条发现路线 / Three Discovery Routes

| 路线 | 方法 | 优势 | 劣势 |
|------|------|------|------|
| **A (LLM)** | 假设驱动 | 有经济学含义 | 容易产出教科书因子 |
| **B (GFlowNet)** | 多样性采样 | 探索 LLM 想不到的组合 | 无可解释性 |
| **C (GAN)** | 对抗生成 | 高吞吐量筛选 | 容易过拟合 |

三条路线定期交换 Top-K 因子，互相注入多样性。

---

## CLI 命令 / CLI Commands

### `alphacraft demo` — 一键全链路演示

```bash
alphacraft demo -d "Multi-factor discovery across momentum and value"
alphacraft demo --cross-market    # 含跨国市场验证
```

运行 7 个阶段：Foundry → Parliament → Graph → Crowding → CrossMarket → Portfolio → Benchmark

### `alphacraft mine` — 因子挖掘

```bash
alphacraft mine -d "Short-term reversal in A-shares" -n 5 -k 3
```

- `-d` 研究方向描述
- `-n` 最大迭代次数（默认 5）
- `-k` 每次迭代最多处理几个假设（默认 3）

### `alphacraft debate` — 因子辩论

```bash
alphacraft debate -e "rank(ts_delta(close, 20))" -r 3
```

- `-e` 因子表达式
- `-r` 辩论轮次（默认 3）

### `alphacraft benchmark` — 学术基准对比

```bash
alphacraft benchmark
```

将发现的因子与 12 个学术基准（FF3/FF5/动量/质量/低波/流动性）对比，输出质量评分排名。

### `alphacraft zoo` — 因子动物园管理

```bash
alphacraft zoo list        # 列出活跃因子
alphacraft zoo info <id>   # 查看单个因子详情
alphacraft zoo stats       # 统计概览
```

---

## Dashboard 面板 / Dashboard Panels

启动后左侧导航栏有 4 个面板：

### 🧬 Factor Zoo Browser

- **注册因子**：输入表达式 → 点 Register
- **筛选**：按生命周期阶段、IC 阈值、关键词过滤
- **排序**：按 IC、创建时间、复杂度排序
- **图表**：底部 IC 分布直方图

### 🏭 Foundry Console

- **研究方向**：用自然语言描述你想探索的 alpha
- **Seed route**：选择单路线或多路线
- **▶ Run Foundry**：启动挖掘（需要 LLM API）
- **日志**：实时显示终端风格进度
- **结果表**：发现的因子、IC、OOS、判决

### ⚖️ Parliament Chamber

- **输入因子表达式**
- **选择辩论轮次**
- **⚡ Convene Parliament**：启动辩论
- **指标面板**：IC / ICIR / Sharpe / OOS IC / MaxDD / Turnover
- **裁决卡片**：APPROVE / REVISE / REJECT + 置信度
- **强弱项列表** + **行动建议**
- **辩论记录**：Bull（绿）/ Bear（红）逐轮展示

### 🕸️ Knowledge Graph

- **市场状态→因子映射**：选 Regime，看该状态下最优因子
- **多样化组合**：低相关因子组合卡片
- **生命周期饼图**：各阶段因子数量分布
- **Regime 标签**：Bull / Bear / HighVol / Momentum 等

---

## 因子表达式语法 / Factor Expression Syntax

### 变量 / Variables

```
open, high, low, close, volume, vwap, amount, turnover_rate
returns, ret_1d, ret_5d, ret_20d
market_cap, pe_ratio, pb_ratio, roe, eps, dividend_yield, bm_ratio
adj_factor, limit_up, limit_down, suspension, industry
```

### 常用函数 / Common Functions

| 类别 | 函数示例 | 说明 |
|------|---------|------|
| 时序 | `ts_mean(close, 20)` | 20日均价 |
| 时序 | `ts_slope(close, 60)` | 60日线性回归斜率 |
| 时序 | `ts_ema(close, 12)` | 指数移动平均 |
| 时序 | `ts_zscore(close, 252)` | 滚动z-score |
| 时序 | `ts_beta(close, market_cap, 120)` | 对市值的滚动beta |
| 截面 | `rank(expr)` | 横截面百分位排名 |
| 截面 | `zscore(expr)` | 横截面z-score |
| 截面 | `group_demean(expr, industry)` | 行业内去均值 |
| 截面 | `neutralize(expr, market_cap)` | 对市值中性化 |
| 稳健 | `winsorize(expr, 0.01, 0.99)` | 1%/99%截尾 |
| 技术 | `rsi(close, 14)` | RSI指标 |
| 技术 | `bband(close, 20, 2)` | 布林带 |

### 表达式规范 / Best Practices

常用的因子表达式模式（根据假设灵活选用，不必全部包含）：
1. **截尾原始输入**：`winsorize(expr, 0.01, 0.99)` — 处理极端值
2. **行业中性化**：`group_demean(expr, industry)` — 去除行业偏差
3. **市值中性化**：`neutralize(expr, market_cap)` — 去除规模效应
4. **最终排名**：`rank(expr)` — 标准化为 [0,1] 截面排名

> 注意：不是所有因子都需要全部四步。基于排名的因子已经限制了异常值；行业中性化会消除合法的行业倾斜 alpha；某些策略有意暴露于规模因子。根据你的假设选择合适的变换。

### 示例 / Examples

```python
# 短期反转（带截尾）
rank(winsorize(ts_delta(close, 5), 0.01, 0.99))

# 行业中性 z-score 动量
group_demean(ts_zscore(ts_slope(close, 20), 252), industry)

# 低波动异常（市值中性化）
neutralize(rank(neg(ts_std(close, 60))), market_cap)

# 量价交互
rank(mul(ts_delta(close, 20), ts_ema(volume, 5)))

# 完整规范表达
rank(winsorize(group_demean(
    ts_zscore(div(sub(close, ts_mean(close, 20)), ts_std(close, 20)), 252),
    industry
), 0.01, 0.99))
```

---

## 配置 / Configuration

### `config/default.yaml`

```yaml
llm:
  provider: deepseek          # deepseek | openai | siliconflow | zhipu
  model: deepseek-chat
  temperature: 0.3

foundry:
  max_iterations: 5           # 最大迭代轮次
  max_factors_per_iteration: 3

parliament:
  max_debate_rounds: 3

zoo:
  max_size: 1000              # 因子动物园容量上限
  similarity_threshold: 8      # 子树去重阈值
  decay_warning_ic: 0.015     # IC 衰减预警线

backtest:
  market: csi300
  train_start: "2020-01-01"
  train_end: "2022-12-31"
  val_start: "2023-01-01"
  val_end: "2024-12-31"
```

### 环境变量 / Environment Variables

| 变量 | 说明 | 默认值 |
|------|------|--------|
| `OPENAI_API_KEY` | LLM API 密钥 | — |
| `ALPHACRAFT_REAL_BACKTEST` | 设为 `1` 使用真实 Qlib 回测 | 0（mock） |
| `ALPHACRAFT_REAL_DATA` | 设为 `1` 使用 akshare 真实数据 | 0（合成数据） |

---

## FAQ

### Q: 没有 API Key 能用吗？
A: `alphacraft demo` 和 `alphacraft benchmark` 不需要 LLM。Dashboard 在不调用 LLM 的功能（Factor Zoo、Knowledge Graph）正常使用。

### Q: 如何切换中英文？
A: Dashboard 左侧边栏底部有语言切换开关，支持中文/English。

### Q: 合成数据和真实数据有什么区别？
A: 合成数据是确定性的、可复现的，适合开发和测试。真实数据需要通过 akshare 抓取（需要网络代理访问东方财富）。

### Q: 为什么大部分因子都被标记为 REVISE？
A: 这是设计意图。只有通过 IS/OOS 一致性检验、学术新颖性检验和拥挤度检验的因子才会被 APPROVE。REVISE 不是失败，而是"需要改进后重新提交"。

### Q: 如何添加自定义函数？
A: 编辑 `src/alphacraft/expression/function_lib.py`，在 `BUILTIN_FUNCTIONS` 字典中添加新的 `FunctionDef` 条目即可。

---

*AlphaCraft — Mine → Debate → Evolve*
