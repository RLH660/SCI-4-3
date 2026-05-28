# 项目结构说明

这份文件是给你自己看的“项目备忘录”。

主要用途：
- 忘了某个文件夹是干什么的时候，先看这里
- 忘了训练入口、数据入口、模型入口在哪时，先看这里
- 忘了单机组、跨机组、few-shot 分别用哪个脚本时，先看这里

## 1. 这个项目现在是干什么的

这个项目基于 Time-LLM 修改而来，现在主要用于：
- 火电机组小时级碳排放软测量

当前 CarbonSoft 任务定义是：
- 输入：过去 `24` 小时窗口
- 目标：**当前小时** `CO2 Mass (short tons)`

当前主输入特征：.
- `elec_mwh = Gross Load (MW) * Operating Time`

注意：
- 现在这套代码主任务已经不是“预测下一小时 CO2”
- 而是“用包含当前时刻的 24h 窗口，预测当前小时 CO2”

## 2. 顶层重要文件

### [run_main.py](d:/Vscode-Mypythonwork/Agentic%20RAG/LLM-carbon%20emission/LLM-soft/run_main.py)
这是当前最重要的训练入口。

主要负责：
- 解析参数
- 构建数据集和 dataloader
- 训练模型
- 评估模型
- 输出 CarbonSoft 的原尺度指标

目前这个入口支持的模型包括：
- `CarbonTransformer`
- `LSTM`
- `RidgeRegression`
- `LightGBM`
- `TimeLLM`

### [evaluate_by_regime.py](d:/Vscode-Mypythonwork/Agentic%20RAG/LLM-carbon%20emission/LLM-soft/evaluate_by_regime.py)
这是“分工况评估”脚本。

它的作用是：
- 读取测试集窗口
- 给每个窗口打工况标签
- 加载训练好的模型
- 输出每个工况下的 `count / MAE / RMSE / R2`

当前支持的工况：
- `shutdown`
- `startup`
- `ramp_up`
- `ramp_down`
- `stable`
- `fluctuating`

### [README.md](d:/Vscode-Mypythonwork/Agentic%20RAG/LLM-carbon%20emission/LLM-soft/README.md)
原项目的 README。适合看原始项目背景，但不够覆盖你现在的 CarbonSoft 改动。

### [requirements.txt](d:/Vscode-Mypythonwork/Agentic%20RAG/LLM-carbon%20emission/LLM-soft/requirements.txt)
依赖文件。

### [run_pretrain.py](d:/Vscode-Mypythonwork/Agentic%20RAG/LLM-carbon%20emission/LLM-soft/run_pretrain.py)
原项目预训练入口。

### [run_m4.py](d:/Vscode-Mypythonwork/Agentic%20RAG/LLM-carbon%20emission/LLM-soft/run_m4.py)
原项目 M4 相关入口。

## 3. 重要文件夹说明

### [dataset](d:/Vscode-Mypythonwork/Agentic%20RAG/LLM-carbon%20emission/LLM-soft/dataset)
数据文件夹。

关键子目录：
- [carbon emission](d:/Vscode-Mypythonwork/Agentic%20RAG/LLM-carbon%20emission/LLM-soft/dataset/carbon%20emission)
  - CarbonSoft 的 CSV 数据都在这里
- [prompt_bank](d:/Vscode-Mypythonwork/Agentic%20RAG/LLM-carbon%20emission/LLM-soft/dataset/prompt_bank)
  - `prompt_domain=1` 时使用的静态提示词模板

例如：
- 煤机数据：`facility_4158_unit_BW42.csv`、`facility_6204_unit_2.csv`
- 燃气机组数据：`facility_57703_unit_CT02.csv`

### [data_provider](d:/Vscode-Mypythonwork/Agentic%20RAG/LLM-carbon%20emission/LLM-soft/data_provider)
数据集和 dataloader 逻辑。

最重要的两个文件：
- [data_factory.py](d:/Vscode-Mypythonwork/Agentic%20RAG/LLM-carbon%20emission/LLM-soft/data_provider/data_factory.py)
  - 决定当前该用哪个 dataset 类
- [data_loader.py](d:/Vscode-Mypythonwork/Agentic%20RAG/LLM-carbon%20emission/LLM-soft/data_provider/data_loader.py)
  - 主要的数据读取、切窗、划分逻辑都在这里

这里面现在最重要的类：
- `Dataset_CarbonSoft`
  - 单机组数据集
- `Dataset_CarbonSoftMulti`
  - 多机组数据集
  - 支持：
    - `leave_one_unit_out`
    - `few_shot_transfer`

### [models](d:/Vscode-Mypythonwork/Agentic%20RAG/LLM-carbon%20emission/LLM-soft/models)
模型定义都在这里。

当前你最常用的是：
- [CarbonTransformer.py](d:/Vscode-Mypythonwork/Agentic%20RAG/LLM-carbon%20emission/LLM-soft/models/CarbonTransformer.py)
- [LSTM.py](d:/Vscode-Mypythonwork/Agentic%20RAG/LLM-carbon%20emission/LLM-soft/models/LSTM.py)
- [TimeLLM.py](d:/Vscode-Mypythonwork/Agentic%20RAG/LLM-carbon%20emission/LLM-soft/models/TimeLLM.py)

还保留了原项目中的：
- [Autoformer.py](d:/Vscode-Mypythonwork/Agentic%20RAG/LLM-carbon%20emission/LLM-soft/models/Autoformer.py)
- [DLinear.py](d:/Vscode-Mypythonwork/Agentic%20RAG/LLM-carbon%20emission/LLM-soft/models/DLinear.py)

### [scripts](d:/Vscode-Mypythonwork/Agentic%20RAG/LLM-carbon%20emission/LLM-soft/scripts)
实验脚本目录。

这是你最常会改的地方之一。

### [results](d:/Vscode-Mypythonwork/Agentic%20RAG/LLM-carbon%20emission/LLM-soft/results)
结果目录。

当前常见内容：
- [carbonsoft_losses.csv](d:/Vscode-Mypythonwork/Agentic%20RAG/LLM-carbon%20emission/LLM-soft/results/carbonsoft_losses.csv)
- [carbonsoft_original_scale_metrics.csv](d:/Vscode-Mypythonwork/Agentic%20RAG/LLM-carbon%20emission/LLM-soft/results/carbonsoft_original_scale_metrics.csv)
- [regime_metrics](d:/Vscode-Mypythonwork/Agentic%20RAG/LLM-carbon%20emission/LLM-soft/results/regime_metrics)

### [checkpoints](d:/Vscode-Mypythonwork/Agentic%20RAG/LLM-carbon%20emission/LLM-soft/checkpoints)
模型 checkpoint 保存目录。

注意：
- Windows 下路径太长时，可能触发 `WinError 206`
- 如果报这个错，优先缩短：
  - `model_id`
  - `model_comment`

### [utils](d:/Vscode-Mypythonwork/Agentic%20RAG/LLM-carbon%20emission/LLM-soft/utils)
工具函数目录。

常用文件：
- [tools.py](d:/Vscode-Mypythonwork/Agentic%20RAG/LLM-carbon%20emission/LLM-soft/utils/tools.py)
- [metrics.py](d:/Vscode-Mypythonwork/Agentic%20RAG/LLM-carbon%20emission/LLM-soft/utils/metrics.py)
- [plot_loss_curve.py](d:/Vscode-Mypythonwork/Agentic%20RAG/LLM-carbon%20emission/LLM-soft/utils/plot_loss_curve.py)

### [layers](d:/Vscode-Mypythonwork/Agentic%20RAG/LLM-carbon%20emission/LLM-soft/layers)
模型共享层定义。

### [logs](d:/Vscode-Mypythonwork/Agentic%20RAG/LLM-carbon%20emission/LLM-soft/logs)
训练日志目录。

例如：
- [carbon_train.log](d:/Vscode-Mypythonwork/Agentic%20RAG/LLM-carbon%20emission/LLM-soft/logs/carbon_train.log)

## 4. scripts 目录怎么理解

### 单机组脚本
这类脚本是：
- 只在一台机组上训练
- 只在这一台机组上验证和测试

#### [CarbonSoft_Ridge.sh](d:/Vscode-Mypythonwork/Agentic%20RAG/LLM-carbon%20emission/LLM-soft/scripts/CarbonSoft_Ridge.sh)
单机组 `RidgeRegression`。

适合：
- 快速跑线性基线
- 判断任务是不是接近线性回归

#### [CarbonSoft_LightGBM.sh](d:/Vscode-Mypythonwork/Agentic%20RAG/LLM-carbon%20emission/LLM-soft/scripts/CarbonSoft_LightGBM.sh)
单机组 `LightGBM`。

适合：
- 先跑最强传统基线
- 作为单机组对比上限

#### [CarbonSoft_LSTM.sh](d:/Vscode-Mypythonwork/Agentic%20RAG/LLM-carbon%20emission/LLM-soft/scripts/CarbonSoft_LSTM.sh)
单机组 `LSTM`。

适合：
- 做传统时序神经网络基线

#### [CarbonSoft_Transformer.sh](d:/Vscode-Mypythonwork/Agentic%20RAG/LLM-carbon%20emission/LLM-soft/scripts/CarbonSoft_Transformer.sh)
单机组 `CarbonTransformer`。

适合：
- 做非 LLM Transformer 基线

#### [CarbonSoft_TimeLLM.sh](d:/Vscode-Mypythonwork/Agentic%20RAG/LLM-carbon%20emission/LLM-soft/scripts/CarbonSoft_TimeLLM.sh)
单机组普通版 `TimeLLM`。

特点：
- 开了 `--prompt_domain 1`
- 没有开动态工况提示词
- 但仍然会有统计型 prompt，比如：
  - min
  - max
  - median
  - trend
  - top 5 lags

#### [CarbonSoft_TimeLLM_DynamicPrompt.sh](d:/Vscode-Mypythonwork/Agentic%20RAG/LLM-carbon%20emission/LLM-soft/scripts/CarbonSoft_TimeLLM_DynamicPrompt.sh)
单机组 `TimeLLM + 动态提示词`。

特点：
- 开了 `--prompt_domain 1`
- 开了 `--carbon_dynamic_prompt 1`
- 除了统计型 prompt 之外，还会多一段工况语义描述

动态描述可能包括：
- `shutdown`
- `startup`
- `ramp-up`
- `ramp-down`
- `stable operation`
- `fluctuating operation`

### 跨机组留一验证脚本
这类脚本对应：
- `leave_one_unit_out`

意思是：
- 用其余机组训练
- 留出一台机组做测试

#### [CarbonSoft_LOUO_Ridge.sh](d:/Vscode-Mypythonwork/Agentic%20RAG/LLM-carbon%20emission/LLM-soft/scripts/CarbonSoft_LOUO_Ridge.sh)
跨机组 `RidgeRegression`

#### [CarbonSoft_LOUO_LightGBM.sh](d:/Vscode-Mypythonwork/Agentic%20RAG/LLM-carbon%20emission/LLM-soft/scripts/CarbonSoft_LOUO_LightGBM.sh)
跨机组 `LightGBM`

#### [CarbonSoft_LOUO_TimeLLM.sh](d:/Vscode-Mypythonwork/Agentic%20RAG/LLM-carbon%20emission/LLM-soft/scripts/CarbonSoft_LOUO_TimeLLM.sh)
跨机组 `TimeLLM`

特点：
- 用多机组数据
- 可加机组元信息
- 可加动态提示词

### 跨机组 few-shot 迁移脚本
这类脚本对应：
- `few_shot_transfer`

意思是：
- 先用源机组训练
- 再给目标机组一点点样本
- 看能不能迁移适配

#### [CarbonSoft_FewShot_LightGBM.sh](d:/Vscode-Mypythonwork/Agentic%20RAG/LLM-carbon%20emission/LLM-soft/scripts/CarbonSoft_FewShot_LightGBM.sh)
few-shot `LightGBM`

#### [CarbonSoft_FewShot_TimeLLM.sh](d:/Vscode-Mypythonwork/Agentic%20RAG/LLM-carbon%20emission/LLM-soft/scripts/CarbonSoft_FewShot_TimeLLM.sh)
few-shot `TimeLLM`

这里的关键参数：
- `--carbon_fewshot_ratio`

它控制的是：
- 在目标机组训练段中
- 有多少比例的监督窗口会被拿来参与 few-shot 训练

## 5. CarbonSoft 数据逻辑

当前 CarbonSoft 数据逻辑是：
- 输入特征：
  - `elec_mwh = Gross Load * Operating Time`
- 标签：
  - `CO2 Mass (short tons)`

默认划分：
- `train = 0.6`
- `val = 0.2`
- `test = 0.2`

### 单机组
- 所有窗口都来自同一个 CSV

### leave_one_unit_out
- 源机组提供训练 / 验证
- holdout 机组提供测试

### few_shot_transfer
- 源机组提供训练
- holdout 机组提供少量训练样本 + 自己的 val/test

## 6. 动态提示词到底是什么

动态提示词逻辑写在：
- [TimeLLM.py](d:/Vscode-Mypythonwork/Agentic%20RAG/LLM-carbon%20emission/LLM-soft/models/TimeLLM.py)

它会利用：
- `Gross Load (MW)`
- `Operating Time`

自动生成工况文本。

比如会描述：
- 当前是 `startup` 还是 `stable`
- 当前负荷是高、中、低
- 最近 6 小时均值负荷
- 与上一小时的变化量
- 当前小时是满发、部分运行还是停机小时

注意：
- 普通 `TimeLLM` 也有 prompt，但主要是统计型 prompt
- “动态提示词”不是说模型结构变了
- 而是在原 prompt 上增加一层工况语义描述

## 7. 现在常用的实验流程

### 情况 A：先跑单机组基线
建议顺序：
1. `CarbonSoft_LightGBM.sh`
2. `CarbonSoft_Ridge.sh`
3. `CarbonSoft_TimeLLM_DynamicPrompt.sh`

如果只想快速判断一个新机组值不值得研究，这三份最有用。

### 情况 B：做分工况评估
流程：
1. 先训练好模型
2. 记下 checkpoint 路径
3. 运行 [evaluate_by_regime.py](d:/Vscode-Mypythonwork/Agentic%20RAG/LLM-carbon%20emission/LLM-soft/evaluate_by_regime.py)
4. 查看 [results/regime_metrics](d:/Vscode-Mypythonwork/Agentic%20RAG/LLM-carbon%20emission/LLM-soft/results/regime_metrics)

### 情况 C：做跨机组泛化
流程：
1. 选一组机组
2. 设置 `carbon_multi_paths`
3. 设置 `carbon_holdout_path`
4. 跑：
   - `CarbonSoft_LOUO_Ridge.sh`
   - `CarbonSoft_LOUO_LightGBM.sh`
   - `CarbonSoft_LOUO_TimeLLM.sh`

## 8. 目前经验总结

根据你现在已经跑过的实验，经验上：
- 单机组任务：
  - 通常先看 `LightGBM`
  - 再看 `Ridge`
  - 再看 `TimeLLM_DynamicPrompt`

- 跨机组任务：
  - `Ridge` 常常最稳
  - `LightGBM` 在强 OOD 下可能崩得很厉害
  - `TimeLLM` 泛化有时比 `LightGBM` 稳，但目前不一定超过 `Ridge`

- 燃气机组起步样本：
  - 目前优先推荐 `facility_57703_unit_CT02.csv`

## 9. 最容易忘的事

- 当前任务是“当前小时 CO2”，不是“下一小时 CO2”
- 普通 `TimeLLM` 也有 prompt，不是完全没有
- dynamic prompt 指的是工况文本，不是模型结构变化
- `fewshot_ratio` 是按目标机组可用窗口比例算的，不是按原始小时数
- Windows 下路径太长会报错
- 如果某个动态脚本效果怪，要先检查：
  - `--carbon_dynamic_prompt` 是不是误写成了 `0`
- 如果 prompt 时间描述冲突，要检查：
  - [dataset/prompt_bank/CarbonSoft.txt](d:/Vscode-Mypythonwork/Agentic%20RAG/LLM-carbon%20emission/LLM-soft/dataset/prompt_bank/CarbonSoft.txt)
  - [models/TimeLLM.py](d:/Vscode-Mypythonwork/Agentic%20RAG/LLM-carbon%20emission/LLM-soft/models/TimeLLM.py)

## 10. 平时维护建议

每次你换实验目标机组时，最好一起改：
- 脚本里的 `data_path`
- `model_id`
- `model_comment`

这样有两个好处：
- checkpoint 不会和旧实验混掉
- 结果文件更容易认

如果你之后又忘了从哪看起，优先打开这几个文件：
- [PROJECT_STRUCTURE_README.md](d:/Vscode-Mypythonwork/Agentic%20RAG/LLM-carbon%20emission/LLM-soft/PROJECT_STRUCTURE_README.md)
- [run_main.py](d:/Vscode-Mypythonwork/Agentic%20RAG/LLM-carbon%20emission/LLM-soft/run_main.py)
- [data_provider/data_loader.py](d:/Vscode-Mypythonwork/Agentic%20RAG/LLM-carbon%20emission/LLM-soft/data_provider/data_loader.py)
- [models/TimeLLM.py](d:/Vscode-Mypythonwork/Agentic%20RAG/LLM-carbon%20emission/LLM-soft/models/TimeLLM.py)
- [scripts](d:/Vscode-Mypythonwork/Agentic%20RAG/LLM-carbon%20emission/LLM-soft/scripts)
