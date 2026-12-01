# llm4cov Agentic RL / OPD / Eval 使用指南

本文说明如何使用本仓库运行不同 seed 的 Agentic RL、不同 seed 的 OPD，以及训练后评测。推荐部署为一台 4 x H200 计算服务器 **Compute Server** 加一台 EDA 服务器 **EDA Server**。

本文只定义当前代码的使用方法、服务边界和需要保留的实验记录。Compute Server 的本机编排、launcher 派生和 seed 参数化由使用者自行完成。

> 安全提示：不要把访问令牌、SSH 私钥、真实内网地址或个人目录写进脚本、Git 历史和日志。凭据应放在仓库外、权限为 `600` 的 env 文件或 secret manager 中，并只在运行时注入。

## 1. 代码入口

| 文件 | 作用 |
|---|---|
| `examples/agentic_cov/train.py` | 注册 llm4cov/OPD 参数并调用 slime 训练流程 |
| `examples/agentic_cov/rollout.py` | 多轮 ReAct rollout、EDA reward、路由和 OPD 数据组装 |
| `examples/agentic_cov/reward.py` | 调用 EDA/verifier，生成 reward 与 coverage |
| `examples/agentic_cov/data_source.py` | 从训练数据源读取 context |
| `examples/agentic_cov/dataset.py` | 把 context 转换为 slime `Sample` |
| `examples/agentic_cov/opd_remote_client.py` | Student 提交并轮询 OPD job |
| `examples/agentic_cov/opd_worker.py` | Teacher 推理、评分、EDA 和结果发布 |
| `examples/agentic_cov/start-opd-teachers.sh` | 启动两个 loopback-only Teacher 服务 |
| `examples/agentic_cov/run-qwen3-4B-2xH100.sh` | 2 GPU Student 正式启动器，含周期 checkpoint/eval |
| `examples/agentic_cov/run-qwen3-4B-4xH100.sh` | 4 GPU RL 启动器，含周期 checkpoint/eval |
| `examples/agentic_cov/run-qwen3-4B-4xH200-noeval.sh` | 4 GPU RL 吞吐模板，故意不做周期 eval |
| `third_party/llm4cov_oss/scripts/batch_query_eval.py` | CVDP/AutoEval 批量评测入口 |

镜像构建背景见 [`examples/agentic_cov/README.md`](examples/agentic_cov/README.md)。脚本名中的 `H100` 是历史命名；在 H200 上使用前仍需完成 smoke test。

## 2. 推荐架构

### 2.1 Compute Server + EDA Server

```text
Compute Server (4 x H200)
  GPU 0-1  Student: Ray + SGLang + optimizer
  GPU 2    stage0 Teacher, 127.0.0.1:18080
  GPU 3    stage1 Teacher, 127.0.0.1:18081
  CPU      OPD Worker, 127.0.0.1:19090
       |                  |
       | local HTTP       | Tailscale SFTP only
       v                  v
  Student/Worker       EDA Server:2222
                         |- eda_relay
                         |- EDA watcher
                         +- centos8_sim
```

OPD 固定 GPU 分工：

| Compute Server GPU | 角色 | 说明 |
|---:|---|---|
| `0,1` | Student | `run-qwen3-4B-2xH100.sh` 固定使用这两张卡 |
| `2` | stage0 Teacher | 单卡、TP=1 |
| `3` | stage1 Teacher | 单卡、TP=1 |

与旧双 Brev 架构相比：

- 不再需要独立 Student 与 Teacher 服务器。
- 不再需要 Student 通过 Tailscale 访问另一台机器的 `:19090`。
- Teacher 推理端口和 OPD queue 都只绑定 Compute Server loopback。
- Student EDA、Teacher EDA 和 eval EDA 仍通过 Tailscale SFTP 到 EDA Server。

`--opd-teachers stage0:2,stage1:2` 表示两个 Teacher 各产生 2 个候选，不表示启动 4 个 Teacher 服务。

### 2.2 RL 与 OPD 的 GPU 使用区别

- 纯 RL 不需要 Teacher/Worker，可使用 Compute Server 全部 4 张 H200。
- 正式 OPD 的 Student 只使用 GPU 0、1，GPU 2、3 必须留给两个 Teacher。
- OPD 训练期间不要同时运行 4 GPU RL launcher。
- 所有 launcher 都必须在本实验的专用容器中运行。它们会清理 Ray、SGLang 和 Python 残留进程，不能直接在共享宿主环境执行。

## 3. Tailscale 与 EDA Server EDA

推荐路径中，跨服务器通信只有：

```text
Compute Server tag:server  --->  EDA Server tag:eda tcp:2222
```

`:2222` 是 chroot SFTP relay，不提供远程 shell。训练、OPD 和 eval 都通过这一条链路提交 EDA job。

### 3.1 Tailscale policy

Compute Server 使用 `tag:server`、EDA Server 使用 `tag:eda` 时，最小 grant 为：

```json
{
  "src": ["tag:server"],
  "dst": ["tag:eda"],
  "ip": ["tcp:2222"]
}
```

不要为了该流程放开 `*:*`。推荐 eval 也在 Compute Server 本机运行，因此默认不需要 EDA Server 反向访问 Compute Server 的 vLLM 端口。

若以后确实把 Student 和 Teacher 再拆到两台服务器，才需要额外允许 Student 所在 tag 到 Teacher 所在 tag 的 `tcp:19090`，并把 Worker 绑定到 Teacher 的 Tailscale IP。不要绑定公网地址或 `0.0.0.0`。

### 3.2 Compute Server 加入 tailnet

由 tailnet 管理员提供一次性或交互式注册方式，并让 Compute Server 使用 `tag:server`。不要把 auth key 写入文档或 Git。

```bash
curl -fsSL https://tailscale.com/install.sh | sudo sh
sudo tailscale up --advertise-tags=tag:server
sudo tailscale set --operator="$(whoami)"

export EDA_HOST_TS_HOST=eda  # 或实际的 MagicDNS 名称
tailscale status
tailscale ping "${EDA_HOST_TS_HOST}"
```

预期 `tailscale ping` 成功，且 ACL 只允许所需服务。

### 3.3 为 Compute Server 创建 EDA SFTP 密钥

在 Compute Server 创建专用密钥。不要复用个人 SSH key：

```bash
install -d -m 700 "$HOME/.config/llm4cov"
ssh-keygen -t ed25519 \
  -f "$HOME/.config/llm4cov/eda_sftp" \
  -N ''
chmod 600 "$HOME/.config/llm4cov/eda_sftp"
chmod 644 "$HOME/.config/llm4cov/eda_sftp.pub"
```

只把 `eda_sftp.pub` 提供给 EDA Server 管理员。私钥留在 Compute Server，并以只读方式挂载到训练容器，例如 `/run/secrets/eda_sftp_key`。

### 3.4 EDA Server 端接入

EDA Server 保持现有运行结构：

- `centos8_sim`
- `eda_relay`
- EDA watcher
- 既有 EDA 仓库和 incoming/results 目录

EDA Server 端只需：

1. 备份 relay 授权文件。
2. 将 Compute Server 公钥追加到授权文件，不能覆盖其他仍在使用的 key。
3. 保持授权文件权限为 `600`。
4. 重启 `eda_relay` 使授权生效。
5. 核验 relay 只绑定 EDA Server Tailscale IP 的 `:2222`。

下面使用通用路径变量；按 EDA Server 的现有部署填写，不要把个人目录写回仓库：

```bash
RELAY_AUTHORIZED_KEYS=/path/to/relay_authorized_keys
COMPUTE_PUBLIC_KEY=/path/to/compute_eda_sftp.pub

cp "${RELAY_AUTHORIZED_KEYS}" "${RELAY_AUTHORIZED_KEYS}.backup.$(date -u +%Y%m%dT%H%M%SZ)"
cat "${COMPUTE_PUBLIC_KEY}" >> "${RELAY_AUTHORIZED_KEYS}"
chmod 600 "${RELAY_AUTHORIZED_KEYS}"
docker restart eda_relay

docker inspect -f '{{.State.Status}} {{.RestartCount}}' eda_relay
docker inspect -f '{{.State.Status}} {{.RestartCount}}' centos8_sim
pgrep -af xfer_watcher.py
ss -ltn | grep ':2222'
```

不要在 EDA Server 上启动 OPD Teacher、OPD Worker 或训练 vLLM。不要为该流程开放任意 SSH exec。

### 3.5 Compute Server 到 EDA Server smoke

先做 SFTP 连接测试：

```bash
sftp \
  -i "$HOME/.config/llm4cov/eda_sftp" \
  -P 2222 \
  "gpujobs@${EDA_HOST_TS_HOST}"
```

该账号只能执行 SFTP；普通 SSH shell 失败是预期行为。SFTP 成功后，再用仓库现有 EDA client 提交一个最小 job，确认：

- EDA Server watcher 认领 job。
- `centos8_sim` 完成仿真。
- result 被原子发布。
- Compute Server 能读取 result。

### 3.6 训练、Worker 和 eval 共用的环境

```bash
export EDA_SERVER=eda-relay
export EDA_REPO_DIR=/workspace/llm4cov_eda
export EDA_TRANSPORT=sftp
export EDA_SFTP_HOST="${EDA_HOST_TS_HOST}"
export EDA_SFTP_PORT=2222
export EDA_SFTP_USER=gpujobs
export EDA_SFTP_KEY=/run/secrets/eda_sftp_key
```

必须确认这些变量和密钥挂载实际进入训练、Worker 或 eval 容器。不要只在宿主 shell 设置后假定容器会自动继承。

## 4. 构建、目录和 checkpoint

在仓库根目录构建：

```bash
docker build -f docker/Dockerfile.llm4cov . \
  --build-arg BASE_IMAGE_TAG=v0.2.4 \
  -t slime-llm4cov:opd
```

建议目录：

```text
/data/checkpoints/
  student/
  teachers/
    stage0_step999/
    stage1_step999/
/data/datasets/
/data/runs/
/data/logs/
/data/eval_results/
```

每个 Hugging Face checkpoint 至少应包含配置、tokenizer、safetensors shards 和 index。模型从 EDA Server 共享目录或 Hugging Face 下载到 Compute Server 后，应使用发布方提供的逐文件 SHA manifest 验证，不能只比较目录大小。

项目参考 checkpoint 默认有固定校验。自定义 Student 时显式增加：

```bash
--no-verify-student-step999
```

自定义 Teacher 时设置：

```bash
export OPD_TEACHER_VERIFY_STEP999=0
```

这只关闭项目参考模型的固定 hash 校验，不应关闭一般文件完整性检查。

## 5. 数据

训练入口支持 Hugging Face dataset 标识符或本地数据文件。CodeV 风格常用字段：

| 字段 | 必需 | 含义 |
|---|---:|---|
| `problem_id` | 是 | 稳定且唯一的任务 ID |
| `question` | 是 | 设计或验证任务描述 |
| `ground_truth` | 是 | DUT/参考 RTL |
| `targets` | 否 | 覆盖目标 |

CVDP 风格常用字段包括 `id`、`rtl_files`、`spec_files`、`instruction`、`dut_module_name`、`dut_instance_name`、`targets`、`difficulty` 和 `is_agentic`。

本地 Parquet 可先只读检查：

```bash
python - <<'PY'
from datasets import load_dataset

ds = load_dataset("parquet", data_files="/data/datasets/train.parquet", split="train")
print(ds)
print(ds.column_names)
assert len(ds) > 0
PY
```

正式运行前确认 ID 无重复、RTL 可解析、字段类型一致，并且 EDA Server 具备所需 simulator 和依赖。

## 6. 不同 seed 的实验

要得到真正独立的 seed 实验，至少同时区分：

- `--seed`：训练框架、模型初始化和训练侧 RNG。
- `--rollout-seed`：prompt shuffle 和 rollout 数据顺序。

当前 launcher 没有把这两个值都暴露为 wrapper 参数。`run-qwen3-4B-2xH100.sh` 还显式固定 `--rollout-seed 42`。使用者应自行派生 Compute Server launcher，将下面变量接入最终 slime 参数：

```bash
TRAIN_SEED=${TRAIN_SEED:-1234}
ROLLOUT_SEED=${ROLLOUT_SEED:-42}

# 将该数组加入最终 slime 命令：
SEED_ARGS=(
  --seed "${TRAIN_SEED}"
  --rollout-seed "${ROLLOUT_SEED}"
)
```

本文不替使用者修改 launcher。修改后必须先做 1-step smoke，并在日志中确认两个最终值。

每个 run 使用独立身份：

```bash
export TRAIN_SEED=2027
export ROLLOUT_SEED=2027
export RUN_NAMESPACE=opd_seed2027
export SAVE_DIR_SUFFIX=_opd_seed2027
```

`--dataset-step-offset` 只是在同一 shuffle stream 中跳过若干 step，不等价于新 seed。对照实验必须记录：

- train seed
- rollout seed
- dataset ID、revision、split
- dataset offset
- Student/Teacher checkpoint SHA
- 代码 commit
- namespace、save 路径和日志路径

## 7. 不同 seed 的 Agentic RL

### 7.1 启动前检查

EDA Server 端：

- `eda_relay`、watcher、`centos8_sim` 健康。
- Tailscale `tag:server -> tag:eda:2222` 可达。
- 最小 EDA smoke 成功。

Compute Server 端：

- 4 张 H200 空闲。
- 没有旧 Ray/SGLang 任务占用固定端口。
- Student checkpoint 和数据 SHA 已验证。
- 本轮 seed、save suffix、日志目录均为新值。
- EDA SFTP 私钥只读挂载进容器。

### 7.2 1-step smoke

可先用 2 GPU launcher 验证数据、EDA 和训练链路：

```bash
export MODEL_NAME=/data/checkpoints/student
export ROOT_DIR=/data/runs
export SAVE_DIR_SUFFIX=_agentic_rl_smoke
export WANDB_MODE=offline

bash examples/agentic_cov/run-qwen3-4B-2xH100.sh \
  --steps 1 \
  --interval 50 \
  --batch-size 2 \
  --n-student 4 \
  --train-dataset /data/datasets/train.parquet \
  --eval-dataset /data/datasets/eval.parquet \
  --dataset-step-offset 0 \
  --skip-eval-before-train \
  --no-final-save \
  --no-verify-student-step999
```

日志应出现唯一的 `perf 0:`，且没有 Ray job failure、CUDA OOM、未处理的 `Traceback` 或 EDA transport error。

### 7.3 正式 4 H200 RL

需要训练中周期 eval 时，当前流程使用：

```bash
export MODEL_NAME=/data/checkpoints/student
export ROOT_DIR=/data/runs
export SAVE_DIR_SUFFIX=_agentic_rl_seed2027_100step
export WANDB_MODE=offline
export NUM_GPUS=4
export RL_LAUNCHER=/path/to/seed-parameterized-4gpu-launcher.sh

bash "${RL_LAUNCHER}" \
  --steps 100 \
  --interval 50 \
  --train-dataset /data/datasets/train.parquet \
  --eval-dataset /data/datasets/eval.parquet
```

该 launcher 当前固定：

- 4 GPU，TP=2、CP=2
- 2 个 agentic rounds
- rollout batch size=4
- 每 prompt 4 个 samples
- global batch size=16
- save/eval interval 由 `--interval` 控制

`RL_LAUNCHER` 应以 `run-qwen3-4B-4xH100.sh` 为基础，由使用者按第 6 节自行派生。在 H200 上先完成 smoke，再正式运行。直接使用原脚本时仍是代码中的默认 seed。

`run-qwen3-4B-4xH200-noeval.sh` 只适合明确不需要训练中 eval 的实验。不要用它冒充带周期 eval 的正式复现。

### 7.4 RL 预期边界

`--steps 100 --interval 50` 的预期：

- perf `0..99` 连续
- step 49 周期 eval
- step 49、99 checkpoint
- 不出现 perf `100`

## 8. 不同 seed 的 OPD

### 8.1 启动顺序

严格按以下顺序：

1. EDA Server relay/watcher/simulator 健康。
2. Compute Server stage0/stage1 Teacher 启动并健康。
3. Compute Server OPD Worker 启动并确认 namespace。
4. 做一个端到端 OPD smoke。
5. Compute Server Student 正式训练。

### 8.2 启动 Teacher

在 Compute Server 宿主机执行。显式把 Teacher 放到 GPU 2、3：

```bash
export OPD_TEACHER_MODEL_ROOT=/data/checkpoints/teachers
export OPD_TEACHER_IMAGE=slime-llm4cov:opd
export OPD_TEACHER_STAGE0_GPU=2
export OPD_TEACHER_STAGE1_GPU=3
export OPD_TEACHER_HOST_BIND=127.0.0.1
# 仅自定义 checkpoint 时取消下一行注释：
# export OPD_TEACHER_VERIFY_STEP999=0

bash examples/agentic_cov/start-opd-teachers.sh
```

默认映射：

- stage0：`127.0.0.1:18080`
- stage1：`127.0.0.1:18081`

确认两个容器分别只看到一张 GPU，宿主只在 loopback 监听端口，并完成最小生成请求。

### 8.3 启动 OPD Worker

Worker 与 Student 同在 Compute Server，HTTP queue 只绑定 loopback：

```bash
export RUN_NAMESPACE=opd_seed2027
: "${OPD_HTTP_TOKEN:?load OPD_HTTP_TOKEN from a secret file or secret manager}"
export OPD_LOCAL_XFER_DIR=/data/opd_xfer/${RUN_NAMESPACE}

export OPD_QUEUE_TRANSPORT=http
export OPD_NAMESPACE=${RUN_NAMESPACE}
export OPD_WORKER_ID=compute_worker_${RUN_NAMESPACE}
export OPD_HTTP_BIND=127.0.0.1
export OPD_HTTP_PORT=19090
export OPD_POLL_SEC=1
export OPD_EDA_TIMEOUT=360
export OPD_MAX_CONCURRENT_JOBS=2
export OPD_MAX_JOB_WORKERS=4
export OPD_EDA_SERVER=${EDA_SERVER}
export OPD_EDA_REPO_DIR=${EDA_REPO_DIR}
export OPD_TEACHERS_JSON='{"stage0":{"url":"http://127.0.0.1:18080/generate","model_path":"/data/checkpoints/teachers/stage0_step999"},"stage1":{"url":"http://127.0.0.1:18081/generate","model_path":"/data/checkpoints/teachers/stage1_step999"}}'

python -u -m examples.agentic_cov.opd_worker \
  2>&1 | tee "/data/logs/opd_worker_${RUN_NAMESPACE}.log"
```

`OPD_EDA_TIMEOUT=360` 是单次 Teacher EDA timeout。Student 的 `--opd-timeout` 是整个 job timeout，必须覆盖 Teacher 推理、多个 EDA、排队和传输时延。

### 8.4 正式 OPD

在 Compute Server 的 Student 容器运行。2 GPU launcher 使用 GPU 0、1；Worker URL 使用本机 loopback：

```bash
export RUN_NAMESPACE=opd_seed2027
export MODEL_NAME=/data/checkpoints/student
export ROOT_DIR=/data/runs
export SAVE_DIR_SUFFIX=_opd_best_skip_seed2027_100step
export WANDB_MODE=offline
export OPD_STUDENT_LAUNCHER=/path/to/seed-parameterized-2gpu-launcher.sh
: "${OPD_HTTP_TOKEN:?load OPD_HTTP_TOKEN from a secret file or secret manager}"

bash "${OPD_STUDENT_LAUNCHER}" \
  --elft \
  --elfe \
  --steps 100 \
  --interval 50 \
  --batch-size 2 \
  --n-student 4 \
  --train-dataset /data/datasets/train.parquet \
  --eval-dataset /data/datasets/eval.parquet \
  --dataset-step-offset 0 \
  --skip-eval-before-train \
  --use-opd-relay \
  --opd-teachers stage0:2,stage1:2 \
  --opd-namespace "${RUN_NAMESPACE}" \
  --opd-algorithm vopd_topk \
  --opd-topk 16 \
  --opd-student-topk-mode posthoc \
  --opd-score-student-rollouts \
  --opd-routing-policy reward_gate \
  --opd-gate-fail-action skip \
  --opd-transport http \
  --opd-http-url http://127.0.0.1:19090 \
  --opd-timeout 1200 \
  --opd-poll 1
```

`OPD_STUDENT_LAUNCHER` 应以 `run-qwen3-4B-2xH100.sh` 为基础，由使用者按第 6 节自行派生。使用项目参考 Student 时保留默认 SHA 校验；只有自定义 Student 才增加 `--no-verify-student-step999`。

该命令使用 **Best+Skip**：

- `reward_gate`
- gate statistic 使用源码默认 `best`，所以故意不传 `--opd-gate-stat`
- 默认 `--opd-gate-eps=0`
- `--opd-gate-fail-action skip`

Median+Skip 只增加：

```bash
--opd-gate-stat median
```

`always_best` 是独立路由策略，不是 Best+Skip 的别名。

### 8.5 OPD 预期边界

默认配置：

```text
batch_size        = 2 contexts
agentic_rounds    = 2
n_student         = 4
student rollouts  = 2 * 2 * 4 = 16 per step
teacher choices   = 2 teachers * 2 candidates = 4 per eligible context/round
```

启动器内部：

```text
rollout_batch_size = batch_size * agentic_rounds = 4
global_batch_size  = rollout_batch_size * n_student = 16
```

两个 ReAct round 的 Student samples 合并为一个训练 batch，再执行一次 optimizer update，不是每个 round 分别更新一次梯度。

`--steps 100 --interval 50` 的预期：

- perf `0..99` 连续
- 每 step 4 个 gate/timeout 槽位，总计 400
- step 49 周期 eval
- step 49、99 HF/native/resume-ready checkpoint
- 不出现 perf `100`

## 9. Eval

推荐把 vLLM 和 `batch_query_eval.py` 都运行在 Compute Server，vLLM 只发布到 loopback，EDA 仍经 Tailscale SFTP 到 EDA Server。这样 EDA Server 不需要反向访问 Compute Server 的 `:8000`。

开始 eval 前，确认训练、Teacher 和 Worker 已正常停止，或 GPU/端口完全隔离。

### 9.1 启动本机 vLLM

```bash
export CKPT=/data/checkpoints/eval_model
export VLLM_IMAGE=replace-with-vllm-image

docker run -d --name llm4cov_eval_vllm \
  --runtime=nvidia --gpus '"device=0,1"' \
  --network bridge -p 127.0.0.1:8000:8000 \
  --shm-size=16g \
  -v "${CKPT}:/model:ro" \
  --entrypoint vllm "${VLLM_IMAGE}" \
  serve /model \
  --served-model-name llm4cov_eval \
  --tensor-parallel-size 2 \
  --host 0.0.0.0 \
  --port 8000
```

容器内 `0.0.0.0` 只通过 bridge 发布到宿主 `127.0.0.1:8000`。先用 `/v1/models` 验证服务。

### 9.2 动态读取 eval split

不要猜 dataset 长度：

```bash
python - <<'PY'
from datasets import load_dataset

for name in ("hez2024/CVDP-ECov-eval", "hez2024/AutoEval-ECov"):
    ds = load_dataset(name, split="eval")
    ids = [row["id"] for row in ds]
    print(name, len(ds), len(set(ids)))
PY
```

### 9.3 启动 CVDP 或 AutoEval

```bash
DATASET=hez2024/CVDP-ECov-eval   # 或 hez2024/AutoEval-ECov
N="$(DATASET="${DATASET}" python - <<'PY'
import os
from datasets import load_dataset

print(len(load_dataset(os.environ["DATASET"], split="eval")))
PY
)"
OUTPUT="/data/eval_results/$(date -u +%Y%m%dT%H%M%SZ).json"

python third_party/llm4cov_oss/scripts/batch_query_eval.py \
  --model llm4cov_eval \
  --base-url http://127.0.0.1 \
  --port 8000 \
  --tokenizer-dir "${CKPT}" \
  --dataset "${DATASET}" \
  --split eval \
  --start-idx 0 \
  --end-idx "${N}" \
  --n-samples 5 \
  --agentic-mode markov-agentic \
  --agentic-rounds 3 \
  --use-separate-agentic-client \
  --agentic-base-url http://127.0.0.1 \
  --agentic-port 8000 \
  --agentic-model llm4cov_eval \
  --agentic-tokenizer-dir "${CKPT}" \
  --temperature 0.7 \
  --top-p 0.8 \
  --agentic-temperature 0.7 \
  --agentic-top-p 0.8 \
  --max-completion-tokens 16384 \
  --agentic-max-completion-tokens 16384 \
  --timeout-seconds 1200 \
  --agentic-timeout-seconds 1200 \
  --server "${EDA_SERVER}" \
  --remote-repo-dir "${EDA_REPO_DIR}" \
  --output "${OUTPUT}" \
  --debug
```

有效完成应满足：

- 每个 context 恰好 5 个最终样本。
- 无重复、缺失或坏 JSON。
- samples/react 结构完整，允许符合代码语义的短路。
- 无未处理异常。
- Pass@1、Pass@5、Cov@1、Cov@5 均为有限值。

中断续跑时只补未完成的连续 index 区间。最终指标必须基于 base 和全部 resume segments 的逻辑并集计算，不能平均分段指标。

## 10. 关键参数

| 参数 | 推荐值 | 含义 |
|---|---:|---|
| `--batch-size` | `2` | 每个 OPD step 获取的原始 context 数 |
| `--n-student` | `4` | 每个 context、每个 round 的 Student rollout 数 |
| `NUM_AGENTIC_ROUNDS` | `2` | 训练 ReAct 轮数 |
| `--opd-teachers` | `stage0:2,stage1:2` | 两个 Teacher 各生成 2 个候选 |
| `--opd-algorithm` | `vopd_topk` | token-level top-k OPD |
| `--opd-topk` | `16` | 候选 token 数 |
| `--opd-student-topk-mode` | `posthoc` | rollout 后计算 Student 分布 |
| `--opd-routing-policy` | `reward_gate` | 按 Student/Teacher reward 选择来源 |
| `--opd-gate-stat` | 默认 `best` | Teacher reward 聚合，可改为 `median` |
| `--opd-gate-eps` | `0` | gate margin |
| `--opd-gate-fail-action` | `skip` | Teacher 不优于 Student 时跳过该组 |
| `--interval` | `50` | save 和训练中 eval 周期 |
| `--dataset-step-offset` | 依实验设计 | 同 seed shuffle stream 的位置偏移，不是新 seed |
| `OPD_EDA_TIMEOUT` | `360` 示例 | Worker 内单次 Teacher EDA timeout |
| `--opd-timeout` | `1200` 示例 | Student 等待整个 OPD job 的 timeout |

## 11. 输出、checkpoint 与 resume

启动器按 `ROOT_DIR`、`MODEL_NAME` 和 `SAVE_DIR_SUFFIX` 派生目录：

```text
<ROOT_DIR>/<model-name>/                 # HF checkpoint materialization
<ROOT_DIR>/<model-name>_torch_dist/      # Megatron conversion
<ROOT_DIR>/<model-name>_slime<suffix>/   # native training state
<ROOT_DIR>/<model-name>_<timestamp>/     # run log and step artifacts
```

HF checkpoint 用于推理与发布。native checkpoint 还包含 optimizer、rollout/data state 和 RNG，是精确 resume 所必需的。

只从完整 native checkpoint 恢复。恢复前确认：

- 对应 iteration 的 `.complete.json` 存在。
- `resume_ready_step_<N>.json` 有效。
- optimizer、两路 RNG 和 rollout/global dataset state 都存在。
- iteration 与最后一个可信 perf 一致。
- 新 attempt 使用独立 namespace、日志、archive 和 testbench 根。

```bash
export SAVE_DIR_ON_EXIST=resume
```

启动日志必须显示已加载的 rollout ID，且下一次 rollout 从 `N+1` 开始。只有 HF safetensors 时不能精确 resume。

## 12. 验证与监控

核心单元测试：

```bash
pytest -q \
  tests/test_opd_routing_policy.py \
  tests/test_opd_score_context.py \
  tests/test_opd_vopd_topk.py \
  tests/test_opd_vopd_pipeline.py \
  tests/test_resume_ready_marker.py
```

训练期间观察：

```bash
grep -E 'perf [0-9]+:|OPD_GATE|OPD_GATE_SKIP|OPD_STUDENT_ELIGIBILITY' /data/logs/student.log
grep -E 'OPD_WORKER_TIMING|OPD_WORKER_ERROR|Traceback|TimeoutError' /data/logs/opd_worker.log
nvidia-smi
```

同时核对：

- Ray job 状态和 perf 连续性。
- gate policy/stat/margin/fail action。
- Worker JSON/NPZ 可加载，top-k、rows、mask 和数值有限性正确。
- Student、Teacher、EDA result 可由 namespace/job ID 对齐。
- Teacher/Worker 无异常重启，端口只绑定 Compute Server loopback。
- Compute Server 到 EDA Server 的 SFTP 健康。
- EDA Server watcher、relay 和 simulator 健康。
- 正式训练由边界 watchdog 停止，且没有多跑一个 step。

健康训练不要重启 Teacher、Worker、Ray 或 watchdog。手动停止只用于 smoke 或明确失败；停止前保存日志与状态快照，不删除 checkpoint、testbench 或 EDA 输出。

## 13. 常见问题

### Worker 一直返回 pending

单机架构下优先检查 namespace、HTTP token、`127.0.0.1:19090`、Worker 进程和 EDA Server EDA queue。无需检查跨服务器 `:19090` ACL。

### Teacher 可用但没有 OPD loss

检查 `OPD_STUDENT_ELIGIBILITY` 和 `OPD_GATE`。Student EDA 失败、response 截断、Teacher 不优于 Student，或 `skip` 策略都可能使 OPD loss 为零；这不一定是故障。

### SAVE_DIR 已存在后训练立即结束

确认 `SAVE_DIR_ON_EXIST`。从头训练使用新后缀；恢复训练使用完整 native state 并设置 `resume`。

### 第二轮 ReAct 输入不正确

round 2 需要上一轮的完整 response 和 testbench，不能只用 context ID 代替。检查 multi-round metadata 是否完整传递。

### EDA timeout

`OPD_EDA_TIMEOUT` 控制 Worker 内单次 EDA；`--opd-timeout` 控制 Student 等待的整个 job。后者必须覆盖 Teacher 推理、多次 EDA、排队和网络时延。timeout fallback 不应被错误标记为 gate skip。

### Compute Server 重启后无法访问 EDA Server

检查 Tailscale 在线状态、`tag:server -> tag:eda:2222` grant、relay 授权公钥 fingerprint 和容器内密钥挂载。不要通过开放公网 SSH 或复制个人私钥来绕过问题。

## 14. 发布前隐私检查

提交前搜索个人路径、邮箱、主机、IP 和凭据前缀：

```bash
rg -n -i \
  '(/home/[^/ ]+|[[:alnum:]._%+-]+@[[:alnum:].-]+|hf_[[:alnum:]]+|ntn_[[:alnum:]]+|api[_-]?key|private[_-]?key)' \
  OPD_USAGE.md
```

文档中的通用变量名可以保留；真实值、个人标识、私有仓库和私有基础设施信息必须删除或替换为占位符。
