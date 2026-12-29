# 新服务器操作手册

## 准备目录和环境

把 `assets/runtime` 完整复制到目标服务器的持久工作目录。以下命令在复制后的目录中执行。程序的 `runs/lung2w_20261222` 和输出目录必须在同一支持 POSIX 文件锁与硬链接的可写文件系统上。提交使用硬链接将暂存 NIfTI 原子发布到输出目录。每个运行目录绑定一个输出目录。全新部署建议给 20,000 例成品、临时文件和权重预留至少 1.1 TB 可用空间。完整 DICOM 清单的未压缩体量约 1.81 TB，流水线逐例清理原始包。

目标环境需要可用的 NVIDIA GPU、CUDA 版 PyTorch、Python 3.10、systemd 用户管理器和 cgroup v2。运行脚本筛选至少有 11,500 MiB 空余显存的 GPU，可用 `LUNG2W_GPU` 指定物理编号或 GPU UUID。设备内的逻辑编号由程序处理。

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install 'torch==2.4.1' --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
export LUNG2W_PYTHON="$PWD/.venv/bin/python"
export LUNG2W_DATA="$PWD/Lung2w"
mkdir -p "$LUNG2W_DATA" runs/lung2w_20261222
python -B -m lung2w.weights
python -B -m lung2w.preflight
```

上面是已使用过的 CUDA 12.4 组合。若目标机驱动需要不同的 PyTorch CUDA 构建，按目标机环境选用兼容构建并先做实机首例测试。可复制原机 `runs/lung2w_20261222/weights/` 下的 `config.json`、`nnunet/` 和 `weights.json` 到同位置以省去重新下载。无论采用哪种方式，`preflight` 均核对固定权重的 SHA-256。若所在环境不支持用户级 cgroup，请用可执行 4 核亲和和 4/8 GiB 内存限制的现有任务调度环境部署，启动程序会核对实际限制。CPU 默认取当前可用的前四个逻辑核，也可设 `LUNG2W_CPUS`。需跨 SSH 注销保持运行时，确认目标用户的 systemd 用户服务可继续存活。

## 跑通首例，再继续完整队列

```bash
LUNG2W_PILOT_ID=126926 bash start.sh
python3 -B -m lung2w.live --watch 3
```

首例成功后服务自动退出，`runs/lung2w_20261222/pilot_verified.json` 记录该病例。检查对应的成品与分片元数据，并确认 `logs/exit_code` 为 `0`。使用同一工作目录和输出路径运行 `bash start.sh` 进入全量，首例计入总数。`LUNG2W_PILOT_ID` 可换成清单中的其他六位编号。

默认 `LUNG2W_SOURCE=auto` 会用 IDC 并周期性探测 NBIA 整包可用性。如果原站在目标机稳定快速可选 `nbia`，如果原站反复超时可选 `idc`。两种来源都必须与同一清单 UID、切片数量和字节数吻合。控制台可看 `python3 -B -m lung2w.live --watch 3`，日志在 `runs/lung2w_20261222/logs/worker.log`。使用 `systemctl --user stop lung2w-portable.service` 可让当前任务收尾。重连或重启后用同样的路径和环境变量再次执行 `bash start.sh`。

## 复用原服务器的成品

先按实际 SSH 入口连接源服务器。建立稳定的源副本，例如停止源处理后复制，或用存储快照。只迁移成品目录中的 `metadata.json`、编号分片及其成对 NIfTI。用可续传的 `rsync -a --partial` 从源拉取到目标的 `LUNG2W_DATA`，保留完整目录层次。源端持续写入时，单次复制不能作为稳定迁移，需用稳定副本或在源收尾后再同步一遍，不使用 `--delete`。保留原机文件。当前任务对旧项目以外的新服务器独立设置运行目录，无需复制旧 socket、锁、重试状态或未完成的临时包。

用原来同版本的 TotalSegmentator、nnU-Net、权重清单和同一病例 CSV。复制完成后，在目标服务空闲时运行 `python -B -m lung2w.preflight` 核对成品目录、模型指纹、病例、序列和文件配对。迁移的完整文件核验可运行 `python -B -m lung2w.audit --full`，它会逐病例重新读取文件并校验 SHA-256、形状、类型、坐标、归一化和标签。只让稳定且核验通过的成品参与续跑。源目标可能短暂并行时记录进度归属，避免把两台机器的计数直接相加。

## 处理异常与完成验收

`logs/exit_code` 的 65 对应 `needs_review.json` 中的病例，78 表示配置、目录、权重或校验错误，详细原因见 `fatal.json` 和日志。完成修正后可以用 `LUNG2W_RETRY_REVIEW=1 bash start.sh` 重新投递待复核病例。遇到失败先核对身份、来源和磁盘状态，保持清单与数据划分。不得替换或从清单中删掉失败病例来凑完成数。

全量成功时 `runs/lung2w_20261222/verified.json` 必须报告 20,000 人与 40,000 个 NIfTI，`archive_files` 为 0。该记录由最终逐文件 SHA-256 核验生成，病例提交前已经对数组做了数值和坐标读回。若需要独立逐体素复查，可用 `lung2w.audit --full`。这些完成条件适用于新服务器上最终汇总出的整套数据。
