---
name: lung2w-download-prepare
description: 在另一台 Linux GPU 服务器下载、分割和验收 Med-VGGT 的 Lung2w 20,000 例 NLST 胸部 CT。支持从头下载整套队列，或迁移已处理的成品并续跑剩余病例。用于数据准备。
---

# Lung2w 下载与处理

使用随技能附带的 [运行程序](assets/runtime/) 和 [服务器操作手册](references/server.md)。固定队列是 NLST 中一人一个 CT 序列的 20,000 人清单，保留原有 16,000 / 2,000 / 2,000 划分。可从公开 NBIA 整包下载，超时转 IDC GCS 或 S3 的同序列切片。

1. 在目标服务器确认输出目录、GPU、磁盘和既有成品。用户要求迁移已有成果时，先做有校验的成品迁移。全新任务默认在目标服务器从头处理完整清单。
2. 配置 CUDA Python 环境、六份固定权重和持久化的 systemd 用户服务。用一例通过实际下载、DICOM 身份检查、GPU 分割和 NIfTI 回读，再继续完整队列。参考操作手册中的首例与续跑步骤。
3. 保持下载和处理服务最多 4 核、4 GiB 内存软限制、8 GiB 硬限制和两路传输并发。使用目标机实际可用的 CPU 和 GPU。以每例成对输出核验完成作为进度，确认暂存数据在提交成功后清理。
4. 输出保留 `256×256×256` 的 float32 `volume.nii.gz` 和 uint8 `seg.nii.gz`。分割类别为 0 背景和空气、1 骨骼、2 双肺、3 其余软组织。体数据按 `(clip(HU, -1000, 2000) + 1000) / 3000` 归一化。保留体素间距、原点、方向、轴序及原始 CT 几何信息。分片 JSON 记录来源、校验值与质控。
5. 保留断点并处理可恢复的失败。仅当 20,000 个指定病例、40,000 个成品文件、原始缓存清理及最终校验全部通过且生成 `verified.json` 时，报告全量完成。涉及 Mac 回传时沿用项目原服务，随包的服务器独立运行版专用于 NBIA / IDC 直取。训练由原项目独立管理。

数据来源 TCIA NLST，CC BY 4.0，DOI 10.7937/TCIA.HMQ8-J677。分割由 TotalSegmentator 生成。 [TCIA 数据页](https://www.cancerimagingarchive.net/collection/nlst/)
