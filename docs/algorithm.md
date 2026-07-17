# 4 Exo + Moving Ego MonoFusion

## 1. 五视角同步与坐标

相机槽位固定为：`0=Ego`，`1..4=Exo`。预处理从 Ego-Exo4D 的
frame-aligned 视频读取相同帧号，将画面中心裁剪并缩放为 `512×288`，同时精确更新
针孔内参。

`Dy_train_meta.json` 为每个时刻保存五组内参和 camera-to-world 矩阵。四个 Exo 的
位姿不随时间变化，Ego 使用官方逐帧轨迹，因此移动相机提供的新观察会落到同一个世界
坐标系，而不是被误当成第五个固定机位。

## 2. 动态掩码

GroundingDINO 使用 `person. basketball.` 文本提示检测场景中的所有人和球。检测框
分别作为 SAM2 object id 在视频中传播，最终逐像素取并集，得到动态前景掩码。覆盖画面
比例异常大的检测会被剔除，避免 Ego 开头的近距离遮挡把整幅图当成动态物体。

## 3. EgoMono4D 第一人称先验

移动 Ego（cam00）额外经过 EgoMono4D 的四帧滑窗推理，得到视频深度、对应置信度和
飞点掩码。模型输入会执行等比例放大与中心裁剪；导出器严格逆变换回 `512×288`，未被
模型观察到的左右边缘置为无效，而不是横向拉伸深度。

EgoMono4D 预测的内参和位姿只保存用于诊断。实际融合继续使用 Ego-Exo4D 官方内参和
逐帧 camera-to-world，从而避免单目尺度漂移覆盖官方标定。

## 4. 轨迹与外观

每个视角独立运行 BootsTAPIR。只在动态掩码内布置查询点，并在训练实际使用的同步时刻
之间跟踪。这样保持 MonoFusion 的 `query_time × target_time` 轨迹约束，同时避免为未参与
训练的帧生成平方级文件。

DINOv2 对完整 16:9 图像提取特征；五路相机共享同一 PCA 空间并降到 32 维，供跨视角
动态高斯初始化和特征监督使用。

## 5. 五视角几何先验

每个同步时刻将四路 Exo 和一路 Ego 一起送入 DUSt3R。该时刻五个相机的内外参都从
`Dy_train_meta.json` 读取并设为几何优化先验，尤其是 Ego 位姿逐帧更新。

四路 Exo 使用 MoGE 稠密单目深度，Ego 使用 EgoMono4D 视频深度。每帧在以下交集内
通过深度比值的稳健中位数估计尺度：DUSt3R 有效背景、SAM2 静态区域、单目深度有效
区域；Ego 还要求 EgoMono4D confidence 大于阈值。由此将五路深度统一到 DUSt3R/官方
相机坐标所约束的米制世界几何。

## 6. Gaussian 初始化

动态掩码内的 2D TAPIR 轨迹结合对齐深度、相机内参和逐帧位姿反投影为世界坐标 3D
轨迹。来自五个视角的轨迹合并后，通过 DINO 特征聚类并用加权 Procrustes 初始化运动
bases；每个动态 Gaussian 学习对 bases 的组合系数。

静态背景由五路深度反投影、合并和采样得到。背景 Gaussian 只保留一份静态位置；动态
Gaussian 在规范时刻保存位置，通过每个时刻的 SE(3) motion bases 得到时变位置。

## 7. 五视角联合优化

每次训练从五个同步数据集取同一时间附近的样本。GSplat 使用各自当时的 `world-to-camera`
和内参渲染同一个动态场，优化颜色、深度、前景掩码、2D/3D 轨迹、DINO 特征、运动平滑
以及 Gaussian 参数。Ego 和 Exo 都进入同一损失，而不是先各自生成 PLY 再做点云拼接。

## 8. 单文件导出

标准 PLY 不表示时间，因此导出采用一个 time-aware 累积点云：

- 静态 Gaussian 写一次，`time=-1`、`dynamic=0`；
- 动态 Gaussian 在各训练时刻写入，`time>=0`、`dynamic=1`；
- 额外保存激活后的 opacity。

普通查看器显示完整动态轨迹的空间包络；读取自定义属性的查看器可以按 `time` 筛选。
