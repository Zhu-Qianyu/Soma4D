<div align="center">

# Soma4D-0

**基于四维点查询的世界坐标系手部运动流式重建**

[南洋理工大学](https://www.ntu.edu.sg/) · [MARS Lab](https://marslab.tech/)

[72 秒发布视频](demo/Soma4D-0.mp4) · [交互式三维演示](demo/xperience_5min_barehand_3d.html) · [实验数据](docs/results/README.md) · [English](README.md)

<a href="demo/Soma4D-0.mp4"><img src="assets/soma4d-0.jpg" width="100%" alt="Soma4D-0 从第一视角视频重建倒牛奶时的双手运动。点击查看发布视频。"></a>

</div>

**指尖相对桌面移动了多远？** 当头戴相机跟着手一起动，指尖可能几乎停在同一个像素上。在下方样例的两帧之间，右手食指指尖的回投影只相差 **0.77 像素**，模型估计它在世界坐标系里移动了 **16.85 厘米**。

Soma4D-0 从单目 RGB 视频估计相机内参、相机轨迹和双手各 21 个关节的三维位置。双手与相机共用以第一帧相机为原点的坐标系，单位为米。单张 NVIDIA A100 上，世界系手部重建的整体吞吐量为 **85.01 FPS**，共计 3,600 帧，计时不含解码和渲染。

## 先试一段真实预测

下载 [Xperience-10M 交互式演示](demo/xperience_5min_barehand_3d.html)，在支持 WebGL 的浏览器中本地打开。拖动视角，切换两条相机轨迹，观察保留历史视角对长程漂移的影响。

要复算开头的指尖位移，只需在仓库根目录运行以下代码。样例来自 H2O 的 600 帧模型预测，无需权重、GPU 或 MANO 文件。

```python
import numpy as np

with np.load("demo/h2o_600.npz") as pred:
    a, b = 360, 473  # 从 0 开始计帧，右手编号为 1，食指指尖编号为 8
    uv = pred["mano_uv"][:, 1, 8] * 255
    xyz = pred["mano_xyz_world"][:, 1, 8]
    print(f"图像位移 {np.linalg.norm(uv[b] - uv[a]):.2f} 像素")
    print(f"世界系位移 {100 * np.linalg.norm(xyz[b] - xyz[a]):.2f} 厘米")
```

这两个数来自同一组预测。要判断三维误差，需要与标注比较。

## 工作原理

<img src="assets/point-queries.png" width="100%" alt="手部查询先按关节身份定位，再结合局部图像与射线查询三维位置。静态场景点用于相机配准。">

1. **按关节身份找位置。** 第一次查询用左右手和关节编号定位像素。第二次保留关节身份，加入像素坐标、9 × 9 的局部图像和对应射线，再用同一解码器预测三维关节与细化后的二维位置。
2. **统一手部和场景尺度。** 手部关节和场景点共用三维坐标预测层。通过拟合 MANO 得到骨长比例，把两类预测一起换算为米。
3. **把双手放回世界。** 对同一时刻的静态场景点，只改变查询的参考相机，获得一组三维对应点。刚体配准给出相对位姿。模型在最近十对帧之外保留六对历史帧，帮助相机重访旧视角时抑制漂移。

## 运行自己的视频

需要 Python 3.10 及以上版本。请先安装与本机硬件匹配的 PyTorch。安装后可以立即导出仓库自带的样例。

```bash
git clone https://github.com/Zhu-Qianyu/Soma4D.git
cd Soma4D
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
soma4d-export-html --npz demo/h2o_600.npz --stride 1 --out-html outputs/sample.html
```

浏览器打开 `outputs/sample.html` 时会从 jsDelivr 加载 Three.js。处理自己的视频需另备兼容权重和 [MANO](https://mano.is.tue.mpg.de/) 的 `MANO_LEFT.pkl`、`MANO_RIGHT.pkl`。仓库不含这些文件。

```bash
soma4d-infer --video input.mp4 \
  --checkpoint checkpoints/ckpt_step05000.pt --mano-dir data/mano \
  --max-frames 600 --out-npz outputs/pred.npz --out-mp4 outputs/overlay.mp4

soma4d-export-html --npz outputs/pred.npz --out-html outputs/scene.html
```

模型名为 Soma4D-0。包名、命令行和权重键名保留原有写法。详见 [Python 接口、坐标定义和训练说明](docs/usage.md)。

## 世界系手部重建结果

以下为 S2 第 5,000 步 EMA 的结果。三个数据集共 955 个 150 帧窗口，每个窗口独立初始化。各方法自行估计内参，使用共同有效观测。W₀ 为初始相机坐标系下的关节平均误差，单位毫米，越低越好。

| 方法 | H2O ↓ | HOT3D ↓ | ARCTIC ↓ |
|:--|--:|--:|--:|
| MINT | 264.71 | 109.63 | 140.84 |
| MINT + UKF | 264.74 | 109.60 | 140.80 |
| EgoFound3R | 115.17 | 109.24 | 92.91 |
| **Soma4D-0** | **40.11** | **35.46** | **41.97** |

HOT3D 有 605 个窗口满足共同手部评分条件。评估数据与开发集有重叠，部分 HOT3D 佩戴者在训练中出现过。

在另选的六段 600 帧连续录像上，世界系手部平均误差为 **36.27 mm**。保留历史视角后，相机位置平均误差从 111.83 mm 降至 **22.94 mm**。这些片段包含视角重访，长距离单向移动仍需更多验证。未知镜头上的二维回投效果也不能单独验证深度和尺度。

[完整对比表](docs/results/world150_table.csv) · [长序列指标](docs/results/long600.csv) · [计时明细](docs/results/soma_speed_six.csv) · [更多演示](demo/README.md)
