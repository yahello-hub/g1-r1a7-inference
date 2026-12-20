# G1 × R1_A7 · ACT & OpenPI π0.5

Unitree G1 电柜操作与双机器人包裹分拣的有线推理代码。G1 使用 BrainCo 灵巧手和 FSM 505，R1_A7 使用双臂和 Dex1 夹爪。两台机器人各自读取相机与本体状态，在独立进程中运行策略。

| G1 · 电柜操作 | G1 × R1_A7 · 物流包裹分拣 |
| :---: | :---: |
| [![G1 打开柜门、操作断路器并关门](media/g1-cabinet.gif)](media/g1-cabinet.mp4?raw=1) | [![两台机器人在传送带两侧接力分拣](media/g1-r1a7-sorting.gif)](media/g1-r1a7-sorting.mp4?raw=1) |
| [完整视频 · 00:40](media/g1-cabinet.mp4?raw=1) | [完整视频 · 02:49](media/g1-r1a7-sorting.mp4?raw=1) |

预览经过加速和裁切。点击画面可查看或下载原速 MP4。视频展示任务场景，无法据此确定演示时的具体 checkpoint。

## 选择入口

| 机器人 | 策略 | 输入 | 输出与控制 |
|---|---|---|---|
| G1 | [ACT](g1/run_act.sh) | 四路 RGB 横向拼接成 480 × 2560，48 维状态 | 每帧 94 维，默认取前 30 帧，可选固定 root 或里程计 |
| G1 | [π0.5](g1/run_pi05.sh) | 左头相机、左右腕、语言、41 或 48 维状态 | 50 × 94，本机 ZMQ 服务端口 8014 |
| R1_A7 | [ACT](r1_a7/unitree_lerobot/eval_robot/ACT_eval/eval_r1_a7.py) | 四路独立 RGB 和具名关节状态 | 分拣示例为 14 个臂关节和 2 个夹爪电机角 |
| R1_A7 | [π0.5](r1_a7/serve_pi05.py) | 左头相机、左右腕、语言、16 维状态 | 24 × 16，本机 WebSocket 服务端口 8016 |

G1 的 94 维动作由 72 个 SMPL 关键点坐标、4 个骨盆四元数分量（wxyz）、6 个手腕值和 12 个手部目标组成。41 维状态为 29 个关节角和 12 个手部反馈，48 维在前面加 root 位置和四元数。R1_A7 的 16 维接口使用弧度，Dex1 电机角 0 表示闭合，5 表示打开。两个平台的权重和归一化统计不能互换。

## 运行环境

以下命令从仓库根目录执行。将示例路径换成已准备好的本地目录。仓库仅提供推理端，权重、数据集、机器人固件、SDK、相机服务和 OpenPI 基础库需单独准备。

- G1 客户端使用 Python 3.12、PyTorch、LeRobot 0.6.2、NumPy、OpenCV、pyzmq、msgpack、Pillow。预览需要 Tk，可用 `--no-camera` 关闭。用 `G1_PYTHON` 指定解释器，默认取当前环境的 `python`。
- R1_A7 客户端使用 Python 3.10 和训练配套的 LeRobot 0.4.1 源码，以及 PyTorch、OpenCV、pyzmq、logging-mp、msgpack、websockets 和视频解码依赖。用 `R1_PYTHON` 指定解释器。需要使用源码时，在该终端设置 `PYTHONPATH=/path/to/lerobot/src:/path/to/unitree_sdk2_python` 并导出。
- 真机客户端使用 CycloneDDS 0.10.2 和与机器人匹配的 Unitree SDK2 Python。G1 需包含 `unitree_sdk2py.g1.loco.g1_loco_client`。机器人端预先启动对应的四路图像和手部服务，G1 还需支持 `rt/fsm/teleop/cmd` 的 505 控制器。相机顺序为左头、右头、左腕、右腕。
- π0.5 由启动脚本拉起独立的 JAX 服务，退出时回收。使用训练配套的 OpenPI 源码和环境，准备好 tokenizer 缓存。G1 设置 `OPENPI_ROOT` 和 `OPENPI_ENV`（默认 `$OPENPI_ROOT/.venv-openpi`），服务端额外需要 pyzmq 和 msgpack。R1_A7 设置 `OPENPI_DIR`，包含 `packages/openpi-client/src`，服务解释器默认 `$OPENPI_DIR/.venv/bin/python`，可用 `PI_PYTHON` 覆盖。
- 可选安装 rerun-sdk。R1_A7 默认关闭可视化，开启时准备 A7 URDF 与对应 meshes，并传入 `VIZ=true` 和 `--urdf_path=/path/to/A7.urdf`。

## G1 电柜任务

电柜示例使用 ACT。指定包含 `pretrained_model/` 的训练步目录，保留其中的配置、权重、预处理器和反归一化文件。先检查数据形状，再连接传感器。

```bash
export CABINET=/models/act_2026_10_30_cabinet_300/180000
export G1_NET=enp131s0 G1_CAMERA=192.168.123.164

./g1/run_act.sh --checkpoint "$CABINET" --self-test
./g1/run_act.sh --checkpoint "$CABINET" --net "$G1_NET" --server "$G1_CAMERA" --preflight
./g1/run_act.sh --checkpoint "$CABINET" --net "$G1_NET" --server "$G1_CAMERA" --dry-run
```

ACT 预览按 `p` 模拟进入 505，再按 `k` 启停推理，按 `q` 退出。固定 root 模式只更新姿态和关节等反馈，位置保持配置值。若演示数据使用相对里程计，给以上命令加前缀 `ROOT_MODE=odom`，并检查 `rt/odommodestate`。该模式将起点 XY 归零，并将位移旋转到初始朝向坐标系。

仅在核实任务权重、初始站位、柜门和断路器位置后，在断电的演示电柜上启用实机。固定位置版本的启动命令如下。

```bash
./g1/run_act.sh --checkpoint "$CABINET" --net "$G1_NET" --server "$G1_CAMERA" --live --accept-fixed-root
```

实机会初始化手部，按 `p` 进入 505，按 `k` 启动动作。结束时先按 `k` 停止策略，再按 `p` 返回 801，按 `q` 退出。里程计版本使用 `ROOT_MODE=odom` 和 `--live`，省去 `--accept-fixed-root`。

## G1 × R1_A7 联合分拣

两个工位由传送带衔接。下面按 R1_A7 整理面单并送件、G1 按屏幕提示分区的组合给出启动示例。任务分工取决于各工位加载的权重。这里提供独立推理入口，传送带启停、工位互锁和调度由现场系统负责。

**G1 分区工位**用单独的终端或主机加载分区 ACT。先用下列命令预览。确认画面中分区屏幕和包裹朝向与采集时一致后，再按上文的固定 root 或里程计流程启动。

```bash
export G1_NET=enp131s0 G1_CAMERA=192.168.123.164
export SORT_ACT=/models/act_Parcel_CrossRegion_Sorting/checkpoints/800000
./g1/run_act.sh --checkpoint "$SORT_ACT" --net "$G1_NET" --server "$G1_CAMERA" --dry-run
```

**G1 切换到面单转移任务**时，可以用以下 π0.5 示例。脚本会在 `assets/<asset-id>/norm_stats.json` 读取该训练步的统计。此时下游要配套使用分拣策略。

```bash
export OPENPI_ROOT=/opt/openpi-g1
export OPENPI_ENV="$OPENPI_ROOT/.venv-openpi"
export OPENPI05_CHECKPOINT=/models/openpi_black_label_up_sorting/495000
export OPENPI05_ASSET_ID=local/lerobot_v2_9.1_black_label_up_and_parcel_sorting
export G1_NET=enp131s0 G1_CAMERA=192.168.123.164

./g1/run_pi05.sh --inspect-checkpoint
./g1/run_pi05.sh --model-smoke-test
./g1/run_pi05.sh --net "$G1_NET" --server "$G1_CAMERA" --preflight
./g1/run_pi05.sh --net "$G1_NET" --server "$G1_CAMERA" --lang orient_label_up_and_transfer_conveyor --dry-run
```

π0.5 预览直接按 `k`。两个 G1 入口均默认只读，预览时手部反馈用零向量代替。实机需将 `--dry-run` 换成 `--live`，按键同电柜任务。切换 π0.5 任务时同时更换 `--checkpoint`、`--asset-id`、`--lang`。ACT 按任务更换 `--checkpoint`。训练步和场景需自行匹配。

**R1_A7 工位**使用独立的 DDS 网络或隔离的机器人网段。两个平台都有 `rt/lowstate` 等同名话题，先核对各自的状态与相机来源。R1_A7 读取 LeRobot v3 数据集的关节顺序、任务文字和所选 episode 的初始动作。以下展示分拣端的命令格式。

```bash
export ROOT=/datasets/r1a7/black_label_up
export REPO_ID=local/black_label_up_r1a7
export POLICY=/models/act_r1_black_label_up/checkpoints/300000
export EPISODE=0
export NET=enp49s0 IMAGE_HOST=192.168.123.164

MAX_STEPS=150 ./r1_a7/run.sh rerun act
MAX_STEPS=150 ./r1_a7/run.sh dry act
```

若使用 R1_A7 的 π0.5，下面是同一面单整理任务的 16 维示例。若换用其他任务的旧版 LeRobot v2.1 数据和 ACT 权重，需先准备训练配套的 v3 数据视图及兼容的处理器文件。

```bash
export OPENPI_DIR=/opt/openpi-r1a7
export ROOT=/datasets/r1a7/black_label_up
export POLICY=/models/pi05_black_label_up_r1a7_pile/499999
export REPO_ID=local/black_label_up_r1a7
export ASSET_ID=local/black_label_up_r1a7
MAX_STEPS=150 ./r1_a7/run.sh rerun pi05
MAX_STEPS=150 ./r1_a7/run.sh dry pi05
```

`rerun` 离线回放并执行模型，`dry` 读取真机传感器。π0.5 默认从数据集取任务文字，设置 `PROMPT` 可覆盖。检查 [头部目标](r1_a7/teleop/image_server/head_pose.json) 和所选 episode 首帧。确认后，在相应配置下将 `dry` 改为 `real`。**R1_A7 在 real 模式会先向首帧姿态运动，再等待输入 s 并回车启动策略。** 按 Ctrl+C 退出。联合运行时先准备下游，再开始上游送件。
