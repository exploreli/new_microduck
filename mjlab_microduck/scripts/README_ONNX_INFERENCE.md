# Microduck ONNX 策略推理与可视化

本目录提供 `infer_onnx_viser.py`：在 MuJoCo 中运行训练好的 ONNX 策略，通过网页
（Viser + mjviser）远程查看，并镜像真机部署端的**多策略路由**逻辑。脚本同时提供
`--headless` 无头验证模式，可以脱离浏览器、脱离实时对每个策略槽位做脚本化实测。

- **`infer_onnx_viser.py`**：远程网页可视化 + 终端键盘控制，可在无显示服务器上运行，
  渲染完整 MuJoCo 模型（与 `uv run play Mjlab-Velocity-Microduck` 一致的可视化）。
  支持同时加载全部 9 个 RL 槽位（两只脚的踢球各算一个），并按真机 `PolicyRouter` 的规则在它们之间切换。

## 安装

```bash
source .venv/bin/activate
uv pip install onnxruntime viser mjviser
```

## 九个策略槽位

所有槽位共用同一个 61D 观测缓冲，只是对其中 3 维 twist 槽的解释不同。脚本按
`Microduck-build-tutorial/microduck/src/constants.py` 里注册的 `CommandProfile`
逐一还原，训练任务 ID 也用于启动校验：

| 槽位 | 命令行选项 | 训练任务 | twist 语义 | head 槽 | 路由层 | 训练资产 |
|------|-----------|----------|-----------|---------|--------|----------|
| `walk` | `--walk` | Mjlab-Velocity-Microduck | `(vx, vy, ωz)` 速度请求 | 生效 | locomotion | `scene_walk.xml` |
| `velstand` | `--velstand` | Mjlab-VelStand-Microduck | `(vx, vy, ωz)` 速度请求 | 生效 | locomotion（**独占**，见下文） | `scene.xml` |
| `stand` | `--stand` | Mjlab-Stand-Microduck | 恒 0 | 生效 | locomotion | `scene_walk.xml` |
| `sitstand` | `--sitstand` | Mjlab-SitStand-Microduck | `(坐下标志, 0, 0)`，0=站 1=坐 | 生效 | locomotion（静止槽） | `scene.xml` |
| `groundpick` | `--groundpick` | Mjlab-GroundPick-Microduck | `(cos2πφ, sin2πφ, 0)` 相位时钟 | **零填充** | episodic | `scene.xml` |
| `roulade` | `--roulade` | Mjlab-Roulade-Microduck | 恒 ~0（不可命令） | **零填充** | episodic | `scene.xml` |
| `ballkick` | `--ballkick` | Mjlab-BallKick-Right-Microduck（旧 id 也解析到右脚） | 恒 ~0（不可命令） | **零填充** | episodic | `scene_ball.xml` |
| `ballkick_left` | `--ballkick-left` | Mjlab-BallKick-Left-Microduck | 恒 ~0（不可命令） | **零填充** | episodic | `scene_ball.xml` |
| `standup` | `--standup` | Mjlab-StandUp-Microduck | 恒 0（不可命令） | 生效 | recovery | `scene.xml` |

也可以用通用形式加载：`--policy sitstand=xxx.onnx`（可重复）。旧的
`--walking` / `--standing` 仍然接受，等价于 `--walk` / `--stand`。任务 ID 列只用于
启动打印与报错文案：真正的校验是观测维度（61D）、动作维度（14）和 ONNX 里的
`joint_names` 顺序。两只脚的踢球因此是**两个槽位、两个文件**（右脚
`--ballkick ballkick.onnx`，左脚 `--ballkick-left ballkick_left.onnx`）：同一份 61D
契约，不同的只是权重里的那条腿，观测里没有任何一项能表达“用哪只脚”。
加载哪个就按哪个键，道具边跟着请求走（见 `--kick-foot`）。

`groundpick` / `roulade` / `ballkick` / `ballkick_left` 的任务把头/颈命令项用 0 填充训练（喙部动作、
以头为支点的翻滚、踢球本身就是任务的一部分），所以这些槽位激活时网页里的头部
滑条不起作用，这是符合训练契约的。

## 61D 观测契约

```
obs = base_ang_vel(3) + projected_gravity(3) + joint_pos_rel(14)
    + joint_vel(14) + last_action(14) + command(13)
command = twist(3) + head_pose(4) + body_pose(6)
```

- IMU 项在 trunk 体系，**不再烘焙 BNO080 安装四元数**。训练只对每个环境随机 ±6°
  的安装误差，其均值就是 trunk 体系，因此推理直接喂真实 trunk 体系数值。
  陀螺挂在 `imu` **site** 上，脚本做的是 site → world → trunk 两次旋转；若再叠加
  安装四元数就会转两次。
- head_pose 是弧度增量而不是归一化值，与训练 `UniformPoseCommand` 和部署
  `head_behavior` 一致。滑条范围取自训练末段 `HEAD_POSE_RANGE_FINAL`：
  neck_pitch / head_pitch ±1.10，head_yaw ±1.40，head_roll ±0.31。
- **交互 viewer 的 head 命令 = 手动滑条偏移 + 实时 `head_behavior` 序列器**
  （idle 张望 + `1/2/3` 情绪 keyframes），逐字移植部署端
  `microduck/src/moves/head_behavior.py`，两者相加后按 `HEAD_CMD_LIMITS` 钳位，
  写入同一个 4D head_pose 槽。`--headless` 会关闭序列器（`live_head=False`），
  只用手动偏移，保证 z / 倾角等测量确定可复现（idle 随机张望不会污染数据）。
- 启动时会校验 ONNX 的 `joint_names`、`observation_names`、`default_joint_pos`、
  `action_scale` 元数据；维度不是 61D 输入 / 14D 输出会直接报错。

## 部署式路由

`--pin` 未指定时，脚本按真机 `microduck/src/scheduler.py::PolicyRouter` 的三层优先级
选择当前槽位（高优先级抢占低优先级）：

1. **recovery（standup）**：`gravity_z > -0.2`（倾角约 >78°）或按 `u` 主动请求时接管；
   `gravity_z ≤ -0.9` 稳定保持 `0.5 s` 视为起身完成；单次尝试上限 `8 s`，失败后隔
   `1 s` 再试。standup 的冻结阈值是 `2.0`（即永不冻结）——对它来说"倒地"就是输入。
   注意这个 78° 阈值与训练摔倒出生带（75–90°）有一段约 23% 的重叠缺口：倾角落在
   75–78.5° 时路由不会自动接管（真机阈值来自 `microduck/src/scheduler.py`，本脚本
   只复现、不重新调参），因此 `--headless` 的 routing 步骤固定用 88° 出生，而不是
   从带子里抽签。装了 `velstand` 时这一层整体关闭，`u` 请求也会被忽略（见第 3 条）。
2. **episodic（groundpick / roulade / ballkick / ballkick_left）**：一次请求锁定一个完整窗口，recovery
   层持有管线时不会接受新手势；几个手势同时在排时按注册顺序
   `groundpick` → `roulade` → `ballkick` → `ballkick_left` 执行。四个槽的**交出条件完全不同**：
   - `groundpick`：锁定整个相位周期（`GP_PERIOD = 4 s`），超时 `6 s`；倾角超过
     `75°`（`gravity_z > -0.26`）则冻结网络并结束本集。
   - `roulade`：必须真的翻过去（`ROULADE_INVERTED_GRAVITY_Z = 0.0`，即 trunk 一度
     朝天）再回到 ~25° 以内（`RECOVERY_UPRIGHT_GRAVITY_Z = -0.9`，对应 tilt<25.8°）
     并保持 `0.5 s`，最长 `7 s`（`ROULADE_ATTEMPT_S`）。退出门限保持 `-0.9`，不单独放宽。
     这个共用门限只看倾角，不看高度：`2026-11-25_11-28-45` 的 7000 轮 checkpoint
     实测达到 `max_tilt≈116°` 后回弹到 `14–24°`，但停在 `z≈0.072 m` 的低蹲姿，因此路由会
     正常交回 sitstand，而 sitstand 能把它拉到 `z≈0.115 m`。这证明交棒可用，但 roulade
     自身没有完成站立落地。冻结阈值仍是 `2.0`：翻滚本来就要经过所有倾角门限。
     `--headless` 的单槽验收还要求喙朝下越过支点、离面角速度
     `sqrt(omega_x²+omega_z²) < 2.5 rad/s`、侧轴偏离水平小于 30°，并回到出生朝向附近；
     只超过 90° 总倾角的侧滚/拧滚不会算作正常翻滚。
   - `ballkick` / `ballkick_left`：只有时间窗 `KICK_WINDOW_S = 2.0`，没有任何退出判据—— actor 看不到
     球，观测里没有“球已离开”这件事。两只脚共用同一个画像对象（窗长、冻结门、摔倒
     门限都与脚无关），差别只在权重和球的摆放边。冻结门沿用 walk 的 `-0.5`（60°）：训练 时保住了
     `fell_over` 高度终止（踢球不躺下），超过 60° 就是一次失败的一脚，应该交还给
     locomotion / recovery。
3. **locomotion**：`‖vel_cmd‖ > 0.05` 用 `walk`，否则交给"静止槽"
   （已加载时优先 `sitstand`，否则 `stand`）；回到静止槽需要连续
   `25 tick`（0.5 s）迟滞，交回 `walk` 则立即生效。

   **velstand 是例外**：它把“走路”和“自愈”训成同一个网络，加载后独占这一层——行走
   分支和静止分支都是它（`sitstand` / `stand` 不再被路由），recovery 层同时关闭；它的
   冻结阈值也是 `2.0`，因此永不中断。镜像常量是
   `SELF_RECOVERING_SLOTS = ("velstand",)`，对应部署端
   `constants.SELF_RECOVERING_POLICY_SLOTS`。理由：`last_action` 是该网络自己的历史，
   自愈做到一半交给另一个网络，就是交给一个从没见过这种观测的策略。

每个槽位还有自己的倾角保护：`gravity_z` 高于该槽阈值时网络停止推理、目标保持，
避免在已经摔倒的状态下继续输出。

## 使用示例

```bash
# 单个走路策略
uv run python scripts/infer_onnx_viser.py --walk /path/to/walk.onnx

# 指定远程访问地址与端口
uv run python scripts/infer_onnx_viser.py --walk /path/to/walk.onnx --host 0.0.0.0 --port 8080

# 带初始速度命令
uv run python scripts/infer_onnx_viser.py --walk /path/to/walk.onnx --lin-vel-x 0.2

# 坐下 / 站立姿态策略（会自动切到 scene.xml，即 allcollisions 资产）
uv run python scripts/infer_onnx_viser.py --sitstand ../microduck/src/agents/sitstand.onnx --sit

# 一次手势：进入网页后按 p，或点 "Ground pick x1"
# 注意：颈部范围扩大后的 groundpick 必须使用从头重训的新 checkpoint；
# 下方旧日期路径只是命令格式示例，不能用于验证新奖励配方。
uv run python scripts/infer_onnx_viser.py \
  --sitstand /path/to/sitstand.onnx --groundpick /path/to/groundpick.onnx

# 多策略联合：posture 组的静止槽必须用 sitstand，不能混入 walk 组的 stand

uv run python scripts/infer_onnx_viser.py \
  --sitstand ../microduck/src/agents/sitstand.onnx \
  --roulade logs/rsl_rl/mjlab_microduck_roulade/2026-11-27_19-04-44_mjlab_microduck_roulade/2026-11-27_19-04-44_mjlab_microduck_roulade.onnx \
  --groundpick logs/rsl_rl/mjlab_microduck_groundpick/2026-11-27_19-03-07/2026-11-27_19-03-07.onnx
# 9 个槽位同时加载受两条硬约束（详见「三套训练资产」和「部署式路由」）：
#   (a) 训练资产分组：{walk, stand} 只吃 scene_walk.xml；{sitstand, groundpick,
#       roulade, standup, velstand} 吃 scene.xml；两只脚的踢球都需要 scene_ball.xml
#       （= scene.xml + 球，posture 组也兼容）。--scene auto 只会挑一个 XML，
#       跨组同命令另一组在 --headless 里被标 SKIPPED。
#   (b) velstand 独占 locomotion 层：加载后 sitstand / stand / standup 全部不再
#       被路由（recovery 层同时关闭），所以 velstand 只与四个手势组合。
#
# [OK] 可同时启动 —— 走路 + 站立（scene_walk.xml）
uv run python scripts/infer_onnx_viser.py \
  --walk logs/rsl_rl/mjlab_microduck_velocity/2026-11-27_22-04-47_neck-range/2026-11-27_22-04-47_neck-range.onnx \
  --stand ../microduck/src/agents/stand.onnx
#
# [OK] 可同时启动 —— sitstand 静止槽 + 四个手势 + standup 起身
#      （--scene auto 见踢球槽自动切 scene_ball.xml；去掉两个踢球选项则回落 scene.xml）

uv run python scripts/infer_onnx_viser.py \
  --sitstand /home/dev_common/lizhifeng/project/duck/logs/rsl_rl/mjlab_microduck_sitstand/2026-11-28_00-39-55_neck-range/2026-11-28_00-39-55_neck-range.onnx \
  --roulade logs/rsl_rl/mjlab_microduck_roulade/2026-11-27_19-04-44_mjlab_microduck_roulade/2026-11-27_19-04-44_mjlab_microduck_roulade.onnx \
  --groundpick logs/rsl_rl/mjlab_microduck_groundpick/2026-11-27_19-03-07/2026-11-27_19-03-07.onnx \
  --ballkick /home/dev_common/lizhifeng/project/duck/logs/rsl_rl/mjlab_microduck_ball_kick_right/2026-11-28_03-20-55_neck-range/2026-11-28_03-20-55_neck-range.onnx \
  --ballkick-left /home/dev_common/lizhifeng/project/duck/logs/rsl_rl/mjlab_microduck_ball_kick_left/2026-11-28_04-33-52_neck-range/2026-11-28_04-33-52_neck-range.onnx \
  --standup /home/dev_common/lizhifeng/project/duck/logs/rsl_rl/mjlab_microduck_standup/2026-11-28_02-01-59_neck-range/2026-11-28_02-01-59_neck-range.onnx
#
# [OK] 可同时启动 —— velstand 自愈 + 手势（sitstand / stand / standup 全部让位）
uv run python scripts/infer_onnx_viser.py \
  --velstand ../microduck/src/agents/valstand.onnx \
  --groundpick logs/rsl_rl/mjlab_microduck_groundpick/2026-11-12_17-21-35/2026-11-12_17-21-35.onnx \
  --roulade ../microduck/src/agents/roulade.onnx \
  --ballkick ../microduck/src/agents/ballkick.onnx
#
# [NO] 不能同时启动 —— walk/stand 与 posture 组属不同 XML，想 9 槽全测分两批跑：
uv run python scripts/infer_onnx_viser.py --scene walk --headless \
  --walk ../microduck/src/agents/walk.onnx \
  --stand ../microduck/src/agents/stand.onnx
uv run python scripts/infer_onnx_viser.py --scene ball --headless \
  --sitstand ../microduck/src/agents/sitstand.onnx \
  --groundpick logs/rsl_rl/mjlab_microduck_groundpick/2026-11-12_17-21-35/2026-11-12_17-21-35.onnx \
  --roulade ../microduck/src/agents/roulade.onnx \
  --ballkick ../microduck/src/agents/ballkick.onnx \
  --standup ../microduck/src/agents/standup.onnx
#
# [NO] 不能同时启动 —— velstand 与 sitstand / stand / standup 路由互斥：
#      需要静止槽 sitstand 或起身槽 standup 时不要加 --velstand，加了它们也不会被路由；
#      反之需要 velstand 自愈就只单独跑它或只与手势组合。
uv run python scripts/infer_onnx_viser.py --velstand ../microduck/src/agents/velstand.onnx
uv run python scripts/infer_onnx_viser.py \
  --sitstand ../microduck/src/agents/sitstand.onnx \
  --standup ../microduck/src/agents/standup.onnx
#
# [NO] 不能同时启动 —— 两只脚的踢球在非 --scene ball 下都没有球可踢，--headless 会 SKIPPED；
#      与其他 posture 槽组合时 --scene auto 会自动切 ball，单跑请显式 --scene ball。
#      但“单跑”还有第二个前提，见下面「验证一次踢球」：只装手势槽时它是待机策略。

# 一次翻滚：进入网页后按 o（部署端真机键位是 r，本脚本的 r 已被站立复位占用），
# 或点 "Roulade (o)"
uv run python scripts/infer_onnx_viser.py \
  --sitstand ../microduck/src/agents/sitstand.onnx --roulade ../microduck/src/agents/roulade.onnx

# 验证一次踢球：必须带球资产，而且必须再带一个待机槽

uv run python scripts/infer_onnx_viser.py \
  --sitstand ../microduck/src/agents/sitstand.onnx \
  --ballkick logs/rsl_rl/mjlab_microduck_ball_kick_right/2026-11-25_19-42-31_ball_kick_right/2026-11-25_19-42-31_ball_kick_right.onnx \
  --ballkick-left logs/rsl_rl/mjlab_microduck_ball_kick_left/2026-11-25_20-56-00_ball_kick_left/2026-11-25_20-56-00_ball_kick_left.onnx \
  --scene ball

uv run python scripts/infer_onnx_viser.py \
  --sitstand ../microduck/src/agents/sitstand.onnx \
  --ballkick-left <训练目录>.onnx --scene ball

# 自恢复行走：只给这一个文件就会独占 locomotion 层（standup / sitstand / stand 全部不路由）
uv run python scripts/infer_onnx_viser.py --velstand ../microduck/src/agents/velstand.onnx
# 无头脚本化验证（不开浏览器，跑完退出；失败退出码为 1）
uv run python scripts/infer_onnx_viser.py --scene walk --headless \
  --walk ../microduck/src/agents/walk.onnx \
  --stand ../microduck/src/agents/stand.onnx
```


## 命令行选项

| 选项 | 说明 | 默认 |
|------|------|------|
| `--walk` / `--stand` / `--sitstand` / `--groundpick` / `--standup` | 各槽位 ONNX 路径 | 至少给一个 |
| `--velstand` / `--roulade` / `--ballkick` / `--ballkick-left` | 四个新槽位的 ONNX 路径| — |
| `--policy NAME=PATH` | 通用槽位加载，可重复 | — |
| `--walking` / `--standing` | 旧选项名，等价于 `--walk` / `--stand` | — |
| `--scene {auto,walk,posture,ball}` | 训练资产：`walk` = `robot_walk.xml`，`posture` = `robot_allcollisions.xml`，`ball` = 在此之上加 70 mm 踢球（`scene_ball.xml`）；`auto` 加载了任一踢球槽就选 `ball`，否则有姿态槽就选 `posture` | auto |
| `--pin {槽位名}` | 启动即锁定某个槽位（网页下拉可改，`0` 恢复自动路由） | 自动路由 |
| `--reset {stand,sit,tripped,face_down,face_up}` | 初始地面状态，对应训练 reset 分桶；`tripped` 是 standup 训练时的摔倒出生（见下文） | stand |
| `--switch-ramp` | 覆盖**所有**槽位交棒时长 [s]；不指定时连续策略用 1.5 s，episodic 手势进入和退出用 0 s | auto：连续策略 1.5，手势 0 |
| `--ramp-mode {blend,hold}` | 槽位交棒方式，见下文「策略交棒 ramp」 | blend |
| `--lin-vel-x` / `--lin-vel-y` / `--ang-vel-z` | 初始速度命令 (m/s, m/s, rad/s) | 0.0 |
| `--sit` | 初始 sitstand 坐下标志（1 = SIT） | False |
| `--kick-foot {right,left}` | 只决定**启动时**球摆在哪只脚前。两个踢球选项（`--ballkick` / `--ballkick-left`）各自带着自己的脚，每次请求 / `--pin` / 复位都会把道具搬回被选槽位那一侧并重摆球（镜像训练的 reset 事件），所以本选项**不可能**拿一个网络去踢另一只脚的球——要逐脚量门限请用 `probe_ballkick_trigger.py --kick-foot`（它连槽位、腿列、道具边一起选）| 已加载踢球槽的脚（都没加载则 right） |
| `--action-scale` | 覆盖各 ONNX 元数据里的动作缩放 | 用 ONNX 自带值 |
| `--switch-threshold` | walk / 静止槽切换的速度模长阈值 | 0.05 |
| `--debug` | 打印观测与动作向量 | False |
| `--headless` | 跑脚本化验证场景后退出（无浏览器、无实时） | False |
| `--host` / `--port` | Viser 监听地址 / 端口 | 0.0.0.0 / 8080 |
| `--no-bam` | 改用 XML 原生 position 执行器（**不是**训练时的执行器，仅用于 A/B 对比） | False |
| `--kp-fw` | BAM 固件位置增益 `kp_fw` | 125（训练值） |
| `--vin` | 电池电压 (V)，训练 DR 范围 7–8 V | 7.5（中值） |
| `--vin-drop-gain` | 负载相关压降增益，训练 DR 范围 0.0–0.2 | 0.1（中值） |
| `--current-limit` | 固件限流 (A)，`0` 关闭 | 1.75（训练值） |
| `--delay` | 执行器命令延迟，单位是**仿真步**：`--delay MIN MAX` 或 `--delay LAG`；`--delay 0` 关闭 | 3 6（训练值） |

## 键盘控制

按键在**终端窗口**里生效（浏览器会截获按键用于相机操作）。键位与真机部署端
`microduck/src/main.py` + `input/keyboard_input.py` 的绑定**一一对应**：

| 按键 | 动作 | 部署端 |
|------|------|--------|
| `↑` / `↓` | 前进 / 后退 vx，每次 ±0.1（**归一化** [-1,1]，经 `scale_velocity` 映射到物理上限 0.7 / 0.5 m/s） | 同左 |
| `←` / `→` | **原地转向** vtheta + / −（不是横移；静止 ±3.0、行进 ±1.5 rad/s） | 同左 |
| `x` | 速度命令清零 | `[x]` |
| `v` | RL **主开关**：开 / 关全部策略（对应部署端 toggle move `walk`） | `[v]` |
| `c` | 切换 sitstand 坐下 / 站立标志 | `[c]` |
| `p` / `u` | 触发一次啄食手势（groundpick）/ 起身尝试（standup） | `[p]` `[u]` |
| `k` | 触发一次**右脚**踢球（ballkick，需 `--ballkick`） | `[k]` |
| `l` | 触发一次**左脚**踢球（ballkick_left，需 `--ballkick-left`） | `[l]` |
| `o` | 触发一次翻滚（roulade）—— **部署端这个手势绑在 `r`**，本脚本的 `r` 是站立复位 | `[r]` |
| `1` / `2` / `3` | 头部情绪 yes / no / curious（head emotion keyframes） | `[1]` `[2]` `[3]` |
| `g` | 切换头部 idle 张望（head idle look-around） | `[g]` |
| `i` | 切换终端 IMU / 姿态显示 | `[i]` |
| `q` | 退出 | `[q]` / Ctrl+C |

两个踢球键都需要 `--scene ball`，并且每次请求都会把球重新摆到被请求那只脚的前面
（镜像训练的 reset 事件）。注意字母与上游 `microduck_rl/scripts/infer_policy.py`
**相反**（那边 `K` 是左脚、`L` 是右脚，槽名也叫 `kick_left` / `kick_right`）：本仓库的
`k` 是最早发布的右脚绑定（与真机 `microduck/src/main.py` 一致），`l` 是拆槽后新加的左脚。

**仅仿真可用**（真机没有对应按键，用于训练状态复现与路由诊断）：

| 按键 | 动作 |
|------|------|
| `R` / `T` | 站立复位 / 坐姿复位 |
| `Y` | **tripped 复位**（standup 训练时的摔倒出生：75–90° + tuck + 俯仰角速度） |
| `F` / `B` | 俯卧复位（无动量，计分：实测能起）/ 仰卧复位（无动量，**超范围**，仅诊断） |
| `0` | 恢复自动路由 |

说明：

- **命令是归一化的**：键盘 / 网页滑条编辑 `[-1, 1]` 的归一化命令，脚本用与真机
  相同的 `scale_velocity`（`input/input_source.py`）映射成网络读取的物理 twist；
  `_apply_vel_scale` 每次按键都会打印 `norm -> phys`。`--lin-vel-x` 等命令行选项
  仍按物理单位 (m/s, m/s, rad/s) 给定，内部反推成归一化命令。
- **横移 vy** 在部署键盘上不存在，只在网页滑条 / 手柄通道里可用。
- **数字键 `1`-`5` 不再锁定槽位**（那会与部署端头部情绪按键冲突）；锁定槽位请
  用网页 "Policy Routing" 下拉框，`0` 恢复自动路由。
- ⚠️ **`v` 关闭主开关会让鸭子摔倒**：本模拟器没有任何被动稳定性（BAM 执行器保持
  固定目标会持续倾倒），而真机关闭策略后舵机仍锁在 NEUTRAL_POSE。这是仿真与真机
  的已知差异，`v` 仅用于演示路由接管 / 交棒，不要长时间停留在关闭态。

`Ctrl+C` 也可停止。

## 三套训练资产（`--scene`）

任务分成三套资产训练，混用会导致物理与训练不一致：

- `scene_walk.xml` → `robot_walk.xml`：`Mjlab-Velocity-Microduck` / `Mjlab-Stand-Microduck`
  使用的资产。
- `scene.xml` → `robot_allcollisions.xml`：`sitstand` / `groundpick` / `standup` /
  `roulade` / `velstand` 使用的资产。坐姿、俯身、倒地、翻滚都要靠身体与地面的碰撞体
  支撑，`robot_walk.xml` 缺这些碰撞体会直接穿地；`velstand` 含摔倒起身，因此也属于
  这一套。
- `scene_ball.xml`：两只脚的踢球专用的 `robot_allcollisions.xml` + 一颗 70 mm / 15 g 球。
  反方向是可用的（球场景上跑姿态槽物理上完全一致，只多了一个没人碰的 geom），但
  没有球的场景里踢球槽无可踢之物，headless 直接 `SKIPPED`。

`--scene auto`（默认）优先给踢球槽选 `scene_ball.xml`，否则只要加载了姿态槽就选
`scene.xml`，并对另一个资产的槽位打印 WARNING；`--headless` 会把这些槽位的场景标记为
`SKIPPED`（不算失败）。想验证全部槽位就分两次跑：一次 `--scene walk`（walk/stand），
一次 `--scene posture`（sitstand/groundpick/standup/roulade/velstand）或 `--scene ball`
（再加两只脚的踢球），或者干脆一次只加载一套。

## 策略交棒 ramp（`blend` / `hold`）

真机 `PolicyMove.on_start` 在接管后用 `1.5 s` smoothstep 把所有关节插值到新策略的
HOME 位姿，期间**完全不推理**，结束后用实测关节角重建动作历史。这个模拟器里没有任何
姿态是"开环被动稳定"的（BAM 执行器保持固定目标会持续倾倒），所以照搬这段逻辑会在
ramp 之内摔倒——实测 `--ramp-mode hold` 时，请求手势后 1.0 s 交棒，t=2 s 倾角已达 57°，
最终 87° 倒地，手势集被倾角保护直接判定结束。

因此脚本对连续策略默认用 `blend`：网络从交棒第一帧起就在环，且保持**完整的反馈权限**，
只把"当前关节角 − 新策略想要的位置"这段偏置按同样的 smoothstep 淡出。交棒时长按槽位自动
选择，不再要求用户为每个手势单独加参数：

| 场景 | 默认 ramp | 含义 |
|------|------|------|
| locomotion / posture / recovery 之间 | 1.5 s | `blend`：网络全程在环，偏置淡出 |
| 进入或离开 episodic 手势 | 0 s | 冷交棒：直接切换到新策略目标并重建动作历史 |
| 显式 `--switch-ramp N` | N | 全局覆盖上面两档，用于复现部署 ramp 或做 A/B |
| `--ramp-mode hold` | 跟随时长 | 复现部署的盲插值（网络关闭），在本模拟器必然摔倒，仅用于对比 |

手势默认冷交棒不是"作弊"，而是与被测网络的出生语义对齐：训练 reset 与
`probe_ballkick_trigger.py` 都把动作历史清零，从 reset 位姿开始一整集。1.5 s 的偏置淡出
会消耗手势窗口，并在接管前把躯干推过倾角保护。实测 v2 两个踢球网络（sitstand 作为待机槽，
每次按键一个全新世界）：

| 交棒方式 | 右脚 ballkick | 左脚 ballkick_left |
|------|------|------|
| blend 1.5 s（显式覆盖） | 88–92° 倾倒，常伴 `aborted at tilt=…` | 10–12°，部分配对能踢 2.5–2.8 m |
| hold 1.5 s（显式覆盖） | 82.9°（与历史实测一致） | — |
| cold 0 s（**手势默认**） | **3.59 m / 4.1°** | **3.52 m / 10.0°** |

所以现在验证 `groundpick` / `roulade` / `ballkick` / `ballkick_left` 不需要再加
`--switch-ramp 0`：默认就是冷插入。只有想复现旧交棒故障或测量部署 ramp 时才显式传
`--switch-ramp 1.5`。

这项修复只消除交棒 ramp 本身。roulade 的站立出生必须由训练侧学会站直后再退出，
不能靠继续缩短 ramp 解决。2026-11-24 的 7500 轮实测暴露了两个奖励缺陷：115°–150°
的 landing smoothstep 在 116° 顶点只有 0.0024，而 upright 项在 90° 后被 `clamp(min=0)`
抹成了零梯度。训练配置已改为 105°–115°（116° 时 gate≈0.968），并保留
`cos(tilt)` 的负号以提供回弹梯度。

2026-11-25 的新 checkpoint 已确认加载了这套门限，也确实能稳定翻越约 116°，但单槽位
pinned 测试仍停在 `z≈0.072 m`；原版 `roulade.onnx` 放到 Tutorial 资产上也得到类似结果
（`max_tilt≈114.8°`、`z≈0.074 m`）。因此剩余问题不是 ONNX 输入或交棒，而是训练侧
“翻过去”与“落地站直”的目标失衡：TensorBoard 中 `roulade_progress` 继续上升，
`roulade_landing_composite`、`roulade_height_after_roll`、`roulade_landing_sharp` 却在
standing 出生比例提高后退化。下一次重训应先稳住落地课程，不要只继续加轮数。

## 执行器模型（BAM）与命令延迟

策略是在 `robot/microduck_constants.py` 的 `FrictionDRBamActuatorCfg`（**电压控制
BAM 执行器**）下训练的，而不是 XML 里的原生 `position` 执行器。脚本通过
`bam.mujoco.MujocoController` 在 CPU 上重建同一个执行器并每个仿真步驱动一次，
以此复现训练动力学。默认开启；`--no-bam` 回退到原生执行器，仅用于 A/B 对比。

BAM 路径复刻的内容（对应 `BamActuator.edit_spec` + `compute`）：

- BAM **M6 / XL330** 模型，`kp_fw=125`，`vin` 7–8 V 且带负载相关压降
  （`--vin-drop-gain`），固件限流 `1.75 A`。
- position 执行器 → 力矩 **motor**，`forcerange = ±vin_max·kt/R`（约 ±1.04 N·m）；
  关节 `damping` / `frictionloss` 清零（BAM 每步重写摩擦预算）；BAM 转子惯量作为
  `armature` 加到自由度上。

### 命令延迟的单位是仿真步，不是控制步

mjlab 在 decimation 循环里**每个仿真步**调用一次 `write_data_to_sim()`（内部
`apply_delay()`），执行器的 `DelayBuffer` 用 `update_period=0`，所以延迟是**每个仿真步
重新均匀采样**自 `[delay_min_lag, delay_max_lag]`。也就是说
`delay_min_lag`/`delay_max_lag` 是**仿真步**延迟（训练 `3–6`，在 `dt=5 ms` 下即
15–30 ms），不是控制步。按控制步缓存会把延迟放大 4 倍并使机器人倾倒。脚本每个仿真步
推进一次延迟缓冲区以保持一致。

### 实测对比（无头模式，部署 `walk.onnx`，vx=0.15 前进 8 s）

| 配置 | 前进距离 | 累计航向漂移 |
|---|---|---|
| **BAM + 仿真步延迟 [3,6]**（默认） | **0.864 m**（正常行走） | +52.6° |
| BAM + `--delay 0` | 0.089 m（几乎原地，步态被打断） | +0.7° |
| `--no-bam`（旧行为） | 0.111 m（绕圈） | +348.9° |

BAM 执行器和正确的仿真步延迟**两者都必需**：只保留一个时前进策略就退化。
原地转向 `ωz=±1.0 rad/s` 的旋转方向正确（+217° / −247°），`max_tilt < 7°`。
注意航向漂移现在是**解缠累积**值（超过 ±180° 不会翻转符号），所以长距离前进的
累计漂移会大于旧版报表里用环绕差算出的"平均漂移"。

## 无头验证模式（`--headless`）

```bash
# 单槽位 / 双槽位
uv run python scripts/infer_onnx_viser.py --sitstand xxx.onnx --groundpick yyy.onnx --headless
# 只看结论行
uv run python scripts/infer_onnx_viser.py --scene walk --headless \
  --walk ../microduck/src/agents/walk.onnx --stand ../microduck/src/agents/stand.onnx | grep "=>"
```

- 每个已加载槽位跑一组场景，复现该任务训练时的判据（`STAND_Z` / `SIT_Z` / 啄食
  目标嘴部高度 / 前进距离 / 转向方向 / 起身倾角）。新配方 groundpick 要求嘴尖进入
  地面目标 `z=0 m` 的 `±0.04 m` 容差带、`max_tilt < 80°` 且最终 `tilt < 25°`；
  旧的 0.095 m 目标和 55° 上限属于浅鞠躬配方，不再用于验收。roulade 的单槽位 pinned 判据同时要求
  `max_tilt > 90°`、最终 `tilt < 25°` 和 `z > 0.095 m`；只看倾角会把 `z≈0.072 m` 的低蹲姿
  误报为成功落地。加载多个槽位时再追加一组
  **routing** 场景验证路由本身（静止时选谁、速度请求抢占了谁、松杆后是否按迟滞
  交还、手势是否 latch 一整周期后再交还、倒地是否自动触发 recovery）。
- 每秒打印一行：`slot / z / tilt / grav_z / heading / mouth_z / [FROZEN]`；
  每个场景结束打印最终量与判据。最后一行给出未达预期的步骤数，退出码 `1`（有失败）
  或 `0`（全通过），可直接用于 CI。
- 跨训练资产的步骤标 `SKIPPED`，不计入失败。标 `advisory` 的步骤（standup 的仰卧放置
  `face_up`，以及 routing 里翻滚交棒后的“重新站直”末态）照常打印，但结论行显示
  `AS EXPECTED (out of scope)`，不计入失败（见「翻滚交棒：上游对比后取齐的三处修正」）。
- 判据不是断言而是**测量**：数字来自训练 cfg，回退会表现为测量值漂移。