阶段 1: 明确数据协议

  1. 确认两个 LeRobotV3 数据集字段名：
      - 主数据集：timestamp、images、lowdim、action、episode metadata
      - FT 数据集：timestamp、ft_data 或具体 FT 字段名
  2. 确认两个数据集 episode 数量一致，episode 顺序一致。
  3. 确认 timestamp 是同一时间基准，单位是秒，保留 float64。
  4. 定义 FT 对齐策略：
      - 推荐：对每个 image timestamp t_img，取 (t_img -
        ft_window_sec, t_img]
      - 例如 ft_window_sec=0.05，ft_steps=10
  5. 定义 dataloader 输出 shape：
      - image: [B, To, C, H, W]
      - lowdim: [B, To, D_low]
      - FT: [B, To, K, D_ft]
      - FT mask: [B, To, K]
      - action: [B, horizon, D_action]

  阶段 2: Dataloader 接入 FT 数据集

  1. 给 HirolLeRobotV3Dataset 增加可选 FT 参数：
      - ft_dataset_path
      - ft_feature_fields
      - ft_timestamp_key
      - ft_obs_key
      - ft_window_sec
      - ft_steps
      - ft_time_offset_sec
  2. 初始化时加载第二个 LeRobotV3 FT dataset。
  3. 预加载 FT timestamps 和 FT data 到 numpy。
  4. 为 FT dataset 构建：
      - ft_episode_index
      - ft_episode_ends
      - ft_episode_ranges
  5. 检查 episode 数、timestamp 单调性、shape 是否匹配。
  6. 在 __getitem__ 中：
      - 用主数据集 obs_indices
      - 取每个 obs 的 t_img
      - 在同 episode FT timestamps 里 searchsorted
      - 取 FT window
      - pad/downsample/interpolate 到固定 K
      - 写入 obs_dict["ft_data"] 和 obs_dict["ft_mask"]

  阶段 3: Dataloader 验证

  1. 写一个 debug 脚本，打印单个 sample：
      - image timestamps
      - 每个 obs 对应的 FT timestamp range
      - FT window shape
      - FT mask 有效数量
  2. 检查没有跨 episode 对齐。
  3. 检查没有未来 FT：
      - max(ft_timestamps) <= t_img
  4. 检查 batch collate 后 shape 正确。
  5. 检查训练 yaml 只改配置即可打开/关闭 FT。

  阶段 4: shape_meta / config 设计

  1. 在 shape_meta.obs 增加：

  ft_data:
    type: ft
    shape: [10, 6]

  2. 不要把 FT 当普通 low_dim，否则会被老的 lowdim concat 流程吃掉。
  3. 增加 encoder 配置：
      - image encoder: DINOv3
      - FT encoder: LSTM
      - fusion: cross attention
  4. 保留一个无 FT 的 baseline config，方便 ablation。

  阶段 5: Model 侧 Encoder

  1. 新建 multimodal obs encoder，例如：
      - DinoFtCrossAttentionObsEncoder
  2. 输入：
      - image obs dict
      - ft_data
      - ft_mask
      - optional lowdim
  3. DINOv3 输出 image tokens：
      - 推荐 patch tokens，不只是 pooled feature
  4. FT LSTM 输出 FT tokens：
      - 输入 [B*To, K, D_ft]
      - 输出 [B*To, K, D_lstm]
  5. 投影到统一 embedding dim：
      - image tokens -> [B*To, N_img, D]
      - FT tokens -> [B*To, K, D]
  6. lowdim 可选投影成一个 state token：
      - [B*To, 1, D]

  阶段 6: Cross Attention Fusion

  1. 推荐先用 learned query cross attention：
      - query: [B*To, N_query, D]
      - key/value: concat(image_tokens, ft_tokens, state_token)
  2. 输出 pool 成每个 obs step 一个 feature：
      - [B*To, D_fused]
  3. 返回给 DP policy：
      - policy 内部 reshape 成 [B, To * D_fused]
  4. 支持 ft_mask，避免 padding FT token 被 attention 使用。

  阶段 7: 接入 DP Policy

  1. 让现有 DiffusionUnetImagePolicy 能使用新的 obs encoder。
  2. 保持 DP 训练目标不变：
      - obs condition: image + FT + lowdim fused feature
      - action trajectory: [B, horizon, D_action]
  3. 检查 obs_encoder.output_shape() 正确。
  4. 检查 normalizer 支持：
      - image normalizer
      - lowdim normalizer
      - FT normalizer

  阶段 8: 测试与实验

  1. 单元测试 dataloader 对齐。
  2. 单 batch forward test。
  3. 小 batch 训练 10 step，确认 loss 正常下降且无 shape error。
  4. 对比实验：
      - img + lowdim baseline
      - img + lowdim + FT without cross attention
      - img + lowdim + FT-LSTM + cross attention
  5. 记录关键超参：
      - ft_window_sec
      - ft_steps
      - DINOv3 freeze/unfreeze
      - attention dim/head 数
      - LSTM hidden dim/layers

  建议第一个 commit 只做 dataloader FT 对齐 + debug 验证，不要同时碰
  model。这个阶段稳定后，再进入 FT-LSTM 和 cross attention。

  已完成：

  1. Dataloader 接入 FT 数据集
      - 文件：diffusion_policy/dataset/hirol_lerobot_v3_dataset.py
      - 支持第二个 LeRobotV3 FT dataset。
      - FT 字段默认：

        ft_feature_fields:
          - observation.ft
        ft_timestamp_key: timestamp
      - 按主数据集 obs image timestamp 对齐 FT：

        FT window = (t_img - ft_window_sec, t_img]
      - timestamp 使用 float64，没有转 int。
      - 输出：

        obs["ft_data"]  # [To, K, 6]
        obs["ft_mask"]  # [To, K]
  2. FT shape_meta / task config
      - 新增：diffusion_policy/config/lerobot_v3/task_lerobot_v3/
        pick_n_place_ft/hirol_fr3_pnp_cam_state_ft_to_ee_unet.yaml
      - 加了：

        ft_data:
          shape: [10, 6]
          type: ft
  3. FT train config 初版
      - 新增：diffusion_policy/config/lerobot_v3/train_lerobot_v3/
        pick_n_place_ft/cam_state_ft_ee2ee_dino_lstm_xattn.yaml
      - 包含：

        dataset_path: ???
        ft_dataset_path: ???
        ft_window_sec: 0.05
        ft_steps: 10
      - encoder target 已预留为：

        DinoFtCrossAttentionObsEncoder
  4. 基础验证
      - hirol_lerobot_v3_dataset.py 语法检查通过。
      - git diff --check 通过。
      - YAML parse 没跑，因为当前环境没有 yaml 包。

  还要完成：

  1. 实现 multimodal encoder
      - 新文件建议：

        diffusion_policy/model/vision/
  dino_ft_cross_attention_obs_encoder.py
      - 功能：

        image -> DINOv3 tokens
        ft_data -> LSTM tokens
        lowdim -> state token
        tokens -> cross attention
        return [B*To, D_fused]
  2. 调整 DINOv3 wrapper
      - 当前 DINOv3 wrapper 偏 pooled output。
      - cross attention 最好需要 patch tokens，所以要支持：

        return_patch_tokens=True
  3. 确认 policy 是否无需改动
      - 目标是保持 DiffusionUnetImagePolicy 不改。
      - 新 encoder 继续实现：

        forward(obs_dict) -> [B*To, D]
        output_shape() -> (D,)
  4. 真实数据验证 dataloader
      - 用真实 dataset_path 和 ft_dataset_path 跑一个 sample。
      - 检查：

        obs["ft_data"].shape == [To, 10, 6]
        obs["ft_mask"].shape == [To, 10]
        max(valid_ft_timestamp) <= image_timestamp
      - 确认没有跨 episode 对齐。
  5. 训练前 smoke test
      - 实例化新 config。
      - 跑一个 batch forward。
      - 跑 5-10 step training，确认 loss、shape、显存都正常。

  当前状态一句话：dataloader + config 骨架已完成；还缺核心 multimodal
  encoder 和真实数据/训练验证。

  To Do

  1. 提交当前代码变更。
  2. 用真实主数据集和 FT 数据集验证 dataloader 输出。
  3. 检查 FT 对齐是否满足：

     同 episode
     ft_timestamp <= image_timestamp
     shape = [To, 10, 6]
     mask = [To, 10]
  4. 确认训练环境能加载 DINOv3：

     transformers
     facebook/dinov3-vitb16-pretrain-lvd1689m
  5. 跑 multimodal encoder 单 batch forward。
  6. 跑完整 policy compute_loss(batch)。
  7. 小规模训练 5-10 step，检查 loss、显存、参数是否可训练。
  8. 根据结果调：

     ft_window_sec
     ft_steps
     embed_dim
     image_freeze
     batch_size
  9. 补一个 FT 对齐 debug 脚本，方便长期检查数据质量。


  6.13：
  ## 已完成

  1. FT 数据协议
      - IMG：30 Hz
      - FT：120 Hz
      - 同一重建时间轴
      - 对齐窗口：[t_img - 1/30, t_img)
      - 每张图对应 4 个 FT 点，间隔 1/120s
  2. FT 数据集修复
      - 已生成 wrench_bg_lerobotv3_zml_ft_120hz
      - timestamp、info.json、全局/episode stats 已更新
      - 全部 21 个 episode 已验证
  3. Dataloader FT 接入
      - 第二个 FT LeRobot v3 dataset
      - episode 内对齐
      - float64 timestamp
      - 半开窗口
      - float32 timestamp 边界容差
      - 线性插值、补零及 ft_mask
      - 输出 [To,K,6] 与 [To,K]
  4. Dataloader debug
      - debug 脚本已完成
      - 首帧无历史 FT 标记为 PAD
      - 其余 5843 个图像时刻均得到 4 条 FT：

     raw_count_distribution {0: 21, 4: 5843}
      - 真实抽样结果：raw_count=4、mask=4/4
      - alignment_check: ok
  5. 模型代码骨架
      - DinoFtCrossAttentionObsEncoder 已实现
      - DINO patch tokens
      - FT LSTM tokens
      - learned-query cross attention
      - camera embedding
      - ft_mask
      - output_shape()
  6. Policy 接口
      - 现有 DiffusionUnetImagePolicy 的 flatten/reshape 接口与 encoder 形式兼容
      - FT 和 mask 已有 identity normalizer
  7. 正式训练配置与真实 schema
      - ft_data.shape 已改为 [4,6]
      - ft_window_sec 已改为 0.0333333333
      - 已填写真实 IMG/FT dataset path
      - wrist/side_1/side_2 已映射到三路模型图像输入
      - 4×4 EE pose 已转为 position + quaternion_xyzw，并按 episode 保持四元数符号连续
      - state 已生成为 position(3) + quaternion(4) + joint(7) + gripper(1) = 15D
      - action 已生成为 position(3) + quaternion(4) + gripper(1) = 8D
      - 本地 parquet fallback 已支持通过 PyAV 解码 LeRobot v3 视频
  8. 真实 batch collate
      - 正式 schema 的 dataset[index] 已验证
      - DataLoader(batch_size=2) 已验证
      - image: [B,2,3,224,224]
      - state_ee: [B,2,15]
      - ft_data: [B,2,4,6]
      - ft_mask: [B,2,4]
      - action: [B,16,8]

  ## 部分完成或存在问题

  ### 1. Encoder 只完成代码，尚未运行

  当前容器：

  transformers_installed=False

  所以还没有：

  - 加载 DINOv3
  - encoder forward
  - policy compute_loss
  - 训练 smoke test

  ### 2. Lowdim 融合与原计划略有不同

  当前 lowdim 是 cross attention 后直接 concat，不是作为 state token 加入 key/value。这不阻塞首次实验，但需要在文档中准确描述。

  ## 接下来 TODO

  按优先级执行：

  1. 安装并验证 DINOv3
      - 安装 transformers
      - 确认模型名称/权重可加载
      - 确认离线训练环境的权重缓存
  2. 运行 encoder 单 batch forward
  3. 运行完整 policy compute_loss(batch)
  4. 小规模训练 5–10 step
      - 检查 loss、梯度、显存和可训练参数
  5. 真实机器人推理端接入 FT
      - FT collector
      - 同样的 [t_img-1/30,t_img) 对齐
      - 输出 ft_data、ft_mask
  6. 实验与 ablation
      - image + state
      - image + state + FT，无 cross attention
      - image + state + FT-LSTM + cross attention

  当前准确状态是：FT 数据修复、dataloader 对齐、正式 schema/config、真实单样本和 batch collate 验证已完成；下一阶段是模型 forward 和训练 smoke test。


diffusion_policy/model/vision/dino_ft_cross_attention_obs_encoder.py：
代码层面已经接入了：

  三路图像
    → DINOv3 patch tokens
    → image_proj
    → camera embedding
                           ┐
  FT [4,6] → LSTM → ft_proj ├→ 拼接 tokens → learned-query cross-attention
                           ┘
  state_ee → MLP → 最后 concat

  但存在几个重要问题。

  ### 1. FT mask 没有进入 LSTM

  在 diffusion_policy/model/vision/dino_ft_cross_attention_obs_encoder.py:218：

  ft_tokens, _ = self.ft_lstm(ft)

  LSTM 会处理全部 4 个位置，包括 padding。ft_mask 只在后面的 attention 中屏蔽对应 token，没有阻止无效 FT 影响后续有效 token 的 LSTM hidden
  state。

  Mock 测试中，修改已经被 mask 的 FT 输入，最终输出仍发生变化：

  masked_ft_changes_output_max_abs = 0.000518

  这是目前最明确的实现问题。应让 LSTM 只处理有效 FT 序列，或者逐步根据 mask 更新 hidden state。

  ### 2. 当前不是真正的 image-to-FT cross-attention

  当前实现是：

  tokens = torch.cat([image_tokens, ft_tokens], dim=1)

  attn_out = self.cross_attn(
      query=learned_query,
      key=tokens,
      value=tokens,
  )

  见 diffusion_policy/model/vision/dino_ft_cross_attention_obs_encoder.py:251。

  因此它实际是：

  > learned query 对 image + FT tokens 做 attention pooling。

  它不是：

  image token 作为 Query，FT token 作为 Key/Value

  也不是双向 image↔FT cross-attention。当前命名可以使用 cross-attention，但要明确它是“learned-query multimodal pooling”。

  ### 3. DINOv3 代码已接入，但尚未实际加载

  代码确实调用：

  AutoModel.from_pretrained(image_model_name)

  见 diffusion_policy/model/vision/dino_ft_cross_attention_obs_encoder.py:109，配置也指定了：

  image_model_name: facebook/dinov3-vitb16-pretrain-lvd1689m

  当前容器没有 transformers，权重也未放入，所以只能说：

  - 代码接口已接入 DINOv3
  - 尚未完成真实 DINOv3 forward 验证

  ### 4. DINO token 截取可能包含 register tokens

  当前只移除第一个 token：

  tokens = outputs.last_hidden_state
  tokens = tokens[:, 1:, :]

  见 diffusion_policy/model/vision/dino_ft_cross_attention_obs_encoder.py:209。

  如果目标 DINOv3 带 register tokens，那么这里得到的不全是 patch tokens，而是：

  register tokens + patch tokens

  加载模型配置后应读取 num_register_tokens，明确保留还是删除。

  ### 5. FT 没有专门的 modality embedding

  当前 embedding 包括：

  - 图像：image_proj + camera_embedding
  - FT：LSTM + ft_proj
  - 融合：learned query
  - state：MLP 后 concat

  FT 没有显式的 ft_type_embedding。LSTM 已经编码时间顺序，所以不一定需要 temporal embedding，但建议加入 FT modality embedding，让 attention 明
  确区分图像 token 和 FT token。

  ### 6. State 没有参加 attention

  state_ee 在 attention 完成后才拼接：

  fused = torch.cat([fused, lowdim_feature], dim=-1)

  见 diffusion_policy/model/vision/dino_ft_cross_attention_obs_encoder.py:279。

  所以当前是：

  image + FT attention fusion
  结果 + state

  不是 image + FT + state 三模态 attention。

  ### 总结

  当前最需要修复的是 FT mask 没有作用到 LSTM 内部。其次需要决定你想要的是现在这种 learned-query pooling，还是严格的 image Query → FT Key/Value
  跨模态 attention。

  python train.py \
    --config-dir=diffusion_policy/config/lerobot_v3/train_lerobot_v3/pick_n_place_ft \
    --config-name=cam_state_ft_ee2ee_dino_lstm_xattn_transformer.yaml

  2026-06-24 resume verification:

  - `git diff --check` passed.
  - Python syntax compile passed for touched Python files.
  - Docker direct focused tests passed for:
    - `tests/test_hirol_lerobot_v3_dataset.py`
    - `tests/test_dino_ft_cross_attention_obs_encoder.py`
  - OmegaConf YAML load passed for the FT task/train configs.
