# Chapter 182 — 从图文清单读取真实照片

[Episode 16](README.md) · [数据加载器](../../../src/data/image_caption.jl) · [回归测试](../../../test/episodes/episode16_stable_diffusion/chapter182_image_caption/test_image_caption.jl) · [示例照片准备脚本](../../../examples/data/prepare_photo_captions.jl)

训练文本条件扩散模型时，RGB 图片会进入 VAE，描述会进入文本编码器。同一个批次位置的两个输入必须描述同一张图。这里用一份 UTF-8 JSONL 清单保存配对关系，每个非空行对应一个样本。

## 准备本地图片和清单

可以在仓库根目录运行下面的命令。准备脚本会下载四张公开照片，校验文件摘要，并把中文描述写入 `artifacts/photos/captions.jsonl`。已有对应文件时会核对摘要。

```bash
julia --project=. examples/data/prepare_photo_captions.jl
```

使用自己的图片时，按下列格式准备清单即可。照片可以存放在子目录中。每行的 `image` 与 `caption` 也可以分别写作 `file_name` 与 `text`。

```jsonl
{"image":"chelsea.png","caption":"绿眼睛的虎斑猫特写"}
{"image":"coffee.png","caption":"木桌上的红色咖啡杯"}
{"file_name":"rocket.jpg","text":"蓝色夜空下的白色火箭"}
{"file_name":"astronaut.png","text":"穿橙色宇航服的宇航员"}
```

路径默认相对于清单所在目录。若图片另存于其他位置，可在构造时传入 `root`。清单中只接受目录内的相对路径，拒绝绝对路径、含 `..` 的路径和指向目录外的符号链接。描述必须是非空白字符串。允许同一张图片配多条描述，每条占一行。训练和验证划分时应按图片分组，避免同图出现在两侧。

## 只解码当前批次

```julia
using LifeAI: ImageCaptionDataset, image_caption_batch, image_caption_indices
using Random: Xoshiro

data = ImageCaptionDataset("artifacts/photos/captions.jsonl"; image_size=(32, 32))
@assert length(data) == 4
batch = image_caption_batch(data, [3, 1])
@assert size(batch.images) == (32, 32, 3, 2)
@assert batch.captions == ["蓝色夜空下的白色火箭", "绿眼睛的虎斑猫特写"]
@assert batch.indices == [3, 1]
@assert all(x -> 0 <= x <= 1, batch.images)
```

构造数据集会读取清单、检查路径和文件是否存在，解码延后到取批时。文件内容损坏时，错误也会在访问该样本时出现。索引从 1 开始，单个整数仍保留批次维。省略索引会一次读入整个数据集，适合小规模核对。

图像保存为 CPU `Float32` 数组，轴顺序是高、宽、RGB 通道、批次。灰度值复制到三个通道。带透明度 α 的像素先按 `α × RGB + (1 − α) × 白色` 合成，再进行插值，避免透明区域的隐藏颜色污染边缘。输入支持 PNG、JPG 和 JPEG。当前项目锁定的 JpegTurbo 解码器会拒绝不超过 623 字节的 JPEG，极小图建议使用 PNG。

## 保持比例的中心裁剪

对于高宽为 `H × W` 的源图和 `h × w` 的目标图，取缩放比例 `s = min(H / h, W / w)`。输出第 `i` 行在源图上对应的行坐标为 `(H + 1) / 2 + (i − (h + 1) / 2) × s`，列坐标同理。两条轴共用同一缩放比例，越界坐标夹到最邻近的像素中心。对相邻四个像素做双线性插值，无需创建完整的中间缩放图。

例如，2×4 图片裁成 2×2 时会保留中间两列。若描述中的主体恰好在边缘，中心裁剪可能把它去掉。准备数据时应检查裁剪后的内容与描述是否仍相符。缩放不执行 EXIF 方向校正，有旋转标记的照片应先按预期朝向保存。

## 重放一轮训练的批次

```julia
rng = Xoshiro(182)
order = Int[]
for ids in image_caption_indices(rng, data; batch_size=3)
    minibatch = image_caption_batch(data, ids)
    @assert minibatch.captions == data.captions[ids]
    append!(order, minibatch.indices)
end
@assert sort(order) == collect(1:length(data))
```

每次调用 `image_caption_indices` 生成一轮顺序。继续使用同一个随机数发生器可得到后续轮次，重新用同一种子初始化可重放初始顺序。`shuffle=false` 保留清单顺序，不消耗随机数。默认保留最后一个不完整批次，设 `drop_last=true` 则丢弃该批次。只有一个样本的批次无法为 [CLIP 对比损失](../episode15_text_to_image/chapter179_clip.md)提供负样本，训练双塔时还应避免同一批次出现重复配对。

在四张示例照片上，使用种子 182 乱序后分两批读取，图片和描述分别与整批结果按原始行号取出的内容完全一致。离线测试另行覆盖透明像素、灰度、双线性插值、批次回放、无效清单和路径越界。
