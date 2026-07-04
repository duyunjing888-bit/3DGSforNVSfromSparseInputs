# AltSplat:面向稀疏输入的三维高斯溅射新视图合成方法

> 官方代码库 | 计算机应用研究

![Pipeline](https://github.com/duyunjing888-bit/3DGSforNVSfromSparseInputs/raw/master/assets/pipline.png)

## 环境配置

将本代码仓库克隆到本地后，使用 Conda 包管理工具按以下指令创建环境：

```bash
conda env create --file environment.yml
conda activate GSProject
```
如果您的环境中没有colmap请额外安装
```bash
conda install colmap=3.9.1
```
## 数据集准备与启动训练
本文选取LLFF和Mip-NeRF360数据集作为训练/测试集。实验采用社区标准的训练/测试集划分方法，即每八张图像中选取一张作为测试视图，其余图像均匀地抽取稀疏视图用于训练。<br>

步骤1<br>

如何获取EAP-GS精细点云请参考[EAP-GS](https://github.com/Osierddr/EAP-GS)(注意我们将run_colmap.py重命名为了colmap_sparse.py)<br>

步骤2<br>

运行colmap_dense.py获取colmap稠密点云
```bash
python colmap_dense.py
```
步骤3<br>

运行hb.py将EAP-GS精细点云与colmap稠密点云合并
```bash
python hb.py
```
 步骤4<br>
 
运行bootscript.sh启动训练
```bash
bash bootscript.sh fern
```
请注意以上需要运行的文件，您可以手动在文件内部修改要训练场景的相对路径<br>

训练完成后，模型的各项评价指标与点云文件位于数据集各个场景的output目录下
## 致谢
我们的代码建立在以下作品的基础上，我们衷心感谢团队的宝贵贡献！
- [3DGS](https://github.com/graphdeco-inria/gaussian-splatting)
- [EAP-GS](https://github.com/Osierddr/EAP-GS)
- [FSGS](https://github.com/VITA-Group/FSGS)
