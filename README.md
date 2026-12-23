# mis583-group02
nsysu-mis583 Final presentation

延伸自 GradMix 論文，探索將預測不確定性納入樣本配對策略，是否能改善Class-Incremental Learning中的災難性遺忘問題。

研究動機
在持續學習情境中，模型需要依序學習新類別，但學習新知識的過程可能使舊類別的辨識能力下降，形成災難性遺忘。當記憶緩衝區只能保留少量歷史樣本時，如何有效運用這些樣本便成為重要挑戰。

GradMix 透過梯度相容度選擇適合進行 Mixup 的樣本對，減少混合樣本對舊知識造成的干擾。然而，梯度相容度並未直接反映模型對樣本的預測不確定性。因此，本專案進一步探討：除了避免梯度衝突，能否利用不確定性，選出更具學習價值的混合樣本？

專案目的與方法
我們提出 Uncertainty-Aware GradMix（UA-GradMix），在原有 GradMix 的選對機制中，結合兩項評估訊號：

梯度相容度：評估混合樣本的更新方向是否與歷史知識相容。
預測不確定性：透過預測熵與 MC Dropout 等方式，探索樣本不確定性在配對選擇中的作用。
本專案希望藉由兩者的加權評分，在學習新類別與保留舊知識之間取得更好的平衡，並驗證加入不確定性是否確實帶來效益，而非預設其必然優於原始 GradMix。

實驗概述
專案以 Split-MNIST 與 Seq-CIFAR100 為評估情境，比較 Experience Replay（ER）、ER + GradMix 與 ER + UA-GradMix，並分析不確定性權重、梯度評分正規化及 Dropout 設定對分類準確率、遺忘程度與訓練成本的影響。

## Seq-CIFAR100 Experiments (v5)

- `cifar100_ua_gradmix.py`: Mammoth model implementation for `UaGradMix` (Deterministic Entropy, batch-wise Min-Max alignment, and 10-epoch Warm-up).
- `run_cifar100_v5.sh`: Shell script to reproduce ER baseline, Pure GradMix (v5), and UA-GradMix (v5) on `seq-cifar100` (seed 0, buffer size 500).

### Usage
```bash
git clone [https://github.com/aimagelab/mammoth.git](https://github.com/aimagelab/mammoth.git)
cp cifar100_ua_gradmix.py mammoth/models/ua_gradmix.py
cd mammoth
pip install -r requirements.txt open-clip-torch
bash ../run_cifar100_v5.sh
