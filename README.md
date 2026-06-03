# FAST-GOAL: Fast and Efficient Global-local Object Alignment Learning
Implement of paper: [FAST-GOAL: Fast and Efficient Global-local Object Alignment Learning](https://arxiv.org/abs/2605.26615)


## 🏋️ Weights

Download our fine-tuned weights from the links below:

* 🔍 ViT-Base16 Model: FAST-GOAL method fine-tuned with GLIT-100k
    * [Download link](https://drive.google.com/file/d/1l0MbYfka_qQmUFpylwnEA2hQQ9vYGarm/view?usp=drive_link)


<!-- ## 📊 Datasets

Please download the datasets from the links below:

* DOCCI Dataset
    * [Download link](https://google.github.io/docci/)

* DCI Dataset
    * [Download link](https://github.com/facebookresearch/DCI)

For our newly proposed evaluation protocols on DCI test set and ShareGPT4V test set, please refer to the JSON files available in the `datasets` folder of this repository.

## 🚀 Training

You can fine-tuning the CLIP with GOAL method in goal_loss_finetuning.py

You can adjust datasets, ouput path, ... in get_args_parser()

```bash
python goal_loss_finetuning.py
``` -->

<!-- ## 📈 Evaluatation

Use your fine-tunned weight

You can evaluate retreival score using retrival_goal.py

You can evaluate mAP score about global+local test set using mAP_goal_jointtset.py

```bash
python retrieval_goal.py --ckpt <path/to/your/weight>
```


```bash
python mAP_goal_jointtest.py --ckpt <path/to/your/weight>
```

## 👁️ Visualization

You can extract the attention map with you custum weight using visualization_attentionmap.py

![visualization attention map example](./images/image5.PNG)

```bash
python visualization_attentionmap.py --image_path <path/to/your/image> --output_path <path/to/your/output> --model L --ckpt <path/to/your/weight>
``` -->

## 📝 Citation

If you find this work useful in your research, please consider citing:

```bibtex
@inproceedings{Hyungyu_2026_TIP,
  author={Hyungyu Choi, Young Kyun Jang, Chanho Eom},
  title={FAST-GOAL: Fast and Efficient Global-local Object Alignment Learning},
  booktitle={IEEE Transactions on Image Processing (IEEE/TIP)},
  year={2026}
}

