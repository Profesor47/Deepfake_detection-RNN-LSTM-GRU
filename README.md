<h1 align="center">Temporal Deepfake Detection with RNN, LSTM and GRU</h1>

<p align="center">
  <b>Frame embeddings from a fine-tuned EfficientNet-B0, read as sequences by recurrent networks with attention</b>
</p>

<p align="center">
  <img alt="TensorFlow" src="https://img.shields.io/badge/TensorFlow-2.19-FF6F00?logo=tensorflow&logoColor=white">
  <img alt="Keras" src="https://img.shields.io/badge/Keras-functional%20API-D00000?logo=keras&logoColor=white">
  <img alt="Dataset" src="https://img.shields.io/badge/data-FaceForensics%2B%2B-4b5563">
  <img alt="Best F1" src="https://img.shields.io/badge/best%20F1-0.954%20(GRU)-1baf7a">
  <img alt="Best AUC" src="https://img.shields.io/badge/best%20AUC-0.965%20(LSTM)-2a78d6">
  <img alt="Kaggle" src="https://img.shields.io/badge/run%20on-Kaggle%20GPU-20BEFF?logo=kaggle&logoColor=white">
</p>

---

A manipulated video often looks plausible in any single frame, but blending and re-rendering leave small inconsistencies from one frame to the next. This project tests whether recurrent models can use that temporal signal. Each video is cut into overlapping windows of ten frames; a fine-tuned EfficientNet-B0 turns every frame into a 1,280-dimensional embedding, and a recurrent layer with additive attention classifies the window as real or fake. Three recurrent cells are compared under identical conditions: SimpleRNN, LSTM and GRU.

The full pipeline, from data loading to the final comparison, is in [`deepfake_rnn_lstm_gru.ipynb`](deepfake_rnn_lstm_gru.ipynb).

## Results

Test split: 3,655 sequences from videos never seen during training.

| Model | Accuracy | Precision | Recall | F1 | AUC-ROC | Train time |
|---|---|---|---|---|---|---|
| SimpleRNN + Attention | 0.876 | 0.928 | 0.918 | 0.923 | 0.916 | 98 s |
| LSTM + Attention | 0.923 | **0.969** | 0.934 | 0.951 | **0.965** | 821 s |
| **GRU + Attention** | **0.925** | 0.960 | **0.947** | **0.954** | 0.963 | 702 s |

GRU and LSTM perform almost identically, and both are clearly ahead of SimpleRNN, which loses information over the ten-step window. The GRU reaches the best F1 while training about 15 % faster than the LSTM. Because fake sequences outnumber real ones by roughly four to one, the real class remains the harder one: its F1 is 0.81 for the LSTM, compared with 0.95 for the fake class.

<table>
<tr>
<td width="50%"><img src="assets/roc_curves.png" alt="ROC curves"><br><sub>ROC curves on the test split.</sub></td>
<td width="50%"><img src="assets/confusion_matrices.png" alt="Confusion matrices"><br><sub>Confusion matrices (rows: actual, columns: predicted).</sub></td>
</tr>
</table>

<p align="center"><img src="assets/training_curves.png" width="95%" alt="Training curves"></p>
<p align="center"><sub>Training and validation accuracy and loss for the three recurrent cells.</sub></p>

## Method

```mermaid
flowchart LR
    V[Video frames<br/>224x224] --> W[Sliding window<br/>10 frames, stride 5]
    W --> E[EfficientNet-B0<br/>fine-tuned, 1280-d]
    E --> N[Gaussian noise<br/>+ BatchNorm + Dropout]
    N --> R[SimpleRNN / LSTM / GRU<br/>128 units]
    R --> A[Additive attention<br/>over time steps]
    A --> H[Dense 128 → 32 → 1<br/>sigmoid]
```

1. **Data.** FaceForensics++ extracted frames: 191,550 images (159,601 fake, 31,949 real). Frames are grouped by video and ordered by frame number.
2. **Leak-free split.** Videos, not frames, are divided 80 / 10 / 10 into train, validation and test sets, so no video contributes to more than one split. This gives 29,701, 3,520 and 3,655 sequences.
3. **Frame encoder.** EfficientNet-B0 is first trained with a frozen backbone (3 warm-up epochs) and then fine-tuned (10 epochs). Its pooled output serves as the frame embedding. A frozen ResNet-50 is also used for a t-SNE comparison of the two feature spaces.
4. **Sequence model.** A custom Bahdanau-style attention layer weights the ten hidden states before the dense head. Heavy regularisation (Gaussian noise, dropout of 0.5 to 0.6, L2 of 1e-3 on recurrent and dense weights) is used because the embeddings are high-dimensional and the dataset is imbalanced.
5. **Training.** Adam, binary cross-entropy, up to 15 epochs with early stopping (patience 3) and learning-rate halving on plateau.

## Hyperparameter study

The best model (GRU + Attention) was retrained with different learning rates and sequence lengths. A learning rate of 1e-3 gave the highest F1 (0.949). Longer windows of 20 frames reduced accuracy, which suggests that the useful temporal cues are short-range. The sequence-length runs used only the first 2,000 training and 500 test sequences, so the perfect score for five-frame windows reflects that small subset and should not be read as a general result.

<p align="center"><img src="assets/hyperparameter_study.png" width="90%" alt="Hyperparameter study"></p>

## How to run

1. Open the notebook on Kaggle and attach the dataset `adham7elmy/faceforencispp-extracted-frames`.
2. Enable a GPU accelerator (the original run used two GPUs with TensorFlow 2.19).
3. Run all cells. The notebook prints every metric shown above and draws all figures.

To run locally, install `tensorflow`, `scikit-learn`, `pandas`, `matplotlib` and `seaborn`, and change `BASE_DIR` in the first cell to the folder that contains `real/` and `fake/`.

## Related projects

- [Deepfake_AE-GAN](https://github.com/Profesor47/Deepfake_AE-GAN): the generative side of the same case study, with an autoencoder and a DCGAN trained on CelebA.

---

<p align="center"><sub>P M Arjun Krishna · M.Tech Artificial Intelligence · Amrita Vishwa Vidyapeetham</sub></p>
