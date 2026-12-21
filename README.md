# Speech Emotion Recognition

This project classifies six emotions (angry, disgust, fear, happy, neutral, and sad) from short clips of acted speech. Everything runs in Google Colab notebooks. Three smaller models are trained from scratch on log-Mel spectrograms (a CNN, a BiLSTM, and a Transformer), followed by a fine-tuned WavLM base+ model on raw waveforms to see how far transfer learning closes the gap.

All training and validation happen on CREMA-D using a speaker-independent split. To check how well the models generalize beyond a single recording setup, every model is also evaluated on RAVDESS, which is never seen during training.

## Data and preprocessing

| Dataset | Actors | Clips | How it is used |
|---|---:|---:|---|
| CREMA-D | 91 | 7,442 | Train, validation, and test |
| RAVDESS | 24 | 1,056 | Unseen test set only |

Before training, audio is resampled to 16 kHz mono, silence at the start and end is trimmed (`top_db=30`), and each clip is fixed to 3.5 seconds by center-cropping or zero-padding. The final models do not apply per-clip volume scaling so relative loudness differences stay intact. For the CNN, BiLSTM, and Transformer, clips are converted to 128×351 log-Mel spectrograms and each mel band is z-score normalized using statistics from the training set only. WavLM takes the raw waveforms directly.

Early exploration showed why splitting by speaker matters here. Using MFCC features, a clip's nearest neighbor is the same speaker 90% of the time and the same emotion only 35% of the time. A random clip split would mostly let models memorize voices instead of emotions, so the split is done strictly by speaker and stratified by gender and race: 65 speakers for training (5,329 clips), 13 for validation (1,065 clips), and 13 for testing (1,048 clips). Two other useful things came out of EDA: voice-only human listeners agreed with the intended CREMA-D label on only 41.6% of clips, and RAVDESS clips contain around 50% silence compared to about 6% in CREMA-D.

## Models

The three Keras models trained from scratch are fairly small and all use SpecAugment in their final configurations: the CNN has 4 convolutional blocks (391K parameters), the BiLSTM uses 2 bidirectional layers (659K parameters), and the Transformer has 4 blocks with 4 attention heads (592K parameters).

For transfer learning, the PyTorch notebook fine-tunes WavLM base+ (about 94.6M parameters) with the convolutional feature encoder frozen. Instead of only using the last layer, it learns a weighted sum across all 13 hidden layers, applies mean pooling over time, and passes that into a small MLP head. It trains for up to 10 epochs with early stopping on validation accuracy.

## Results

All values below are percentages. The CREMA-D test set contains 13 unseen speakers, and UAR stands for unweighted average recall. "Scaled" means spectrograms were built from peak-normalized clips; the other runs keep original clip loudness.

| Model | Val acc | Test acc | Test UAR | Test macro-F1 | RAVDESS acc | RAVDESS UAR |
|---|---:|---:|---:|---:|---:|---:|
| CNN (no aug, scaled) | 42.8 | 40.6 | 40.5 | 37.5 | 18.7 | 17.1 |
| CNN + SpecAug (scaled) | 47.4 | 50.5 | 50.6 | 50.0 | 24.2 | 23.8 |
| CNN + SpecAug | 45.9 | 49.6 | 49.7 | 49.8 | 31.2 | 33.9 |
| BiLSTM + SpecAug | 54.6 | 51.3 | 51.3 | 50.6 | 32.9 | 36.9 |
| Transformer + SpecAug | 51.5 | 52.5 | 52.3 | 51.9 | 32.7 | 34.1 |
| WavLM (transfer) | 71.7 | 73.9 | 74.1 | 73.4 | 59.6 | 61.3 |

On those same CREMA-D test clips, human listeners scored 48.2% (random guessing is 16.7%).

A few patterns stand out across these runs. Adding SpecAugment gave the CNN about a 9 point jump on the test set and improved RAVDESS too. Dropping per-clip volume scaling barely changed CREMA-D accuracy, but it lifted the CNN on RAVDESS from 24.2% to 31.2%. All three models trained from scratch top out around 50 to 52% on CREMA-D test and 31 to 33% on RAVDESS, whereas fine-tuned WavLM reaches 73.9% and 59.6%.

Looking at the representations with t-SNE on the test speakers makes the reason clear: in MFCC space, a clip's nearest neighbor is the same speaker 85% of the time and the same emotion 36% of the time, while in fine-tuned WavLM space that flips to 38% same speaker and 71% same emotion. WavLM also learned to put the most weight on the middle transformer layers (layers 7 and 8 sit around 0.11 each, compared to about 0.06 for the early layers).

Performance is balanced across gender for WavLM (73.3% female vs. 74.3% male on test, and 59.3% vs. 59.8% on RAVDESS). On clips where human listeners agreed with the dataset label, WavLM hits 84.0%, compared to 64.5% where listeners disagreed. Interestingly, on RAVDESS it scores higher on normal-intensity clips (63.5%) than strong-intensity ones (54.8%), which is the opposite of what the models trained from scratch do.

Breaking down CREMA-D test accuracy by emotion shows where humans and WavLM differ most:

| Emotion | Humans | WavLM |
|---|---:|---:|
| Angry | 68.2 | 87.2 |
| Disgust | 35.2 | 80.4 |
| Fear | 40.8 | 76.0 |
| Happy | 30.7 | 76.0 |
| Neutral | 97.4 | 83.0 |
| Sad | 24.0 | 41.9 |

Sad is consistently the hardest emotion for every model, while human listeners heavily default to neutral.

## Figures

All 21 plots saved during EDA, training, and evaluation are in [figures/](figures/). A few of the main ones are below.

Model comparison on the CREMA-D test set and RAVDESS:

![Model comparison](figures/eval_model_comparison.png)

Confusion matrices (top row is CREMA-D test, bottom row is RAVDESS):

![Confusion matrices](figures/eval_confusion_matrices.png)

t-SNE of the test clips using MFCC features (top) versus fine-tuned WavLM features (bottom):

![t-SNE MFCC vs WavLM](figures/eval_tsne_mfcc_vs_wavlm.png)

Humans versus models broken down by emotion:

![Humans vs models per emotion](figures/eval_humans_vs_models_per_emotion.png)

WavLM training curves and learned layer weights:

![WavLM training curves and layer weights](figures/wavlm_training_curves.png)

## Running the notebooks

The notebooks are meant to be run in order from `01` to `07` in Google Colab on a T4 GPU. Intermediate files (spectrograms, waveforms, checkpoints, and logs) are written to Google Drive under `MyDrive/SER_Project` and are not committed to this repository. The Python packages used are listed in [requirements.txt](requirements.txt).

| Notebook | What it does | Colab |
|---|---|---|
| [01_eda.ipynb](notebooks/01_eda.ipynb) | Data checks, EDA, preprocessing, and speaker split | [Open](https://colab.research.google.com/github/subhamaga04/Speech_Emotion_Recognition/blob/main/notebooks/01_eda.ipynb) |
| [02_cnn.ipynb](notebooks/02_cnn.ipynb) | CNN baseline, SpecAugment, and unscaled spectrogram runs | [Open](https://colab.research.google.com/github/subhamaga04/Speech_Emotion_Recognition/blob/main/notebooks/02_cnn.ipynb) |
| [03_bilstm.ipynb](notebooks/03_bilstm.ipynb) | BiLSTM with SpecAugment | [Open](https://colab.research.google.com/github/subhamaga04/Speech_Emotion_Recognition/blob/main/notebooks/03_bilstm.ipynb) |
| [04_transformer.ipynb](notebooks/04_transformer.ipynb) | Transformer from scratch with SpecAugment | [Open](https://colab.research.google.com/github/subhamaga04/Speech_Emotion_Recognition/blob/main/notebooks/04_transformer.ipynb) |
| [05_wavlm_transfer.ipynb](notebooks/05_wavlm_transfer.ipynb) | WavLM base+ fine-tuning on raw waveforms | [Open](https://colab.research.google.com/github/subhamaga04/Speech_Emotion_Recognition/blob/main/notebooks/05_wavlm_transfer.ipynb) |
| [06_evaluation.ipynb](notebooks/06_evaluation.ipynb) | Final metrics, confusion matrices, human comparison, and t-SNE | [Open](https://colab.research.google.com/github/subhamaga04/Speech_Emotion_Recognition/blob/main/notebooks/06_evaluation.ipynb) |
| [07_demo.ipynb](notebooks/07_demo.ipynb) | Gradio demo app for recording or uploading voice clips | [Open](https://colab.research.google.com/github/subhamaga04/Speech_Emotion_Recognition/blob/main/notebooks/07_demo.ipynb) |

The Gradio demo in [07_demo.ipynb](notebooks/07_demo.ipynb) lets you record or upload a clip and displays predicted emotion probabilities, with an option to match loudness to the training data. It works best on clearly acted speech; accuracy on everyday voices and different microphones will be lower than on the test sets.

## Limitations

The models only see acted speech and only cover six emotions. Each model was trained once without repeated seeds, so differences of around two points may just be noise. WavLM starts overfitting after roughly three epochs, and the CNN training histories were not logged during those runs. Also, the BiLSTM validation accuracy shows as 53.7% in `03_bilstm.ipynb` versus 54.6% in `06_evaluation.ipynb` because the evaluation notebook reloads the saved checkpoint.

## References

- Cao, H., Cooper, D. G., Keutmann, M. K., Gur, R. C., Nenkova, A., & Verma, R. (2014). CREMA-D: Crowd-sourced Emotional Multimodal Actors Dataset. IEEE Transactions on Affective Computing.
- Livingstone, S. R., & Russo, F. A. (2018). The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS). PLoS ONE.
- Chen, S., et al. (2022). WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing. IEEE Journal of Selected Topics in Signal Processing.
- Park, D. S., et al. (2019). SpecAugment: A Simple Data Augmentation Method for Automatic Speech Recognition. Interspeech.
