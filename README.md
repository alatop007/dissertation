# Speech emotion recognition across four datasets (Compressed Version)

**Temitope Roland Alademehin** | MSc Artificial Intelligence | University of Hertfordshire | 2021

**Contents:** [Abstract](#abstract) | [Introduction](#introduction-and-objectives) | [Literature](#literature-review) | [Ethics](#ethics-and-data-use) | [Methodology](#methodology) | [Results](#results) | [Discussion](#discussion-and-limitations) | [Conclusion](#conclusion-and-future-work) | [References](#references) | [Appendix](#appendix-notebook-evidence)

## Abstract

This study used a one-dimensional convolutional neural network (CNN) to classify seven vocal expressions from 12,162 speech recordings. Each input contained 162 acoustic measurements averaged over time. Validation accuracy peaked at **62.54% at epoch 49** and finished at **62.27% at epoch 50**. Because the experiment split the data after augmentation, different versions of an utterance could appear on both sides. The result describes this sample, not performance on unfamiliar speakers.

## Introduction and objectives

The same words can sound happy or angry. A transcript loses changes in pitch, emphasis and vocal intensity that might distinguish the two. **Research question:** how accurately can a CNN identify the labelled expression in a short speech clip when it receives acoustic averages rather than the words or the sequence of sounds?

The opening notebook cell proposes pooling four collections to improve on published results. The practical objectives were to align their labels, extract comparable features, train a seven-class model and evaluate its learning curves. Establishing an improvement over earlier studies would also require comparable test conditions.

## Literature review

Schuller, Steidl and Batliner (2009) separated speakers across training and testing to make comparisons meaningful. Neumann and Vu (2017) found that recognition depended strongly on whether speech was scripted or improvised. A larger collection of acted clips therefore need not represent everyday conversation.

Parry et al. (2019) trained across collections and evaluated on an unseen one. That design tested transfer to a different recording environment. Here, all four collections entered one pool before the split. The distinction explains why the reported accuracies cannot be ranked directly.

## Ethics and data use

Voices can identify people. The audio is stored separately, and reuse must respect each collection's licence and consent conditions. The labels describe performed expressions, not private feelings. No subgroup evaluation establishes equal performance across speakers. These predictions should not be used to make decisions about individuals.

## Methodology

### Data and exploratory analysis

The source records list [RAVDESS](https://zenodo.org/records/1188976) (1,440 speech files), [CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D) (7,442 clips), [SAVEE](http://kahlan.eps.surrey.ac.uk/savee/) (480 utterances) and [TESS](https://borealisdata.ca/dataset.xhtml?persistentId=doi:10.5683/SP2/E8H2MF) (2,800 files). Their total matches the 12,162 recordings in cell 18. The Python code in cells 3 to 11 decodes labels from filenames or TESS folders, combines the tables in pandas and merges neutral with calm.

The August inventory explains the seven bars in cell 13. Anger, disgust, fear, happiness and sadness each had 1,923 recordings. Neutral/calm had 1,895. Surprise had only 652, or **5.36%** of the sample. The appendix explains why the later counts differ.

### Audio preparation and features

Cells 14 to 19 use librosa to take up to 2.5 seconds of audio starting 0.6 seconds into each recording. Augmentation gives each clip three versions with the same label: the original, one with added noise and one stretched in time and then shifted in pitch. This produces **36,486 feature rows**, not 36,486 independent recordings.

| Measurement | What it captures |
| --- | --- |
| Zero-crossing rate | How often the waveform changes sign. |
| Chroma | Pitch content, grouping notes an octave apart. |
| Mel-frequency cepstral coefficients (MFCCs) | The broad spectral shape that helps distinguish voice quality. |
| Root mean square (RMS) amplitude | Signal strength in a frame. |
| Mel spectrogram | Energy in frequency bands spaced to reflect human hearing. |

Cell 15 uses NumPy to average each measurement over time and join the results into 162 values per clip. Reversing the order of frame measurements leaves the averages unchanged. The model therefore loses the distinction between emphasis at the start and at the end of a phrase.

### Implementation and evaluation

Cells 20 to 23 use scikit-learn to encode each target as a 1 for the correct class and six zeros. A shuffled split (`random_state=0`) assigns 27,364 rows to training and 9,122 to validation without grouping by recording or speaker. Both sets use the training rows' means and standard deviations for scaling.

In cell 24, the first filters span five neighbouring **features**, not five moments of speech. Neighbouring mel bands have a natural order, but the boundary between two feature groups depends on how the code joined them. The choice of feature order therefore affects which patterns a filter can detect.

The Keras model has four convolutional layers with 256, 256, 128 and 64 filters. Max pooling keeps strong local responses and reduces 162 positions to 11. The resulting 704 values feed a 32-unit layer and seven softmax outputs. Dropout rates of 20% and 30% discourage reliance on individual units.

The network had 557,255 trainable parameters. Adam minimised categorical cross-entropy in batches of 64 for 50 epochs. The learning-rate schedule monitored training loss.

## Results

Selected epochs from 27 August 2021 follow. Both plots in cell 26 show training in blue and **validation** in orange. Although the legend says `test`, cell 25 passes `x_test` and `y_test` to validation after every epoch. There was no independent final test. The plots start at zero, so point 48 is epoch 49 in the log.

| Epoch | Training accuracy | Validation accuracy | Training loss | Validation loss |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 31.51% | 45.14% | 1.6458 | 1.4026 |
| 10 | 55.83% | 56.35% | 1.1071 | 1.1005 |
| 20 | 61.61% | 59.61% | 0.9623 | 1.0450 |
| 30 | 66.10% | 60.75% | 0.8645 | 1.0081 |
| 40 | 69.22% | 61.61% | 0.7798 | 1.0208 |
| 49 | 72.47% | 62.54% | 0.7009 | 1.0652 |
| 50 | 73.15% | 62.27% | 0.6869 | 1.0529 |

## Discussion and limitations

**Learning curves.** Validation accuracy gained 11.21 percentage points between epochs 1 and 10. From epoch 30 to 50, training accuracy rose by 7.05 points while validation accuracy rose by only 1.52. The final gap was **10.88 percentage points**. This pattern is consistent with overfitting.

**Accuracy versus loss.** Validation loss reached its minimum of **1.0081 at epoch 30**, nineteen epochs before accuracy peaked. Accuracy counts correct top choices. Cross-entropy also penalises low probability assigned to the true label. Reducing that probability from 20% to 1% makes an already wrong answer much more costly without changing its accuracy score.

**Class imbalance.** On the original distribution, missing every surprise recording but classifying all others correctly would still give 94.64% accuracy. This is an illustration, not a model result. No saved per-class predictions establish how often the CNN recognised surprise. CREMA-D lacks this label, so identifying the collection could itself help narrow the choices.

**Data leakage.** A noisy clip could enter validation while its original entered training. Given one validation row, both related versions must also land in validation to avoid overlap. Under a uniform random split, the probability of at least one related row in training is `1 - (9,121 / 36,485) * (9,120 / 36,484)`, or **93.75%**. This is a calculated risk, not a measured overlap count or an estimate of the accuracy inflation.

## Conclusion and future work

The CNN matched the assigned expression on about 62 of every 100 validation rows using acoustic averages alone. The study did not establish that pooling or augmentation improved accuracy, that the CNN outperformed earlier work, or that the result transfers to new voices.

A stronger experiment would separate speakers into training, validation and test groups **before** augmentation, then augment only the training clips. Compare the CNN with a simple classifier on the same split, with and without augmentation. Select an epoch using validation, then evaluate once on untouched speakers. Report recall for each emotion, their unweighted mean and a confusion matrix. Holding out an entire collection would test transfer across datasets.

## References

Schuller, B., Steidl, S. and Batliner, A. (2009). [The INTERSPEECH 2009 emotion challenge](https://www.isca-archive.org/interspeech_2009/schuller09_interspeech.html). *Interspeech 2009*, pp. 312 to 315.

Neumann, M. and Vu, N. T. (2017). [Attentive Convolutional Neural Network Based Speech Emotion Recognition: A Study on the Impact of Input Features, Signal Length, and Acted Speech](https://www.isca-archive.org/interspeech_2017/neumann17_interspeech.html). *Interspeech 2017*, pp. 1263 to 1267.

Parry, J., Palaz, D., Clarke, G., Lecomte, P., Mead, R., Berger, M. and Hofer, G. (2019). [Analysis of Deep Learning Architectures for Cross-Corpus Speech Emotion Recognition](https://www.isca-archive.org/interspeech_2019/parry19_interspeech.html). *Interspeech 2019*, pp. 1656 to 1660.

## Appendix: notebook evidence

Cell numbers include the opening note. The 1 August 2021 inventory in Git history (`e3c8e32`, `Untitled1.ipynb`, cell 5) supplies the class counts. The class plot, feature totals, model summary, training log and curves in cells 13, 17 to 19 and 24 to 26 of the surviving notebook date from 27 August.

Cells 10 and 12 were rerun on 7 September 2021. Their 12,186 entries include 14 `Unknown` labels and ten more angry entries than in August. Cell 16 records an `IsADirectoryError` on the TESS folder `YAF_sad`. Cell 23, saved after training, shows `(27364, 162, 1, 1)` instead of `(27364, 162, 1)`. These mixed outputs and the original Google Drive paths prevent a clean replay as written. No model was retrained for this summary.
