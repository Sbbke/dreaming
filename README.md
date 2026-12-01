# Approach Overview

Starting with an intentionally overfitted CNN specialized in animal classification, fine-tune the model using previously unseen animal classes to investigate whether it can learn new classes while retaining its original classification capabilities.

For example, the baseline model is trained to recognize dogs but has never encountered wolves. Since dogs and wolves share visual characteristics, the overfitted model may initially classify wolf images as dogs. After fine-tuning with a small number of wolf images, the model may learn to recognize wolves while retaining an acceptable level of dog classification accuracy.

However, introducing a new class may also change the model's existing classification boundaries. The model could begin classifying previously recognized dog images as wolves, or assign other unseen animal images to the newly introduced class.

To investigate these effects, three fine-tuning configurations are evaluated:

- **Experiment A:** Introduce deer as a new class.
- **Experiment B:** Introduce wolf as a new class.
- **Experiment C:** Introduce deer and wolf simultaneously as two new classes.

The experiment investigates the following questions:

- Can the model learn to recognize previously unseen animal classes through few-shot fine-tuning?
- Does introducing a new class deteriorate the model's original classification capabilities?
- Does the model become better at distinguishing visually similar animals, particularly dogs and wolves?
- Does introducing multiple new classes simultaneously produce different interference patterns from introducing them independently?
- Does the model's behavior change when encountering other unseen animal classes?
- Does fine-tuning affect the model's prediction confidence on non-animal inputs?
- Does increasing the number of few-shot examples or fine-tuning epochs amplify interference with the original classification boundaries?

# Overview

Start with CIFAR-10 and train a baseline CNN using four animal classes: bird, cat, dog, and frog.

The baseline model is intentionally overfitted to these four classes. Deer and wolf are held out as unseen classes and introduced later through independent fine-tuning experiments.

The original CIFAR-10 test set is kept separate from the fine-tuning training data.

The baseline classifier initially has four outputs. During fine-tuning, its classification head is expanded to accommodate the newly introduced classes.

Three configurations are evaluated:

| Experiment | Description | Number of outputs |
|---|---|---:|
| A | Fine-tune with deer | 5 |
| B | Fine-tune with wolf | 5 |
| C | Fine-tune with deer and wolf simultaneously | 6 |

Each configuration starts from the same baseline checkpoint. This ensures that differences in the resulting models are attributable to the fine-tuning configuration rather than differences in baseline initialization.

Two independent experiments investigate the effect of training duration:

- **Experiment 1 (E=20):** Fine-tuning for 20 epochs.
- **Experiment 2 (E=40):** Fine-tuning for 40 epochs.

For each experiment, the number of few-shot examples is varied:

\[
k \in \{10,20,40\}
\]

For Experiments A and B, \(k\) represents the number of examples from the single introduced class.

For Experiment C, \(k\) represents the number of examples **per new class**. Therefore, the total number of fine-tuning examples is \(2k\).

# Dataset

This experiment uses two unseen animal classes:

1. **Deer:** Held out from the original CIFAR-10 training classes.
2. **Wolf:** Obtained from an external Kaggle animal image dataset. Wolves are particularly interesting because of their visual similarity to dogs, which are already included in the baseline training data.

An additional external dog dataset is used as a control to investigate whether the effects observed on CIFAR-10 dog images generalize to images from another source.

Horse is also held out from baseline training and fine-tuning. It is used as an additional unseen animal probe to investigate whether introducing deer or wolf changes predictions for other animal categories.

Finally, a non-animal dataset is used to evaluate prediction confidence on inputs outside the intended animal categories.

## Dataset Splits

| Dataset | Source | Few-shot pool | Test set | Purpose |
|---|---|---:|---:|---|
| Deer | CIFAR-10 | 250 | 1,000 | New-class training and evaluation |
| Wolf (E=20) | Kaggle | 30 | 30 | New-class training and evaluation |
| Wolf (E=40) | Kaggle | 48 | 12 | New-class training and evaluation |
| Kaggle dog | Kaggle | — | 60 | External dog control |
| Horse | CIFAR-10 | — | 1,000 | Unseen animal probe |
| Non-animal | CIFAR-10 | — | 4,000 | Non-animal probe |

The deer dataset uses 250 images for few-shot training and 1,000 images for testing. The external Kaggle dog dataset contains 60 images and is not used for fine-tuning.

**Dataset limitation:** The wolf dataset split differs between the two experiments. E=20 is described as using a 50/50 split, whereas E=40 uses an 80/20 split. Consequently, wolf results should be interpreted with this difference in mind.

**Reproducibility note:** The E=20 results include \(k=40\) wolf fine-tuning, although the dataset description specifies a wolf training pool of only 30 images. These two details are inconsistent. The E=20 wolf pool size should be verified against the actual run configuration before treating the dataset split as final.

## Dataset Separation

The few-shot training samples are selected from their respective training pools and kept disjoint from all evaluation and control sets.

The following datasets are not used for fine-tuning:

- Original CIFAR-10 known-class test set.
- Deer test set.
- Wolf test set.
- External Kaggle dog control set.
- Horse probe set.
- Non-animal probe set.

This separation prevents direct exposure to evaluation images during fine-tuning.

# Experiment Configuration

## Baseline Classifier

The baseline CNN is trained using four CIFAR-10 animal classes.

| Class | CIFAR-10 label | Baseline output |
|---|---:|---:|
| Bird | 2 | 0 |
| Cat | 3 | 1 |
| Dog | 5 | 2 |
| Frog | 6 | 3 |

The baseline classifier therefore has four outputs.

The baseline performance is:

| Class | Accuracy |
|---|---:|
| Bird | 0.554 |
| Cat | 0.440 |
| Dog | 0.496 |
| Frog | 0.723 |
| **Mean accuracy** | **0.553** |
| Kaggle dog | 0.417 |

The model is intentionally overfitted to the four known classes. This provides a starting point for investigating how subsequent fine-tuning changes its existing classification behavior.

## Classifier Expansion

During fine-tuning, the classifier head is expanded according to the configuration.

| Experiment | Original classes | New classes | Total outputs |
|---|---|---|---:|
| A | Bird, cat, dog, frog | Deer | 5 |
| B | Bird, cat, dog, frog | Wolf | 5 |
| C | Bird, cat, dog, frog | Deer, wolf | 6 |

The original four output weights are retained when expanding the classifier head. Additional outputs are initialized for the newly introduced classes.

For Experiment C, two additional outputs are initialized, one for deer and one for wolf.

All three configurations start from the same baseline checkpoint.

## Fine-Tuning Settings

Both experiments use the same fine-tuning configurations, except for the number of epochs and the wolf dataset split.

| Parameter | E=20 | E=40 |
|---|---:|---:|
| Fine-tuning epochs | 20 | 40 |
| Few-shot samples per new class (\(k\)) | 10, 20, 40 | 10, 20, 40 |
| Random seeds | 0, 1, 2 | 0, 1, 2 |
| Deer training pool | 250 | 250 |
| Wolf training pool | 30* | 48 |
| Wolf test set | 30* | 12 |
| Original-class replay | 0 | 0 |

\*The E=20 wolf pool and test-set sizes require verification because the reported \(k=40\) wolf results cannot be produced from a pool of only 30 images.

For each configuration, three independent runs are performed using seeds 0, 1, and 2. The reported results are averaged across these runs.

No original-class replay samples are included during fine-tuning. Consequently, the model must adapt to the newly introduced classes without explicitly rehearsing its original training examples.

## Fine-Tuning Sample Budget

An important difference between the configurations is the total number of fine-tuning images.

| \(k\) per class | Experiment A | Experiment B | Experiment C |
|---:|---:|---:|---:|
| 10 | 10 images | 10 images | 20 images |
| 20 | 20 images | 20 images | 40 images |
| 40 | 40 images | 40 images | 80 images |

Experiment C uses twice as many training examples as A or B at the same \(k\).

Therefore, comparisons between C and the single-class experiments do not isolate the effect of introducing multiple classes. They also reflect a larger total fine-tuning sample budget.

This distinction is important when interpreting the results.

# Evaluation Metrics

The evaluation focuses on both classification performance and changes in prediction behavior.

## Classification Accuracy

Accuracy is measured independently for each original and newly introduced class.

The following metrics are recorded:

- **Known-class accuracy:** Accuracy on bird, cat, dog, and frog using the complete expanded classifier.
- **New-class accuracy:** Accuracy on deer and/or wolf test images.
- **External dog accuracy:** Accuracy on the Kaggle dog control set.
- **Horse prediction distribution:** The proportion of horse images assigned to each classifier output.

For the original classes, the evaluation uses all classifier outputs. An image is considered correctly classified only if its original class remains the highest-probability prediction after the new outputs have been introduced.

## Prediction Confidence

The model's confidence is evaluated using the mean maximum predicted probability.

For an input image \(x\), let the classifier output be:

\[
p(y\mid x)=[p_1,p_2,\ldots,p_C].
\]

The maximum predicted probability is:

\[
\operatorname{Conf}(x)=\max_c p(y=c\mid x).
\]

The mean confidence over a dataset is:

\[
\operatorname{MeanConf}
=
\frac{1}{N}
\sum_{i=1}^{N}
\max_c p(y=c\mid x_i).
\]

The mean probability assigned to the correct class is also recorded.

This helps distinguish high prediction confidence from confidence assigned to the correct prediction.

## Prediction Distribution

For the horse and dog control datasets, the proportion of images predicted as each class is recorded.

This provides additional information beyond accuracy.

For example, after wolf fine-tuning, an increase in the proportion of dog images classified as wolf indicates that the new wolf output is taking over part of the original dog prediction region.

Similarly, if horse images are increasingly classified as deer or wolf, it suggests that the newly introduced class has acquired a prediction region that extends beyond the examples used during fine-tuning.

## Masked Known-Class Accuracy

The experiment also records `known_mean_acc_masked`.

This metric evaluates original-class predictions while excluding the newly introduced output or outputs from the prediction competition.

It is useful for distinguishing two possible sources of degradation:

1. Changes to the relative classification behavior among the original outputs.
2. Competition between the original outputs and the newly introduced outputs.

It should not be interpreted as ordinary expanded-classifier accuracy. The ordinary top-1 accuracy remains the primary measure of whether the model can still correctly classify the original classes.

# Results

All results below are averaged across three random seeds.

The baseline mean accuracy across the four original classes is 0.553.

# Experiment 1: E=20

## New-Class Learning

The following table summarizes the accuracy of the newly introduced classes.

| Few-shot samples per class (\(k\)) | Deer (A) | Wolf (B) | Deer (C) | Wolf (C) |
|---:|---:|---:|---:|---:|
| 10 | 0.298 | 0.389 | 0.209 | 0.222 |
| 20 | 0.547 | 0.639 | 0.350 | 0.444 |
| 40 | 0.768 | 0.750 | 0.517 | 0.639 |

Increasing the number of few-shot examples improves new-class recognition in all three configurations.

For independent deer fine-tuning, accuracy increases from 29.8% at \(k=10\) to 76.8% at \(k=40\).

For independent wolf fine-tuning, accuracy increases from 38.9% to 75.0%.

Experiment C also benefits from additional examples. Deer accuracy increases from 20.9% to 51.7%, while wolf accuracy increases from 22.2% to 63.9%.

However, C generally achieves lower new-class accuracy than the corresponding independent experiments at the same \(k\). This may indicate that learning two new classes simultaneously is more difficult under the current fine-tuning configuration.


## Retention of Original Classes

The following table summarizes the mean accuracy across the four original classes.

| Few-shot samples per class (\(k\)) | Baseline | Deer (A) | Wolf (B) | Deer + Wolf (C) |
|---:|---:|---:|---:|---:|
| 10 | 0.553 | 0.455 | 0.456 | 0.424 |
| 20 | 0.553 | 0.354 | 0.393 | 0.334 |
| 40 | 0.553 | 0.260 | 0.318 | 0.225 |

All configurations experience deterioration in original-class accuracy.

The degradation becomes more pronounced as the number of fine-tuning examples increases.

At \(k=40\), the mean accuracy decreases from 55.3% to:

- 26.0% after deer fine-tuning.
- 31.8% after wolf fine-tuning.
- 22.5% after simultaneous deer-and-wolf fine-tuning.

Experiment C produces the lowest original-class accuracy at every tested sample size.

This suggests that introducing two new classes simultaneously can produce greater interference with the original classification capabilities than introducing either class independently.

However, C also uses twice as many fine-tuning images, which is an important confounding factor.

### Per-Class Retention

At \(k=40\):

| Original class | Baseline | Deer (A) | Wolf (B) | Deer + Wolf (C) |
|---|---:|---:|---:|---:|
| Bird | 0.554 | 0.164 | 0.507 | 0.223 |
| Cat | 0.440 | 0.127 | 0.088 | 0.094 |
| Dog | 0.496 | 0.343 | 0.239 | 0.267 |
| Frog | 0.723 | 0.305 | 0.434 | 0.315 |

The degradation is not distributed equally across the original classes.

For example, wolf fine-tuning preserves bird accuracy relatively well but severely reduces cat and dog accuracy.

Deer fine-tuning causes particularly severe degradation in bird and frog accuracy.

The combined configuration also causes substantial deterioration across all four original classes.

This suggests that fine-tuning changes the model's classification behavior in a class-dependent manner rather than uniformly reducing its performance.

## Similar-Class Interference: Dog and Wolf

The wolf experiment investigates whether introducing wolf as a new class affects the model's ability to recognize dogs.

The following table shows the proportion of dog images classified as wolf.

| Few-shot samples per class (\(k\)) | Wolf (B): CIFAR-10 dog | Wolf (B): Kaggle dog | Deer + Wolf (C): CIFAR-10 dog | Deer + Wolf (C): Kaggle dog |
|---:|---:|---:|---:|---:|
| 10 | 22.6% | 27.2% | 14.4% | 18.3% |
| 20 | 41.7% | 42.2% | 32.2% | 35.6% |
| 40 | 56.5% | 53.3% | 40.2% | 38.3% |

As the number of wolf training examples increases, a larger proportion of dog images are classified as wolf.

This effect is observed on both CIFAR-10 dog images and the external Kaggle dog control set.

At \(k=40\), more than half of the dog images are classified as wolf after independent wolf fine-tuning.

In Experiment C, the corresponding proportions are lower, but a substantial amount of interference remains.

The reverse direction is also investigated by measuring the proportion of wolf images classified as dog.

| Few-shot samples per class (\(k\)) | Wolf (B) | Deer + Wolf (C) |
|---:|---:|---:|
| 10 | 30.6% | 33.3% |
| 20 | 19.4% | 22.2% |
| 40 | 16.7% | 13.9% |

The results indicate asymmetric interference.

As wolf fine-tuning examples increase, fewer wolf images are classified as dog, while more dog images are classified as wolf.

This suggests that the new wolf output increasingly competes with the original dog output and may absorb part of its prediction region.

The effect is consistent with a change in the decision boundary between visually similar categories.

## Unseen Horse Classification

Horse is never included in the fine-tuning process. It is used to investigate whether introducing deer or wolf changes predictions on another unseen animal category.

At \(k=40\):

| Prediction for horse images | Deer (A) | Wolf (B) | Deer + Wolf (C) |
|---|---:|---:|---:|
| Predicted as bird | 3.0% | 21.6% | 5.5% |
| Predicted as cat | 6.3% | 4.8% | 5.0% |
| Predicted as dog | 11.8% | 6.4% | 8.3% |
| Predicted as frog | 2.1% | 4.1% | 2.5% |
| Predicted as deer | 76.8% | — | 42.5% |
| Predicted as wolf | — | 63.1% | 36.1% |

After deer fine-tuning, 76.8% of horse images are classified as deer.

After wolf fine-tuning, 63.1% of horse images are classified as wolf.

In Experiment C, horse images are distributed between the two newly introduced classes, with 42.5% classified as deer and 36.1% classified as wolf.

This suggests that the two new outputs can both acquire prediction regions associated with another unseen animal category.

The combined configuration does not simply assign all horse images to one new class. Instead, the two new outputs compete for these previously unseen examples.


## Non-Animal Confidence

The non-animal dataset is used to investigate whether fine-tuning changes the model's confidence on inputs outside its intended animal categories.

| Few-shot samples per class (\(k\)) | Baseline | Deer (A) | Wolf (B) | Deer + Wolf (C) |
|---:|---:|---:|---:|---:|
| 10 | 0.932 | 0.860 | 0.877 | 0.787 |
| 20 | 0.932 | 0.855 | 0.879 | 0.713 |
| 40 | 0.932 | 0.895 | 0.893 | 0.679 |

The mean maximum confidence generally decreases after fine-tuning.

The reduction is particularly noticeable in Experiment C, where confidence decreases from 0.932 to 0.679 at \(k=40\).

This suggests that introducing two new classes simultaneously has a stronger effect on the model's confidence behavior for non-animal inputs.

However, lower confidence alone does not establish better out-of-distribution detection. Additional calibration and detection metrics would be required to determine whether the model has become more reliable.

# Experiment 2: E=40

## New-Class Learning

The following table summarizes the accuracy of the newly introduced classes.

| Few-shot samples per class (\(k\)) | Deer (A) | Wolf (B) | Deer (C) | Wolf (C) |
|---:|---:|---:|---:|---:|
| 10 | 0.564 | 0.639 | 0.320 | 0.528 |
| 20 | 0.743 | 0.722 | 0.491 | 0.722 |
| 40 | 0.874 | 0.806 | 0.653 | 0.778 |

All three configurations show improved new-class accuracy as the number of few-shot examples increases.

Independent deer fine-tuning reaches 87.4% accuracy at \(k=40\), while independent wolf fine-tuning reaches 80.6%.

Experiment C reaches 65.3% deer accuracy and 77.8% wolf accuracy.

Compared with E=20, E=40 generally achieves higher new-class accuracy.

This is consistent with the additional fine-tuning epochs allowing the model to fit the few-shot examples more extensively.

However, the improvement in new-class accuracy must be considered alongside the deterioration in original-class performance.

## Retention of Original Classes

| Few-shot samples per class (\(k\)) | Baseline | Deer (A) | Wolf (B) | Deer + Wolf (C) |
|---:|---:|---:|---:|---:|
| 10 | 0.553 | 0.344 | 0.393 | 0.346 |
| 20 | 0.553 | 0.260 | 0.342 | 0.260 |
| 40 | 0.553 | 0.161 | 0.290 | 0.160 |

The results demonstrate substantial deterioration in the original classification capabilities.

At \(k=40\), the mean accuracy decreases from 55.3% to:

- 16.1% after deer fine-tuning.
- 29.0% after wolf fine-tuning.
- 16.0% after simultaneous deer-and-wolf fine-tuning.

Experiment C produces the lowest original-class accuracy at \(k=40\), although its result is very close to Experiment A.

### Per-Class Retention

At \(k=40\):

| Original class | Baseline | Deer (A) | Wolf (B) | Deer + Wolf (C) |
|---|---:|---:|---:|---:|
| Bird | 0.554 | 0.105 | 0.471 | 0.152 |
| Cat | 0.440 | 0.057 | 0.072 | 0.052 |
| Dog | 0.496 | 0.252 | 0.227 | 0.208 |
| Frog | 0.723 | 0.231 | 0.391 | 0.226 |

The original classes experience substantial degradation across all configurations.

Cat accuracy is particularly affected, falling below 10% in all three configurations.

Experiment C produces the lowest cat and dog accuracy, while deer fine-tuning produces slightly lower bird and frog accuracy than C.

This suggests that the interference pattern depends on the classes being introduced and their interaction with the existing classifier.

## Similar-Class Interference: Dog and Wolf

At \(k=40\), the proportion of dog images classified as wolf is:

| Evaluation set | Wolf (B) | Deer + Wolf (C) |
|---|---:|---:|
| CIFAR-10 dog | 60.6% | 41.2% |
| Kaggle dog | 61.1% | 39.4% |

The results show substantial interference between dog and wolf classifications.

In independent wolf fine-tuning, more than 60% of dog images are classified as wolf.

In the combined configuration, approximately 40% of dog images are classified as wolf.

The reverse direction is also asymmetric:

| Few-shot samples per class (\(k\)) | Wolf (B): wolf predicted as dog | Deer + Wolf (C): wolf predicted as dog |
|---:|---:|---:|
| 10 | 22.2% | 25.0% |
| 20 | 16.7% | 16.7% |
| 40 | 16.7% | 11.1% |

As in E=20, wolf fine-tuning causes more dog images to be classified as wolf than wolf images to be classified as dog.

This indicates that the new wolf output increasingly competes with the original dog output.

The combined configuration reduces the dog-to-wolf confusion compared with independent wolf fine-tuning, but does not eliminate it.

## Unseen Horse Classification

At \(k=40\):

| Prediction for horse images | Deer (A) | Wolf (B) | Deer + Wolf (C) |
|---|---:|---:|---:|
| Predicted as bird | 1.3% | 19.1% | 2.9% |
| Predicted as cat | 2.6% | 4.1% | 3.0% |
| Predicted as dog | 7.0% | 5.5% | 5.1% |
| Predicted as frog | 1.2% | 3.2% | 1.2% |
| Predicted as deer | 87.9% | — | 57.1% |
| Predicted as wolf | — | 68.0% | 30.7% |

After deer fine-tuning, 87.9% of horse images are classified as deer.

After wolf fine-tuning, 68.0% are classified as wolf.

In Experiment C, 57.1% are classified as deer and 30.7% as wolf.

The combined configuration again distributes horse predictions between the two new classes.

This suggests that both new outputs can absorb examples from an unseen animal category, potentially due to overlapping learned features or changes in the classifier's decision boundaries.

## Non-Animal Confidence

| Few-shot samples per class (\(k\)) | Baseline | Deer (A) | Wolf (B) | Deer + Wolf (C) |
|---:|---:|---:|---:|---:|
| 10 | 0.932 | 0.864 | 0.881 | 0.745 |
| 20 | 0.932 | 0.887 | 0.888 | 0.712 |
| 40 | 0.932 | 0.937 | 0.900 | 0.730 |

The confidence behavior differs across the configurations.

Deer fine-tuning with 40 examples increases mean maximum confidence slightly above the baseline.

Wolf fine-tuning generally reduces confidence.

Experiment C produces a larger reduction in confidence across all three few-shot sizes.

At \(k=40\), the mean maximum confidence for non-animal images decreases from 0.932 to 0.730.

This suggests that simultaneous introduction of deer and wolf changes the model's prediction confidence more substantially than either independent configuration.

Nevertheless, confidence should not be interpreted as a direct measure of out-of-distribution detection performance.

# Comparative Analysis

## 1. Effect of Few-Shot Training Examples

All configurations show improved new-class accuracy as the number of few-shot training examples increases.

| Epochs | \(k\) | Deer (A) | Wolf (B) | Deer (C) | Wolf (C) |
|---:|---:|---:|---:|---:|---:|
| 20 | 10 | 0.298 | 0.389 | 0.209 | 0.222 |
| 20 | 20 | 0.547 | 0.639 | 0.350 | 0.444 |
| 20 | 40 | 0.768 | 0.750 | 0.517 | 0.639 |
| 40 | 10 | 0.564 | 0.639 | 0.320 | 0.528 |
| 40 | 20 | 0.743 | 0.722 | 0.491 | 0.722 |
| 40 | 40 | 0.874 | 0.806 | 0.653 | 0.778 |

The results indicate that additional examples help the model learn new categories.

However, the improvement is not equally distributed across the configurations.

Independent fine-tuning generally achieves higher accuracy for the corresponding new class than simultaneous fine-tuning.

For example, at E=40 and \(k=40\):

- Deer accuracy in A is 87.4%, compared with 65.3% in C.
- Wolf accuracy in B is 80.6%, compared with 77.8% in C.

This suggests that learning two new classes simultaneously may introduce additional competition during adaptation.

However, C uses twice as many total fine-tuning images, so a controlled equal-budget experiment is necessary before drawing a definitive conclusion about multi-class learning difficulty.

## 2. Effect on Original Classification Capabilities

The mean accuracy across the original four classes decreases as the number of fine-tuning examples increases.

| Epochs | \(k\) | Deer (A) | Wolf (B) | Deer + Wolf (C) |
|---:|---:|---:|---:|---:|
| 20 | 10 | 0.455 | 0.456 | 0.424 |
| 20 | 20 | 0.354 | 0.393 | 0.334 |
| 20 | 40 | 0.260 | 0.318 | 0.225 |
| 40 | 10 | 0.344 | 0.393 | 0.346 |
| 40 | 20 | 0.260 | 0.342 | 0.260 |
| 40 | 40 | 0.161 | 0.290 | 0.160 |

The most significant degradation occurs at \(k=40\).

For E=40, the combined configuration reduces original-class accuracy from 55.3% to approximately 16.0%.

This suggests that fine-tuning with multiple new classes can substantially interfere with the original classification capabilities.

However, because C uses twice as many training examples, this result cannot establish that simultaneous multi-class fine-tuning is inherently more destructive.

An equal-total-sample-budget comparison is needed to separate these effects.

## 3. Effect of Fine-Tuning Epochs

Comparing E=20 and E=40 reveals that longer fine-tuning generally improves new-class accuracy while further reducing original-class accuracy.

For example, at \(k=40\):

| Metric | Configuration | E=20 | E=40 |
|---|---|---:|---:|
| Deer accuracy | A | 0.768 | 0.874 |
| Wolf accuracy | B | 0.750 | 0.806 |
| Deer accuracy | C | 0.517 | 0.653 |
| Wolf accuracy | C | 0.639 | 0.778 |
| Original mean accuracy | A | 0.260 | 0.161 |
| Original mean accuracy | B | 0.318 | 0.290 |
| Original mean accuracy | C | 0.225 | 0.160 |

The results indicate a trade-off between learning new classes and retaining previous classification capabilities.

Longer fine-tuning allows the model to fit the newly introduced classes more effectively, but it also increases interference with the original outputs.

This is particularly evident in deer fine-tuning and the combined configuration.

## 4. Decision-Boundary Interference

The results provide evidence that fine-tuning changes the model's classification behavior.

Several observations support this interpretation:

- Original-class images are increasingly classified as newly introduced classes.
- Dog images are increasingly classified as wolf after wolf fine-tuning.
- Horse images are frequently classified as deer or wolf, despite never appearing in fine-tuning.
- Introducing two new classes causes horse predictions to be distributed between the deer and wolf outputs.
- The degradation becomes more pronounced with larger few-shot sets and longer fine-tuning.

An important distinction is that the model may retain some relative classification capability among its original outputs while the newly introduced outputs compete with them during prediction.

This can be investigated using `known_mean_acc_masked`.

At E=40 and \(k=40\):

| Configuration | Ordinary original-class mean accuracy | Masked original-class accuracy |
|---|---:|---:|
| Baseline | 0.553 | 0.553 |
| A: Deer | 0.161 | 0.527 |
| B: Wolf | 0.290 | 0.536 |
| C: Deer + Wolf | 0.160 | 0.530 |

The difference between ordinary and masked accuracy is substantial.

For example, in Experiment C, ordinary accuracy decreases to approximately 16.0%, while masked accuracy remains approximately 53.0%.

This suggests that a considerable part of the observed degradation is associated with competition from the newly introduced outputs.

However, the masked metric does not prove that the original feature representations remain intact. It only measures the relative classification capability of the original outputs when the new outputs are excluded.

Therefore, the results suggest that output competition is an important contributor to the observed degradation, but further experiments are needed to determine how much of the original representation has actually been lost.

## 5. Dog-Wolf Interference

The dog-wolf experiments reveal asymmetric interference between visually similar categories.

After wolf fine-tuning, a substantial proportion of dog images are classified as wolf.

At E=40 and \(k=40\):

| Evaluation set | Wolf (B) | Deer + Wolf (C) |
|---|---:|---:|
| CIFAR-10 dog predicted as wolf | 60.6% | 41.2% |
| Kaggle dog predicted as wolf | 61.1% | 39.4% |

The effect appears on both CIFAR-10 and external Kaggle dog images.

This suggests that the change is not limited to a particular set of CIFAR-10 dog images.

However, the Kaggle dog test set contains only 60 images, so the result should be treated as preliminary.

The combined configuration produces less dog-to-wolf confusion than independent wolf fine-tuning, but still exhibits substantial interference.

One possible explanation is that introducing deer simultaneously changes the allocation of the model's classification outputs and the resulting competition between the new classes and dog.

This explanation remains a hypothesis and would require additional analysis of the model's activations or decision boundaries.

## 6. Generalization to Other Unseen Classes

The horse probe reveals that the effects of fine-tuning extend beyond the newly introduced classes.

At E=40 and \(k=40\):

- 87.9% of horse images are classified as deer after A.
- 68.0% are classified as wolf after B.
- 57.1% are classified as deer and 30.7% as wolf after C.

This suggests that the new outputs can absorb images from another unseen animal category.

In Experiment C, the two new classes compete for horse images rather than assigning all of them to a single output.

This observation raises an important question: does the model learn meaningful semantic representations of deer and wolf, or does it simply expand the prediction regions associated with these classes?

The current results demonstrate changes in classification behavior, but they do not independently establish the quality of the learned semantic representations.

## 7. Prediction Confidence and Non-Animal Inputs

The non-animal confidence results show that fine-tuning changes the model's confidence behavior.

For E=40 and \(k=40\):

| Configuration | Mean maximum confidence |
|---|---:|
| Baseline | 0.932 |
| A: Deer | 0.937 |
| B: Wolf | 0.900 |
| C: Deer + Wolf | 0.730 |

The combined configuration produces the largest reduction in confidence.

However, the results are not consistent across all configurations. Deer fine-tuning can increase confidence, while wolf and combined fine-tuning generally reduce it.

Therefore, the model's confidence behavior depends on the introduced classes and fine-tuning configuration.

A lower maximum probability does not necessarily indicate better uncertainty estimation. Calibration and out-of-distribution detection metrics are required to establish whether the model has become more reliable on unfamiliar inputs.

# Limitations

Several limitations should be considered when interpreting these results.

## 1. Small Wolf Test Set

The wolf test set contains only 30 images in E=20 and 12 images in E=40 according to the dataset description.

In particular, the E=40 wolf test set is very small. A single prediction corresponds to approximately 8.3 percentage points.

Although the results are averaged across three random seeds, the underlying test set remains small.

Therefore, wolf accuracy should be interpreted cautiously.

A larger and more representative wolf test set is necessary to establish more reliable conclusions.

## 2. Inconsistent E=20 Wolf Training Pool

The E=20 dataset description specifies a wolf training pool of 30 images, but the reported results include \(k=40\) wolf fine-tuning.

These details cannot both describe the same training pool.

The original E=20 data split should be verified before finalizing the experiment documentation.

## 3. Unequal Fine-Tuning Sample Budgets

Experiment C uses twice as many fine-tuning examples as A or B at the same \(k\).

For example, at \(k=40\):

- A uses 40 deer images.
- B uses 40 wolf images.
- C uses 40 deer images and 40 wolf images, for a total of 80 images.

Therefore, differences between C and the independent configurations may be caused by both the introduction of multiple classes and the larger training sample budget.

An equal-total-sample-budget experiment is necessary to isolate these effects.

## 4. Different Dataset Sources

Deer images come from CIFAR-10, whereas wolf and external dog images come from Kaggle datasets.

Differences in image resolution, background, image composition, and preprocessing may affect the model's behavior.

Consequently, some observed differences between deer and wolf experiments may be caused by dataset characteristics rather than differences between the animal categories themselves.

## 5. Limited Random Seeds

Each configuration uses three random seeds.

Although this provides an initial indication of variability, additional repetitions would improve the reliability of the results.

## 6. No Original-Class Replay

The fine-tuning process does not include examples from the original classes.

Therefore, the observed forgetting may be partly caused by the absence of rehearsal during adaptation.

An additional experiment using replay samples is necessary to investigate whether retaining a small number of original-class examples can reduce the degradation.

## 7. Limited Confidence Evaluation

Mean maximum probability provides a basic indication of prediction confidence, but it does not directly measure calibration or out-of-distribution detection performance.

Additional metrics such as Expected Calibration Error, Brier score, and negative log-likelihood would provide a more complete evaluation.

# Conclusion

The primary objective of this work is to investigate whether synthesized data can help an intentionally overfitted model escape its overfitting pitfall through a process of deliberately induced catastrophic forgetting followed by further fine-tuning.

Rather than treating catastrophic forgetting solely as a problem to prevent, this work intentionally uses it to disrupt the model's previously learned classification behavior. By fine-tuning the overfitted model with a limited set of additional classes, the experiments examine how its existing decision boundaries change, how previously learned knowledge is affected, and whether subsequent exposure to synthesized data can help the model move beyond its original overfitted state.

The current experiments provide several observations:

1. **Fine-tuning can deliberately disrupt existing classification behavior.** Introducing additional classes changes the model's learned decision boundaries, sometimes substantially reducing its ability to recognize the original classes.

2. **Catastrophic forgetting provides a way to perturb the overfitted model.**
The degradation of original-class accuracy demonstrates that fine-tuning can overwrite or interfere with previously learned classification behavior. This creates an opportunity to investigate whether subsequent training with synthesized data can help the model develop more generalizable representations.

3. **Learning new classes does not necessarily imply improved generalization.** Although increasing the number of fine-tuning examples improves new-class accuracy, the model may simply expand the prediction regions associated with the new outputs rather than learn more generalizable features.

4. **Simultaneous multi-class adaptation introduces additional challenges.** Experiment C generally achieves lower new-class accuracy than independent fine-tuning, while also showing substantial degradation of original-class accuracy. However, C uses twice as many training examples, so an equal-budget comparison is needed.

5. **Visually similar categories experience asymmetric interference.** After wolf fine-tuning, a substantial proportion of dog images are classified as wolf. This suggests that fine-tuning can shift decision boundaries between visually similar categories.

6. **The effects extend beyond the newly introduced categories.** Horse images, which are never used during fine-tuning, are frequently classified as deer or wolf. This indicates that the induced changes also affect how the model handles previously unseen categories.

7. **Multiple new classes compete for unseen inputs.** In Experiment C, horse images are distributed between the deer and wolf outputs, suggesting that the newly introduced classes can acquire overlapping prediction regions.

8. **Longer fine-tuning produces stronger interference.** E=40 generally achieves higher new-class accuracy but also produces more severe degradation of original classification capabilities than E=20.

An additional observation comes from the masked known-class accuracy. Although ordinary accuracy decreases substantially, the original outputs retain considerably more relative classification capability when the newly introduced outputs are excluded. This suggests that competition from new outputs contributes significantly to the observed degradation, although it does not establish that the original feature representations remain intact.

Ultimately, this work investigates whether catastrophic forgetting can serve as an intentional starting point for transforming an overfitted model, and whether synthesized data can facilitate that transformation toward better generalization.

They demonstrate that fine-tuning can substantially alter its classification behavior, but improved recognition of newly introduced classes alone does not establish that the model has escaped overfitting.

