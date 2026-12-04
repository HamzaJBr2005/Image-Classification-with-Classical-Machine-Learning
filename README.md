# Image Classification Using Classical Machine Learning Algorithms: k-Nearest Neighbors, Support Vector Machines and Decision Trees

*Project report. All experimental figures in this report were produced by executing the code in this repository (`python main.py all`); tables are copied from `results/comparison.csv`, `results/comparison_all_experiments.csv` and `results/metrics/`.*

---

## Chapter 1 — Introduction

### 1.1 Artificial intelligence, machine learning and computer vision
Artificial intelligence (AI) studies methods that let machines perform tasks that normally require human intelligence. Machine learning (ML) is the branch of AI in which a program improves its performance on a task from data rather than from hand-written rules (Hastie, Tibshirani and Friedman, 2009). In supervised learning, which is used here, a model is fitted to labelled examples and then predicts labels of unseen examples. Computer vision applies these ideas to images, and *image classification* — assigning one label from a fixed set to a whole image — is one of its basic tasks.

Before deep convolutional networks became dominant, image classification was built from two separable stages: a hand-designed **feature extractor** that turns pixels into a numerical descriptor, followed by a **classical classifier** such as k-nearest neighbours, a support vector machine or a decision tree. This pipeline is still valuable for teaching, for small datasets, and for resource-limited devices, because every step is inspectable and cheap to run on a CPU.

### 1.2 Motivation
Classical methods make the *causes* of performance visible: how much the representation matters, how model capacity is controlled by hyper-parameters, and what accuracy costs in training and prediction time. A careful comparison of three canonical classifiers on three canonical image representations is therefore a good practical exercise in experimental method (data splitting, leakage control, hyper-parameter search, evaluation).

### 1.3 Problem statement
Given a 28×28 grayscale image of a fashion item, predict which of ten classes it belongs to, using only classical ML algorithms implemented in scikit-learn, on a standard computer without a GPU. Which combination of algorithm and image representation gives the best trade-off between accuracy and computational cost?

### 1.4 Objectives and scope
1. Build a reproducible pipeline: data loading, preprocessing, feature extraction, training, evaluation.
2. Implement k-NN, SVM and Decision Tree classifiers and tune each with stratified cross-validation.
3. Compare three representations: raw pixels, Histogram of Oriented Gradients (HOG) and histograms.
4. Evaluate with accuracy, precision, recall, F1, confusion matrices, training time and prediction time.
5. Provide an interactive Streamlit application that distinguishes calibrated probabilities from raw scores.

*Scope and constraints.* Deep learning is excluded. Because of the single-core compute budget, training uses a stratified subset of 6 000 images (10 % of the official training set); the complete official test set (10 000 images) is used for evaluation. Absolute accuracies are therefore lower than what the same algorithms could reach with all 60 000 training images, and conclusions are about this setting.

---

## Chapter 2 — Theoretical Background

### 2.1 Classical machine learning for images
An image is a matrix of intensities. Classical classifiers need a fixed-length vector **x** ∈ ℝᵈ, so an image pipeline must (i) give all images the same size and colour format, (ii) possibly extract a more informative descriptor than the raw pixels, and (iii) scale features so that no coordinate dominates distance computations.

### 2.2 Image preprocessing
*Loading and validation* guards against corrupted files. *Grayscale conversion* removes colour when it is not informative and reduces dimensionality. *Resizing* (here with area interpolation, which avoids aliasing when shrinking) gives a consistent geometry. *Normalisation* rescales pixels from [0, 255] to [0, 1]. *Standardisation* (zero mean, unit variance per feature, fitted on training data only) matters for distance- and kernel-based methods such as k-NN and SVM, whereas decision trees are invariant to monotone rescaling of features. *Label encoding* maps class names to integers.

### 2.3 Feature extraction
* **Raw pixels.** The image is flattened into a vector (784 values for 28×28). It is simple and keeps all information but is sensitive to small shifts and illumination changes.
* **Histogram of Oriented Gradients (HOG).** The image is divided into cells; in each cell a histogram of gradient orientations, weighted by gradient magnitude, is accumulated; overlapping blocks of cells are contrast-normalised and concatenated (Dalal and Triggs, 2005). HOG encodes local edge and shape structure and is partly invariant to small deformations. Here: 9 orientations, 4×4-pixel cells, 2×2-cell blocks, L2-Hys normalisation → 1 296 features.
* **Histograms.** A (colour) histogram counts how many pixels fall into each intensity bin and discards all spatial information (Swain and Ballard, 1991). For RGB images one histogram per channel is concatenated; Fashion-MNIST is grayscale, so the implementation produces a 32-bin *intensity* histogram.

### 2.4 k-Nearest Neighbors
k-NN is a lazy, non-parametric method: it stores the training set and classifies a new point by a (possibly distance-weighted) vote of its *K* closest training points (Cover and Hart, 1967). Its hyper-parameters are *K* (small K → low bias/high variance), the distance (Euclidean, Manhattan) and the weighting (uniform or inverse distance). "Training" is trivial, but prediction needs distances to all stored points, and in high dimensions distances become less discriminative.

### 2.5 Support Vector Machines
An SVM finds the hyperplane that maximises the margin between classes; the soft-margin formulation tolerates violations with a penalty *C* (Cortes and Vapnik, 1995). Kernels let the SVM separate classes non-linearly; the RBF kernel k(x, x′) = exp(−γ‖x − x′‖²) has a width parameter γ: large γ gives very local, flexible boundaries (risk of over-fitting), small γ gives smooth ones. The LIBSVM implementation used by scikit-learn handles multi-class problems by one-vs-one voting (Chang and Lin, 2011). The SVM's raw output is a *signed score*, not a probability; Platt scaling fits a sigmoid on the scores to obtain probability estimates (Platt, 1999).

### 2.6 Decision Trees
A decision tree recursively partitions feature space with axis-aligned threshold tests chosen to maximise the decrease of an impurity measure — Gini impurity (CART; Breiman et al., 1984) or entropy/information gain (Quinlan, 1986). Without limits a tree grows until it memorises the training data. Capacity is controlled by maximum depth, minimum samples per leaf and cost-complexity pruning (parameter α). Trees are fast and interpretable, but unstable and weaker on raw high-dimensional pixels.

### 2.7 Evaluation metrics
With confusion matrix **C** (rows: true class, columns: predicted class): *accuracy* = Σ C_ii / Σ C_ij; *precision* of class k = C_kk / Σ_i C_ik (how many predicted-k are really k); *recall* = C_kk / Σ_j C_kj (how many true-k were found); *F1* is the harmonic mean of precision and recall. We report **macro** averages (unweighted mean over classes). Because the test set is perfectly balanced (1 000 images per class), macro-recall equals accuracy. *k-fold cross-validation* estimates generalisation for model selection without touching the test set (Kohavi, 1995). *Calibration* describes whether a stated confidence matches the observed frequency of being correct; we report the expected calibration error (ECE, 10 bins), log-loss and the multi-class Brier score.

---

## Chapter 3 — System Design and Implementation

### 3.1 Dataset
**Fashion-MNIST** (Xiao et al., 2017): grayscale 28×28 images of ten fashion categories (T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot). Source: <https://github.com/zalandoresearch/fashion-mnist>; the four official archives are downloaded automatically and verified by MD5.

| Item | Value |
|---|---|
| Official size | 60 000 training + 10 000 test images, perfectly class-balanced |
| Classes / image size | 10 / 28 × 28, 1 channel |
| Used for training | 6 000 images, stratified random subset (600 per class, seed 42) |
| Used for testing | all 10 000 official test images (1 000 per class) |
| Unreadable files found | 0 |

Class distribution: `results/figures/dataset_class_distribution.png`; examples of every class: `results/figures/dataset_samples.png`.

![samples](../results/figures/dataset_samples.png)

### 3.2 Development environment
Python 3.12.3; NumPy 2.5.4; pandas 3.0.6; Matplotlib 3.11.2; seaborn 0.13.2; OpenCV 5.0.0.93; Pillow 13.0.0; scikit-learn 1.9.1; scikit-image 0.26.0; Joblib 1.6.0; Streamlit 1.68.0 (versions as reported by the execution environment). All computations ran on a single CPU core (no GPU); timing figures are from this shared environment.

### 3.3 System architecture
```
PNG folders → data_loader.load_split → preprocessing.normalize → FeatureExtractor(raw|hog|hist)
            → [StandardScaler | passthrough] → classifier(k-NN | SVM | Tree)  → evaluation → models/*.joblib → app.py
```
Modules: `data_loader.py` (download, export, robust loading), `preprocessing.py`, `feature_extraction.py` (also an sklearn `FeatureExtractor` transformer), `models.py` (pipelines and grids), `training.py` (search, timing, export), `evaluation.py` (tables/figures), `prediction.py`, `app.py`, `main.py`.

### 3.4 Preprocessing methodology
Each file is read with OpenCV; unreadable files return `None` and are listed rather than used. Images are converted to 8-bit grayscale (alpha composited over white if present), resized to 28×28 with area interpolation, and scaled to [0, 1] (float32). Labels are encoded with `LabelEncoder`. Feature standardisation is performed *inside* the scikit-learn pipeline so that its statistics are learnt only from the training portion of each cross-validation fold. For uploaded photos the application additionally composites transparency, optionally inverts colours (automatically when the image border is bright, because the training images show light objects on a dark background), pads to a square and resizes.

![preprocessing](../results/figures/preprocessing_and_features.png)

### 3.5 Feature extraction
Raw pixels (784 features), HOG (1 296 features; 9 orientations, 4×4 cells, 2×2 blocks, L2-Hys) and a 32-bin normalised intensity histogram (32 features). All extractors are *stateless*, so computing features once for the whole training set before cross-validation cannot leak information between folds.

### 3.6 Model implementation and hyper-parameter spaces
All models come from scikit-learn (`KNeighborsClassifier`, `SVC`, `DecisionTreeClassifier`). Search spaces (exhaustive grid):

| Model | Searched values | Candidates |
|---|---|---|
| k-NN | Euclidean: K ∈ {1,3,5,9,15} × weights {uniform, distance} × scaler {StandardScaler, none}; Manhattan: K ∈ {3,9,15} × weights × scaler none | 26 |
| SVM | linear: C ∈ {0.001, 0.01, 0.1}; RBF: C ∈ {1, 10, 100} × γ ∈ {γ₀/4, γ₀, 4γ₀} with γ₀ = 1/(number of features) | 12 |
| Decision Tree | criterion {gini, entropy} × max_depth {5, 10, 20, None} × min_samples_leaf {1, 5} × ccp_alpha {0, 0.002} | 32 |

Manhattan distance is roughly ten times slower than BLAS-accelerated Euclidean distance on a single core, so the scaler was explored only for Euclidean and Manhattan used a coarser K grid; this asymmetry is a limitation (Section 4.6). The tree needs no scaler.

### 3.7 Training and optimisation protocol
* Stratified 3-fold cross-validation (shuffled, seed 42) on the 6 000 training images; selection criterion: mean CV accuracy.
* For every (feature set, algorithm) pair — 9 experiments — the best configuration is refit on all 6 000 images and evaluated **once** on the test set.
* **The representation of each algorithm used in the final comparison and in the app was selected by CV accuracy only**, never by test accuracy.
* Timing: *training time* = feature extraction on the training set + final fit; *prediction time* = feature extraction on the test set + model prediction for all 10 000 images; hyper-parameter search time is reported separately.
* Reproducibility: seed 42 for the data subset, CV folds and estimators.
* Implementation note: the first seven experiments ran as one grid; for the remaining ones the search was split into sub-grids (same candidates and same folds) so that long searches could be checkpointed; results are merged before choosing the best candidate.

---

## Chapter 4 — Experimental Results

### 4.1 Experimental configuration
6 000 training / 10 000 test images, three feature sets × three algorithms, 3-fold stratified CV, seed 42, single CPU core.

### 4.2 All experiments

| Features | Model | #Feat. | CV acc. (±sd) | Test acc. | Macro P | Macro R | Macro F1 | Train time (s) | Predict 10k (s) | Search (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| Raw | k-NN | 784 | 0.8025 ± 0.0078 | 0.8102 | 0.8137 | 0.8102 | 0.8103 | 0.01 | 33.86 | 105 |
| Raw | SVM | 784 | 0.8517 ± 0.0034 | 0.8488 | 0.8492 | 0.8488 | 0.8485 | 3.91 | 15.67 | 169 |
| Raw | Tree | 784 | 0.7500 ± 0.0007 | 0.7399 | 0.7421 | 0.7399 | 0.7389 | 2.04 | 0.01 | 109 |
| HOG | k-NN | 1296 | 0.8372 ± 0.0050 | 0.8429 | 0.8454 | 0.8429 | 0.8426 | 3.51 | 8.85 | 176 |
| HOG | SVM | 1296 | **0.8730 ± 0.0016** | **0.8725** | 0.8734 | 0.8725 | 0.8727 | 12.24 | 33.01 | 334 |
| HOG | Tree | 1296 | 0.7115 ± 0.0118 | 0.7133 | 0.7152 | 0.7133 | 0.7132 | 7.85 | 4.82 | 219 |
| Histogram | k-NN | 32 | 0.4093 ± 0.0063 | 0.4339 | 0.4363 | 0.4339 | 0.4260 | 0.06 | 1.60 | 7 |
| Histogram | SVM | 32 | 0.4410 ± 0.0113 | 0.4548 | 0.4568 | 0.4548 | 0.4515 | 1.27 | 3.45 | 36 |
| Histogram | Tree | 32 | 0.3805 ± 0.0039 | 0.3826 | 0.3830 | 0.3826 | 0.3722 | 0.09 | 0.10 | 6 |

Selected hyper-parameters: raw k-NN K=9, Manhattan, uniform, unscaled; raw SVM RBF C=10, γ=1.28·10⁻³; raw tree gini, depth 20, ccp_alpha 0.002; HOG k-NN K=9, Euclidean, distance-weighted, unscaled; HOG SVM RBF C=10, γ=7.72·10⁻⁴; HOG tree entropy, depth 10, min leaf 5; histogram k-NN K=15, Manhattan, distance-weighted; histogram SVM RBF C=1, γ=0.125; histogram tree gini, depth 5, min leaf 5.

![accuracy](../results/figures/accuracy_comparison.png)

### 4.3 Model comparison (CV-selected representation)

| Metric | k-NN | SVM | Decision Tree |
|---|---|---|---|
| Representation chosen by CV | HOG | HOG | Raw pixels |
| CV accuracy (3-fold) | 0.8372 | 0.8730 | 0.7500 |
| Accuracy (test) | 0.8429 | 0.8725 | 0.7399 |
| Precision (macro) | 0.8454 | 0.8734 | 0.7421 |
| Recall (macro) | 0.8429 | 0.8725 | 0.7399 |
| F1-score (macro) | 0.8426 | 0.8727 | 0.7389 |
| Training time (s) | 3.51 | 12.24 | 2.04 |
| Prediction time, 10 000 images (s) | 8.85 | 33.01 | 0.01 |
| Prediction time (ms/image) | 0.885 | 3.301 | 0.001 |
| Hyper-parameter search time (s) | 176 | 334 | 109 |

![prf](../results/figures/precision_recall_f1_comparison.png)
![time](../results/figures/time_comparison.png)

### 4.4 Confusion matrices and per-class behaviour
All three models separate footwear, bags and trousers well and confuse upper-body garments. For the SVM (HOG) the largest confusions are T-shirt/top→Shirt (125 images), Shirt→T-shirt/top (120), Shirt→Coat (96) and Pullover→Shirt (93). Per-class F1 of the SVM ranges from 0.655 (Shirt) to 0.964 (Trouser); k-NN: 0.615 (Shirt) to 0.958 (Bag); tree: 0.470 (Shirt) to 0.922 (Trouser). The tree's largest errors are Coat→Pullover (247), T-shirt/top→Shirt (186), Shirt→Pullover (183) and Pullover→Coat (177).

![cm svm](../results/figures/confusion_matrix_svm.png)

Matrices of all 9 experiments: `results/figures/confusion_matrices_all_experiments.png`; per-class F1: `results/figures/per_class_f1.png`; top confusions: `results/metrics/top_confusions.csv`.

### 4.5 Analysis
**Which algorithm is most accurate?** The SVM, with 0.8725 test accuracy (HOG), ahead of k-NN (0.8429) and the Decision Tree (0.7399). The same ordering holds on cross-validation (0.873 > 0.837 > 0.750). As a rough scale of uncertainty, the binomial standard error of an accuracy estimate on 10 000 test images is about 0.33 percentage points for the SVM, 0.36 for k-NN and 0.44 for the tree, so the gaps (3.0 and 13.3 points) are far larger than test-sampling noise; this ignores variability due to the training subset and seed, which was not measured.

**Fastest training / prediction.** Training: the Decision Tree (2.04 s) is fastest of the three deployed models, k-NN needs 3.51 s (almost all of it HOG extraction — k-NN itself only stores the data, final fit ≈ 5 ms) and the SVM 12.24 s. Prediction: the tree is by far the fastest (0.01 s for 10 000 images); k-NN needs 8.85 s and the SVM 33.01 s. Of these, HOG extraction accounts for 4.81 s of the test-set time. Among *all* nine runs raw-pixel k-NN with Manhattan distance is the slowest predictor (33.86 s), because every query is compared with all 6 000 stored images.

**Computational cost.** SVM is the most expensive overall (longest search, 334 s; slowest final fit; 3 928 of 6 000 training images are support vectors, which makes prediction costly); k-NN is cheap to train but costly to query; the tree is cheap in both phases.

**Generalisation.** CV and test accuracies are close for every deployed model (differences of +0.6, −0.05 and −1.0 points for k-NN, SVM and tree), so there is no sign of over-fitting to the validation folds. The cross-validation standard deviation is smallest for the SVM (0.0016). The SVM's regularised, smooth RBF boundary generalised best.

**Effect of the representation.** HOG improved the SVM by 2.4 test points (0.849→0.873) and k-NN by 3.3 points (0.810→0.843) relative to raw pixels, consistent with HOG's tolerance to small spatial variation. The Decision Tree was the exception: raw pixels (0.740) beat HOG (0.713). A plausible explanation is that single-feature axis-aligned splits on 1 296 correlated, block-normalised HOG values are less informative than splits on individual pixels for these centred, aligned images; this was not tested separately. The 32-bin intensity histogram lost all spatial information and reached only 38–45 %, but it is still far above the 10 % chance level, showing that the overall brightness distribution carries some class information.

**Hyper-parameter observations.**
*k-NN:* standardisation hurt on HOG (best CV 0.8372 unscaled vs 0.825 scaled, Euclidean) and made almost no difference on raw pixels (0.794 vs 0.798). Distance weighting and the metric changed CV accuracy by less than one point; for HOG the six best configurations lie within 0.2 points, which is within the CV standard deviation (≈0.005), so "optimal" K=9 is not clearly distinguishable from K=5 or 15. K=1 is clearly worse (0.819 on HOG). See `results/figures/knn_k_curve.png`.
*SVM:* the RBF kernel with moderate C beat the linear kernel on both main representations (HOG 0.873 vs 0.855; raw 0.852 vs 0.839). For HOG, C=10 and C=100 tied (0.8730) at the best γ, i.e. accuracy is flat beyond C≈10; the largest γ (4γ₀) lost about 12 points (0.749), showing over-fitting from a too-narrow kernel. See `results/figures/svm_hyperparameters.png`.
*Decision Tree:* depth 5 is clearly too shallow (0.706 raw / 0.655 HOG), while depths 10, 20 and unlimited are nearly identical (≈0.750 raw). The splitting criterion, minimum leaf size and ccp_alpha=0.002 pruning made differences of at most about one point; the pruned configuration (ccp_alpha=0.002) was selected for raw pixels, but its CV accuracy differs from the unpruned best by only 0.1 points (0.750 vs 0.749), which is within noise; the deployed tree has depth 9 and 43 leaves, and the size of the corresponding unpruned tree was not measured. The root split of the deployed tree sends roughly the footwear (about 34 % of the data) to one branch and clothing to the other (`results/figures/decision_tree_visualization.png`, `results/metrics/decision_tree_rules.txt`).

![tree](../results/figures/decision_tree_visualization.png)

### 4.6 Confidence scores: probability or not?
The application distinguishes four kinds of output. k-NN's *vote share* and the tree's *leaf class fraction* are empirical frequencies but not calibrated probabilities; the SVM's decision function is an unbounded score; only the separately trained SVM with Platt scaling (3-fold internal CV, fitted on the training set) outputs probability estimates. Measured on the test set:

| Model | Score type | Accuracy | Mean confidence | ECE (10 bins) | Log-loss | Brier |
|---|---|---|---|---|---|---|
| k-NN (HOG) | neighbour vote share | 0.8429 | 0.8436 | 0.017 | 1.204 | 0.227 |
| Decision Tree (raw) | leaf class fraction | 0.7399 | 0.7855 | 0.046 | 1.217 | 0.374 |
| SVM + Platt (HOG) | calibrated probability | 0.8717 | 0.7947 | 0.080 | 0.494 | 0.221 |

k-NN's mean confidence matches its accuracy and has the lowest ECE, but its log-loss is high because vote shares are often exactly zero for the true class on errors (probabilities are clipped at 10⁻¹⁵). The tree is moderately over-confident (0.785 vs 0.740). The Platt-scaled SVM is *under*-confident on average (0.795 vs 0.872) yet has by far the best log-loss and the best Brier score; ECE and log-loss therefore rank the models differently, and no single number summarises "good calibration". Calibrated SVM accuracy (0.8717) differs slightly from the plain SVM (0.8725) because its labels come from the calibrated probabilities. See `results/figures/reliability_diagram.png`.

### 4.7 Application
The Streamlit dashboard provides upload (JPG/JPEG/PNG), preview, visualisation of preprocessing stages and of the three feature types, model selection, predicted label with a clearly named score, a three-model comparison, and a performance dashboard (comparison tables, charts, interactive confusion matrices). It was verified with Streamlit's headless test harness (no exceptions for any model on a test image) and with the command line on an inverted, upscaled JPEG, which was auto-inverted and classified identically to the original; it was **not** inspected visually in a browser during development. Photographs unlike the training data are out-of-distribution; reported accuracies apply to Fashion-MNIST-style images only.

### 4.8 Limitations
1. Only 6 000 training images (10 % of the training set) were used, so absolute accuracies are below what these algorithms achieve with all data.
2. One random subset, one CV split and one seed: no confidence intervals across seeds, no formal significance test.
3. The k-NN scaler was explored for Euclidean distance only, and the Manhattan K-grid is coarser. Some optima lie on grid boundaries (histogram k-NN K=15, histogram SVM γ=4γ₀, linear-SVM C=0.001 on HOG), so those models might improve with wider grids.
4. Fashion-MNIST is grayscale, so the "colour histogram" is an intensity histogram; RGB histograms are implemented and unit-tested but not experimentally evaluated.
5. Timings are single measurements on a shared single-core environment and include Python overhead; they indicate relative cost, not absolute performance.
6. HOG parameters were fixed (not tuned), and no dimensionality reduction (e.g. PCA) was tried.
7. Real-world photos were not evaluated.

---

## Chapter 5 — Conclusion and Future Work

### 5.1 Summary
A complete classical pipeline for image classification was implemented and evaluated on Fashion-MNIST with a stratified 6 000-image training subset and the full 10 000-image test set. Nine experiments (three algorithms × three representations) were tuned with stratified 3-fold cross-validation and evaluated once on the test set.

### 5.2 Main findings
* The **RBF SVM on HOG features** was the most accurate model: 87.25 % test accuracy (macro-F1 0.873), followed by **k-NN on HOG** (84.29 %) and the **Decision Tree on raw pixels** (73.99 %).
* The representation mattered as much as the algorithm: HOG gained 2–3 points for SVM and k-NN, but not for the tree; a global intensity histogram was far inferior (38–45 %).
* Cost differs by phase: the tree is fastest to train and predict, k-NN trains instantly but predicts slowly, the SVM is the most accurate but the slowest to tune and to predict.
* All models struggle with visually similar upper-body garments (Shirt, T-shirt/top, Pullover, Coat), which dominate the errors.
* Confidence values from k-NN, trees and SVMs are different quantities; only calibrated outputs should be presented as probabilities.

### 5.3 Strengths and weaknesses
*Strengths:* leakage-safe, reproducible protocol; model/representation choice made without test data; transparent hyper-parameter analysis; modular code; honest reporting of confidence types. *Weaknesses:* reduced training set, single seed, limited grids, grayscale-only data, sensitivity to domain shift in the app.

### 5.4 Possible improvements and future research
Use the full 60 000-image training set (with approximate nearest-neighbour search or linear-time SVM solvers); repeat with several seeds and report confidence intervals or paired tests (e.g. McNemar); tune HOG parameters; combine HOG with histograms or add PCA; try ensembles of trees (random forests, gradient boosting) as a classical extension; evaluate on a colour dataset (CIFAR-10 or Intel Image Classification) where colour histograms are meaningful; add data augmentation and preprocessing (centring, background removal) for photographs; compare with a small convolutional network to quantify the gap between classical and deep approaches.

---

## References

1. Breiman, L., Friedman, J. H., Olshen, R. A. and Stone, C. J. (1984). *Classification and Regression Trees*. Wadsworth.
2. Chang, C.-C. and Lin, C.-J. (2011). LIBSVM: a library for support vector machines. *ACM Transactions on Intelligent Systems and Technology*, 2(3), 27:1–27:27.
3. Cortes, C. and Vapnik, V. (1995). Support-vector networks. *Machine Learning*, 20(3), 273–297.
4. Cover, T. and Hart, P. (1967). Nearest neighbor pattern classification. *IEEE Transactions on Information Theory*, 13(1), 21–27.
5. Dalal, N. and Triggs, B. (2005). Histograms of oriented gradients for human detection. *IEEE CVPR*, vol. 1, 886–893.
6. Hastie, T., Tibshirani, R. and Friedman, J. (2009). *The Elements of Statistical Learning* (2nd ed.). Springer.
7. Kohavi, R. (1995). A study of cross-validation and bootstrap for accuracy estimation and model selection. *IJCAI*, 1137–1143.
8. Pedregosa, F. et al. (2011). Scikit-learn: machine learning in Python. *Journal of Machine Learning Research*, 12, 2825–2830.
9. Platt, J. C. (1999). Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. In *Advances in Large Margin Classifiers*, MIT Press, 61–74.
10. Quinlan, J. R. (1986). Induction of decision trees. *Machine Learning*, 1(1), 81–106.
11. Swain, M. J. and Ballard, D. H. (1991). Color indexing. *International Journal of Computer Vision*, 7(1), 11–32.
12. van der Walt, S. et al. (2014). scikit-image: image processing in Python. *PeerJ*, 2, e453.
13. Xiao, H., Rasul, K. and Vollgraf, R. (2017). Fashion-MNIST: a novel image dataset for benchmarking machine learning algorithms. arXiv:1708.07747.
14. Scikit-learn user guide and API documentation: <https://scikit-learn.org/stable/>.
15. Streamlit documentation: <https://docs.streamlit.io/>.

*These references are standard works that I cite from memory; page numbers and editions should be verified against the originals before submission.*
