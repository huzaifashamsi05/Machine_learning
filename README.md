# Machine Learning From Scratch

A collection of ML algorithms implemented from first principles — no `model.fit()` shortcuts. Each one is built to understand what a library like scikit-learn is actually doing underneath, then checked against real (synthetic but realistic) datasets.

![Python](https://img.shields.io/badge/Python-000000?style=flat-square&logo=python&logoColor=3776AB)
![NumPy](https://img.shields.io/badge/NumPy-000000?style=flat-square&logo=numpy&logoColor=013243)
![Pandas](https://img.shields.io/badge/Pandas-000000?style=flat-square&logo=pandas&logoColor=150458)
![OpenCV](https://img.shields.io/badge/OpenCV-000000?style=flat-square&logo=opencv&logoColor=5C3EE8)
![scikit-learn](https://img.shields.io/badge/scikit--learn-000000?style=flat-square&logo=scikitlearn&logoColor=F7931E)

## What's in here

| Folder | What it is |
|---|---|
| [`LinearRegression/`](LinearRegression) | Linear regression written from scratch (gradient descent, no sklearn), applied to predicting a student's final exam score from study habits |
| [`LogisticRegression/`](LogisticRegression) | Logistic regression from scratch, applied to flagging students "at risk" of failing, with threshold tuning (0.3 / 0.5 / 0.7) picked by F1 score |
| [`ScenarioML/`](ScenarioML) | Three more models from scratch — Poisson Regression, a Perceptron, and Naive Bayes — combined into one student-support early-warning/triage system |
| [`fruit_svm_project/`](fruit_svm_project) | A linear + kernel SVM (also from scratch) for classifying six fruit types from images, with a multi-fruit detector built on top using OpenCV contour detection |
| [`SuperizedLearning/`](SuperizedLearning) | A spam email classifier using scikit-learn's `CountVectorizer` + `MultinomialNB` — the one place in this repo that leans on a library, kept as a point of comparison against the from-scratch models above |

### Linear & Logistic Regression

Both live under their own `*-Custom` sub-project with the same shape: a synthetic data generator, a preprocessing step, the model itself, and a metrics module (MAE/MSE/RMSE/R² for regression, Accuracy/Precision/Recall/F1/Log Loss for classification). Sample results are checked in under `outputs/`.

```bash
cd LinearRegression/Linear-Regression-Custom   # or LogisticRegression/Logistic-Regression-Custom
pip install numpy pandas matplotlib
python main.py
```

### ScenarioML — Student Support Triage

Three different problems, three different model families, one dataset: predicting how many support requests a student will file in the next 14 days (Poisson Regression), whether they need high-risk intervention (Perceptron), and what their dominant issue type is (Naive Bayes).

```bash
cd ScenarioML/Scenario-ML-Models-Custom
pip install numpy pandas matplotlib
python main.py
```

### Fruit SVM

A from-scratch Support Vector Machine — both a linear version and a kernel version (RBF, polynomial) — trained on HOG, LBP, and color-histogram features extracted from fruit images (apple, banana, orange, mango, grapes, strawberry). `detect_multiple_fruits.py` goes a step further: it uses OpenCV contour detection (Otsu thresholding) to find multiple fruits in a single image and classifies each one.

```bash
cd fruit_svm_project
python detect_multiple_fruits.py <image_path>
```

Sample results — training curves, calibration analysis, and multi-fruit detections — are in [`fruit_svm_project/results/`](fruit_svm_project/results).

### Spam Detector

A short, deliberately simple classifier (`CountVectorizer` + `MultinomialNB`) that labels an email as spam or not, included as a baseline next to the from-scratch models above.

```bash
cd SuperizedLearning
pip install scikit-learn
python spam_detector.py
```

## Why this repo exists

Most of my other projects are shipped, deployed apps. This one isn't meant to be deployed — it's where I rebuild the algorithm first, so that when I do reach for scikit-learn or TensorFlow elsewhere, I actually know what's happening inside the box.

---
More of my work: [github.com/huzaifashamsi05](https://github.com/huzaifashamsi05) · [Portfolio](https://portfolio-showcase-api-server-gilt.vercel.app)
