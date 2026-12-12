
# Forest Cover Type Classification with Apache Spark

An end-to-end multiclass machine learning project for predicting forest cover types using the UCI Covertype dataset and Apache Spark MLlib.

This project was developed as a team project for the Big Data Analytics course at Hanoi University of Industry (HaUI).

## Key Results

- Processed 581,012 records with 54 input features and 7 target classes.
- Built and evaluated Logistic Regression, Decision Tree, and Random Forest models.
- Optimized Random Forest using Spark CrossValidator with 3-fold cross-validation and grid search.
- Achieved 78.90% test accuracy and 64.64% Macro F1-score with the tuned Random Forest.
- Conducted a training time and memory usage benchmark between Spark MLlib and Scikit-learn.
- Developed an inference demo using the trained Random Forest model.

## Dataset

The project uses the [UCI Covertype Dataset](https://archive.ics.uci.edu/dataset/31/covertype), which contains cartographic and environmental information for predicting forest cover types.

| Property | Description |
|---|---|
| Number of samples | 581,012 |
| Numerical features | 10 |
| Wilderness area features | 4 |
| Soil type features | 40 |
| Total input features | 54 |
| Target variable | Cover_Type |
| Number of classes | 7 |
| Missing values | None |

### Forest Cover Types

| Class | Forest Cover Type |
|---|---|
| 1 | Spruce/Fir |
| 2 | Lodgepole Pine |
| 3 | Ponderosa Pine |
| 4 | Cottonwood/Willow |
| 5 | Aspen |
| 6 | Douglas-fir |
| 7 | Krummholz |

The dataset has an imbalanced class distribution. Macro F1-score is therefore used as the primary metric for hyperparameter selection.

## Technology Stack

- **Python:** Core programming language
- **Apache Spark / PySpark:** Data processing and analysis
- **Spark SQL:** SQL-based exploratory data analysis
- **Spark MLlib:** Machine learning and cross-validation
- **Pandas and NumPy:** Data manipulation and numerical computation
- **Scikit-learn:** Model evaluation and performance benchmarking
- **Matplotlib and Seaborn:** Data visualization
- **psutil:** Memory usage monitoring
- **Jupyter Notebook and VS Code:** Development environment

## Project Structure

```text
Forest-Cover-Classification/
├── data/
│   ├── raw/
│   └── processed/
├── models/
├── notebooks/
│   ├── 01_data_collection.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_preprocessing.ipynb
│   ├── 04_model_training.ipynb
│   ├── 05_cross_validation.ipynb
│   ├── 06_evaluation.ipynb
│   ├── 07_bigdata_benchmark.ipynb
│   └── 08_demo.ipynb
├── results/
│   ├── initial_model_results.csv
│   ├── cv_results.csv
│   ├── cv_summary.csv
│   ├── final_model_results.csv
│   ├── classification_report.csv
│   ├── feature_importance.csv
│   ├── training_benchmark.csv
│   └── training_benchmark_summary.csv
├── .gitignore
├── requirements.txt
└── README.md
```

Datasets, trained models, and the local Python virtual environment are excluded from version control. Experimental results are included as CSV files.

## Methodology

### 1. Data Collection

- Download the original dataset from the UCI Machine Learning Repository.
- Extract the compressed data file.
- Load the dataset into a Spark DataFrame using an explicit schema.

### 2. Exploratory Data Analysis

- Analyze descriptive statistics and class distributions.
- Visualize numerical feature distributions and correlations.
- Analyze wilderness areas and soil types using Spark SQL.

### 3. Data Preprocessing

- Check missing values, duplicate records, and invalid values.
- Validate binary features and one-hot encoded feature groups.
- Convert target labels from 1–7 to 0–6.
- Perform a stratified 80/20 train-test split.
- Assemble 54 input features using VectorAssembler.
- Save the processed datasets in Parquet format.

| Dataset | Number of samples |
|---|---:|
| Training set | 464,807 |
| Test set | 116,205 |
| Total | 581,012 |

All 54 input features are retained.

### 4. Initial Model Training

Three classification algorithms are implemented using Spark MLlib:

- Logistic Regression
- Decision Tree
- Random Forest

The training set is further divided into training and validation subsets for initial model comparison.

After validation, the three initial model configurations are retrained on the full training set and saved for final evaluation.

### 5. Cross-Validation and Hyperparameter Tuning

Random Forest is optimized using Spark CrossValidator and ParamGridBuilder.

| Parameter | Configuration |
|---|---|
| Number of trees | 20, 50 |
| Maximum depth | 10, 15 |
| Number of folds | 3 |
| Number of combinations | 4 |
| Evaluation metric | Macro F1-score |
| Random seed | 42 |

A custom Macro F1 evaluator is implemented to give equal importance to all seven classes during hyperparameter selection.

Cross-validation is performed on the training set without using the test set for hyperparameter tuning.

The best model is automatically retrained on the full training set.

### 6. Model Evaluation

Four model configurations are evaluated on the same test set:

- Logistic Regression
- Decision Tree
- Random Forest Initial
- Random Forest Tuned

Evaluation includes:

- Accuracy
- Macro Precision
- Macro Recall
- Macro F1-score
- Weighted F1-score
- Macro ROC-AUC (One-vs-Rest)
- Macro Average Precision (AP)
- Classification report
- Confusion matrix
- Feature importance

### 7. Big Data Performance Benchmark

Random Forest training performance is compared between Spark MLlib and Scikit-learn using the same training records and comparable hyperparameters.

Training time and incremental peak memory usage are measured over three runs after warm-up.

### 8. Inference Demo

The tuned Random Forest model is loaded without retraining.

The demo selects one test sample from each forest cover type, displays the predicted class and its probability, and visualizes the class probability distribution for a selected sample.

## Experimental Results

### Model Performance on the Test Set

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | Macro ROC-AUC | Macro AP |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7237 | 0.5778 | 0.4976 | 0.5168 | 0.7133 | 0.9373 | 0.6064 |
| Decision Tree | 0.7767 | 0.7703 | 0.5928 | 0.6332 | 0.7675 | 0.9427 | 0.6509 |
| Random Forest Initial | 0.7434 | 0.6910 | 0.4583 | 0.4826 | 0.7244 | 0.9446 | 0.6921 |
| **Random Forest Tuned** | **0.7890** | **0.8565** | **0.6006** | **0.6464** | **0.7798** | **0.9671** | **0.8244** |

The tuned Random Forest achieved the highest scores across all seven reported evaluation metrics.

Compared with the initial Random Forest, its test Macro F1-score improved by 16.38 percentage points.

Full results: [final_model_results.csv](results/final_model_results.csv).

### Cross-Validation Results

| Number of Trees | Maximum Depth | Mean CV Macro F1 |
|---:|---:|---:|
| 20 | 10 | 0.490010 |
| 50 | 10 | 0.492816 |
| 20 | 15 | 0.646491 |
| **50** | **15** | **0.657735** |

Best hyperparameter configuration:

- Number of trees: 50
- Maximum depth: 15
- Maximum bins: 32
- Impurity: Gini
- Mean CV Macro F1-score: 0.657735

Total cross-validation and final refitting time: approximately 382.53 seconds.

Full results: [cv_results.csv](results/cv_results.csv).

### Feature Importance

The five most important features identified by the tuned Random Forest are:

| Feature | Importance |
|---|---:|
| Elevation | 0.3565 |
| Wilderness_Area4 | 0.0863 |
| Horizontal_Distance_To_Roadways | 0.0629 |
| Horizontal_Distance_To_Fire_Points | 0.0503 |
| Soil_Type22 | 0.0370 |

Elevation has the highest feature importance in the trained model. These scores describe model-based feature importance rather than causal relationships.

Full results: [feature_importance.csv](results/feature_importance.csv).

### Big Data Benchmark

The benchmark uses 464,807 training records with 54 input features.

Both implementations use 20 trees, a maximum depth of 10, Gini impurity, square-root feature sampling, and four local execution threads or workers.

| Framework | Mean Training Time (s) | Mean Incremental Peak RSS (MiB) |
|---|---:|---:|
| Spark MLlib | 13.1833 | 107.9466 |
| Scikit-learn | 4.8164 | 92.5039 |

Scikit-learn achieved a shorter training time and lower measured incremental peak memory usage in this experiment.

Spark was executed in local mode on a single machine, not on a distributed multi-node cluster. The results do not establish how either implementation would scale to larger datasets or distributed environments.

The benchmark excludes data preparation and Spark initialization time. The memory metric represents the measured increase in peak resident memory relative to the pre-training baseline, not total memory consumption.

The two Random Forest implementations also differ internally, so their training workloads are comparable but not identical.

Full results: [training_benchmark_summary.csv](results/training_benchmark_summary.csv).

## Getting Started

### Prerequisites

The project was developed and executed using the following environment:

| Component | Configuration |
|---|---|
| Operating system | Windows |
| Python | 3.13.10 |
| Java JDK | 21.0.10 |
| PySpark | 4.0.3 |
| RAM | 16 GB |
| IDE | Visual Studio Code |
| Spark master | local[4] |
| Spark driver memory | 4 GB |
| Spark SQL shuffle partitions | 16 |

Install Python, Java JDK, and VS Code with the Python and Jupyter extensions before proceeding.

Ensure that JAVA_HOME points to your Java JDK installation and that Java is available from your terminal.

Verify the environment:

```powershell
python --version
java -version
```

### 1. Download the Repository

Clone or download this repository from GitHub.

Open the Forest-Cover-Classification directory in VS Code.

### 2. Create a Virtual Environment

Run the following commands in PowerShell from the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks the activation script, allow script execution for the current terminal session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```powershell
python -m pip install -r requirements.txt
python -m pip check
```

Select the Python interpreter from:

```text
.venv/Scripts/python.exe
```

Use the same environment as the kernel for all Jupyter Notebooks.

### 4. Configure Project Paths

The notebooks currently use absolute Windows paths.

Replace the original project root:

```text
D:\school\ki7\BigData\Forest-Cover-Classification
```

with the location of your cloned repository in all eight notebooks.

In particular, check the following path variables:

| Notebook | Path variables |
|---|---|
| 01 | RAW_DIR |
| 02 | DATA_PATH |
| 03 | DATA_PATH, train_path, test_path |
| 04 | project_path |
| 05 | project_dir, model_path, results_dir |
| 06 | project_path |
| 07 | project_path |
| 08 | project_path |

Keep the existing data, model, and results subdirectory names.

Ensure that these directories exist:

```text
data/raw/
data/processed/
models/
results/
```

### 5. Run the Notebooks

For a fresh setup, execute the notebooks sequentially:

| Order | Notebook | Purpose |
|---|---|---|
| 01 | Data Collection | Download and load the dataset |
| 02 | EDA | Explore and visualize the data |
| 03 | Preprocessing | Generate training and test Parquet files |
| 04 | Model Training | Train and save the initial models |
| 05 | Cross-Validation | Optimize and save Random Forest |
| 06 | Evaluation | Evaluate the four saved models |
| 07 | Big Data Benchmark | Compare training performance |
| 08 | Demo | Demonstrate model inference |

Run all cells in each notebook before proceeding to the next one. Use a fresh kernel when starting another notebook.

Notebook 01 requires an internet connection for the initial dataset download.

Notebook 05 may take several minutes because it performs multiple model training runs.

### Generated Artifacts

The following data and model artifacts are generated locally:

```text
data/raw/covtype.data.gz
data/raw/covtype.data
data/processed/train.parquet/
data/processed/test.parquet/

models/logistic_regression/
models/decision_tree/
models/random_forest_initial/
models/random_forest_tuned/
```

These artifacts are not included in the GitHub repository.

### Reusing Existing Artifacts

If both processed Parquet datasets already exist, Notebook 03 preserves them rather than overwriting them.

If only one of the two datasets exists, the notebook raises an error to prevent an inconsistent train-test pair.

Notebooks 04 and 05 overwrite their corresponding saved models when rerun. Back up existing artifacts before retraining if they need to be preserved.

Notebook 06 can be executed directly when the test dataset and all four trained models are available.

Notebook 08 requires only the processed test dataset and the tuned Random Forest model. No retraining is required.

The recorded results were produced in the development environment described above. A complete reproduction in a newly created environment has not yet been independently verified.

## Limitations

- The dataset has an imbalanced class distribution, and some minority classes remain difficult to classify.
- No resampling or class-weighting techniques are applied.
- Hyperparameter tuning is limited to four combinations due to computational constraints.
- Spark runs in local mode; distributed cluster performance has not been evaluated.
- Benchmark measurements depend on hardware, software configuration, and runtime memory behavior.
- The test set was previously inspected during project development, although it was not used for hyperparameter tuning in the finalized workflow.
- Random splitting within the same dataset does not establish generalization to unseen geographical regions.
- The inference demo contains only seven selected test samples and is not representative of overall model accuracy.

## References

- [UCI Machine Learning Repository — Covertype Dataset](https://archive.ics.uci.edu/dataset/31/covertype)
- [Apache Spark Documentation](https://spark.apache.org/docs/latest/)
- [Spark MLlib Guide](https://spark.apache.org/docs/latest/ml-guide.html)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)

## Project Information

- Course: Big Data Analytics
- Institution: Hanoi University of Industry
- Topic: Large-scale Forest Cover Type Classification
- Project type: Academic team project
- Team size: 4 members
- Year: 2026
