================================================================================
Data Augmentation Techniques Comparison for Tabular Data
================================================================================

This project compares data augmentation techniques (SMOTE, ADASYN, CTGAN) on
imbalanced tabular datasets using multiple classifiers (Logistic Regression,
Random Forest, XGBoost) across different imbalance ratios (1:10, 1:100, 1:1000).

Two datasets are used:
  - Breast Cancer Diagnosis (Breast_Cancer.csv)
  - Credit Card Fraud Detection (creditcard.csv)

================================================================================
PROJECT STRUCTURE
================================================================================

thesis2/
|-- config.py                        # Classifier and augmentation configurations
|-- utils/
|   |-- __init__.py
|   |-- data_utils.py                # Dataset loading, imbalancing, preprocessing
|   |-- augmentation.py              # SMOTE, ADASYN, CTGAN augmentation logic
|   |-- evaluation.py                # Model training and evaluation pipeline
|   |-- results_io.py                # Comparison tables and Excel export
|   |-- visualization.py             # PR curves, F1 delta charts, metric plots
|-- breast_cancer_experiment.py      # Main script for breast cancer experiments
|-- creditcard_experiment.py         # Main script for credit card experiments
|-- Breast_Cancer.csv                # Breast cancer dataset (place in root)
|-- creditcard.csv                   # Credit card dataset (place in root)
|-- requirements.txt                 # Python dependencies
|-- .gitignore
|-- README.txt                       # This file

================================================================================
SETUP (LOCAL)
================================================================================

1. Make sure Python 3.8+ is installed.

2. (Recommended) Create a virtual environment:

       python -m venv venv
       source venv/bin/activate        # macOS/Linux
       venv\Scripts\activate           # Windows

3. Install dependencies:

       pip install -r requirements.txt

4. Place the dataset CSV files in the project root directory:
       - Breast_Cancer.csv
       - creditcard.csv

================================================================================
SETUP (GOOGLE COLAB)
================================================================================

1. Open Google Colab: https://colab.research.google.com

2. Clone the repository (run in a Colab cell):

       !git clone https://github.com/<your-username>/<your-repo-name>.git
       %cd <your-repo-name>

3. Install dependencies:

       !pip install -r requirements.txt

4. Upload the dataset CSV files. Two options:

   Option A - Upload directly (small files):
       From the Colab left sidebar, click the folder icon, then click
       the upload button to upload Breast_Cancer.csv and creditcard.csv
       into the project root folder.

   Option B - Upload to Google Drive (recommended for large files):
       a. Upload CSV files to your Google Drive.
       b. Mount Drive in Colab:

              from google.colab import drive
              drive.mount('/content/drive')

       c. Copy files to the project directory:

              !cp /content/drive/MyDrive/Breast_Cancer.csv .
              !cp /content/drive/MyDrive/creditcard.csv .

5. Run the experiments (see next section).

   NOTE: Colab provides free GPU/TPU, but these experiments are
   CPU-based. A standard Colab runtime is sufficient.

================================================================================
RUNNING THE EXPERIMENTS
================================================================================

Run each experiment independently:

  Local:
    python breast_cancer_experiment.py
    python creditcard_experiment.py

  Google Colab (run in separate cells):
    !python breast_cancer_experiment.py
    !python creditcard_experiment.py

Each script will:
  1. Load the dataset and display class distribution
  2. Create imbalanced versions at 1:10, 1:100, 1:1000 ratios
     (saved under imbalanced_datasets/)
  3. Train baseline models (no augmentation)
  4. Train models with SMOTE, ADASYN, CTGAN augmentation
     (two parameter variations: V1_Default and V2_Tuned)
  5. Print comparison tables to the console
  6. Save results to Excel files under results/
  7. Generate plots under results/plots/:
     - Precision-Recall (PR) curves per ratio and variation
     - F1 delta bar charts showing improvement over baseline
     - Metrics comparison bar charts (F1, Precision, Recall, AUC-ROC)

================================================================================
OUTPUT FILES
================================================================================

After running, the following directories are created:

imbalanced_datasets/
    breast_cancer_1_10.csv
    breast_cancer_1_100.csv
    breast_cancer_1_1000.csv
    creditcard_1_10.csv
    creditcard_1_100.csv
    creditcard_1_1000.csv

results/
    breast_cancer_results.xlsx        # Excel with comparison tables per ratio
    creditcard_results.xlsx
    breast_cancer_config.json         # Experiment configuration
    creditcard_config.json
    plots/
        *_pr_curves_*.png             # Precision-Recall curves
        *_f1_delta_*.png              # F1 improvement over baseline
        *_metrics_*.png               # Full metrics comparison

================================================================================
DOWNLOADING RESULTS FROM COLAB
================================================================================

After experiments finish, download the output files from Colab:

  Option A - Download individual files:
      from google.colab import files
      files.download('results/breast_cancer_results.xlsx')
      files.download('results/plots/Breast Cancer_f1_delta_V1_Default.png')

  Option B - Zip and download everything at once:
      !zip -r results.zip results/
      from google.colab import files
      files.download('results.zip')

  Option C - Copy to Google Drive:
      !cp -r results/ /content/drive/MyDrive/thesis_results/

================================================================================
NOTES
================================================================================

- CTGAN training can be slow, especially at higher imbalance ratios.
- The credit card dataset is large (~150MB). The experiment creates smaller
  imbalanced subsets for each ratio.
- All random seeds are fixed (42) for reproducibility.
- Two augmentation parameter variations are tested:
    V1_Default: Standard/default parameters
    V2_Tuned:   Adjusted parameters (lower k, different sampling strategy)
