# InfraGuard: System Anomaly Detection & Reporting

A comprehensive mini-project demonstrating practical implementation of Data Science, Machine Learning, Deep Learning (CNN), Computer Vision, and Generative AI concepts.

## 📌 System Overview
This project builds a pipeline to detect anomalies in system logs and classify images, followed by automated insight generation.

### Architecture Flow
1. **Data Science**: Load structured logs -> Clean Data -> Perform EDA.
2. **Machine Learning**: Train Logistic Regression & Random Forest -> Evaluate Models.
3. **Deep Learning**: Train a lightweight CNN on image data.
4. **Computer Vision**: Preprocess images using Open CV (Canny Edge Detection).
5. **Automated Insights**: Generate comprehensive system reports.

## 🚀 How to Run

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Setup Data**:
   The project includes a setup script to generate mock data.
   ```bash
   python setup_project.py
   ```
3. **Run the Project Pipeline**:
   ```bash
   python src/project_pipeline.py
   ```
   *This script executes the entire pipeline and saves outputs to `models/` and `notebooks/`.*

## 📂 Project Structure
- `data/`: Contains `structured_log.csv` and `images/`.
- `notebooks/`: Stores generated plots (`eda_summary.png`, `cv_processing.png`) and reports (`automated_system_report.txt`).
- `src/`: Source code (`project_pipeline.py`).
- `models/`: Saved models (`simple_cnn.h5`, `model_comparison.csv`).

