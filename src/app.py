import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import cv2
import os
from PIL import Image
# Set page config
st.set_page_config(page_title="InfraGuard Dashboard", page_icon="🛡️", layout="wide")

# Custom CSS for a better look
st.markdown("""
    <style>
    .main-header {
        font-size: 40px;
        color: #4CAF50;
        text-align: center;
        margin-bottom: 20px;
    }
    .sub-header {
        font-size: 24px;
        color: #FF9800;
        margin-top: 20px;
    }
    </style>
""", unsafe_allow_html=True)

st.markdown('<div class="main-header">InfraGuard: System Anomaly Detection & Reporting</div>', unsafe_allow_html=True)

st.sidebar.title("🛡️ InfraGuard Settings")
st.sidebar.info("Upload your system logs (CSV) to analyze anomalies, train Machine Learning models, and generate insights.")

uploaded_file = st.sidebar.file_uploader("Upload structured_log.csv", type=['csv'])

if uploaded_file is not None:
    st.success("File successfully uploaded!")
    
    # --- 1. Data Loading & Cleaning ---
    st.markdown('<div class="sub-header">1. Data Loading & Cleaning</div>', unsafe_allow_html=True)
    
    df = pd.read_csv(uploaded_file)
    original_shape = df.shape
    
    # Cleaning
    missing_before = df.isnull().sum().sum()
    df.fillna(df.mean(numeric_only=True), inplace=True)
    duplicates_before = df.duplicated().sum()
    df.drop_duplicates(inplace=True)
    
    col1, col2 = st.columns(2)
    with col1:
        st.write(f"**Original Rows:** {original_shape[0]}")
        st.write(f"**Cleaned Rows:** {df.shape[0]}")
    with col2:
        st.write(f"**Missing Values Handled:** {missing_before}")
        st.write(f"**Duplicates Removed:** {duplicates_before}")
        
    st.write("### Data Preview")
    st.dataframe(df.head())
    
    if 'Label' not in df.columns:
        st.error("The uploaded CSV must contain a 'Label' column (0 for Normal, 1 for Anomaly).")
    else:
        # --- 2. Exploratory Data Analysis (EDA) ---
        st.markdown('<div class="sub-header">2. Exploratory Data Analysis (EDA)</div>', unsafe_allow_html=True)
        
        st.write("Visualizing the distribution of anomalies, feature correlations, and CPU usage impacts.")
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        # Class Distribution
        sns.countplot(x='Label', data=df, ax=axes[0], palette="Set2")
        axes[0].set_title('Class Distribution (0: Normal, 1: Anomaly)')
        
        # Feature Correlation Heatmap
        sns.heatmap(df.select_dtypes(include=np.number).corr(), annot=True, cmap='coolwarm', fmt=".2f", ax=axes[1])
        axes[1].set_title('Feature Correlation')
        
        # Target vs Feature (Boxplot)
        if 'CPU_Usage' in df.columns:
            sns.boxplot(x='Label', y='CPU_Usage', data=df, ax=axes[2], palette="Set2")
            axes[2].set_title('CPU Usage by Class')
        else:
            axes[2].set_visible(False)
            
        plt.tight_layout()
        st.pyplot(fig)
        
        # --- 3. Machine Learning Training & Evaluation ---
        st.markdown('<div class="sub-header">3. Machine Learning Training & Evaluation</div>', unsafe_allow_html=True)
        
        features = ['CPU_Usage', 'Memory_Usage', 'Request_Count', 'Error_Rate']
        
        # Check if all required features exist
        missing_features = [f for f in features if f not in df.columns]
        if missing_features:
            st.error(f"Missing required features in the dataset: {missing_features}")
        else:
            X = df[features]
            y = df['Label']
            
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
            
            with st.spinner('Training Machine Learning Models...'):
                # Train Models
                lr = LogisticRegression()
                lr.fit(X_train, y_train)
                
                rf = RandomForestClassifier(n_estimators=100, random_state=42)
                rf.fit(X_train, y_train)
                
                models = {'LogisticRegression': lr, 'RandomForest': rf}
                results = {}
                
                st.write(f"**Training Set Size:** {X_train.shape[0]} | **Test Set Size:** {X_test.shape[0]}")
                
                # Evaluate Models
                for name, model in models.items():
                    y_pred = model.predict(X_test)
                    acc = accuracy_score(y_test, y_pred)
                    prec = precision_score(y_test, y_pred, zero_division=0)
                    rec = recall_score(y_test, y_pred, zero_division=0)
                    f1 = f1_score(y_test, y_pred, zero_division=0)
                    
                    results[name] = {
                        'Accuracy': acc,
                        'Precision': prec,
                        'Recall': rec,
                        'F1 Score': f1
                    }
                
                # Display Results
                res_df = pd.DataFrame(results).T
                st.write("### Model Performance Comparison")
                st.dataframe(res_df.style.highlight_max(axis=0, color='lightgreen'))
                
                # --- 4. Automated System Insights ---
                st.markdown('<div class="sub-header">4. Automated System Insights</div>', unsafe_allow_html=True)
                
                best_model_name = res_df['Accuracy'].idxmax()
                best_acc = res_df.loc[best_model_name, 'Accuracy']
                total_anomalies = df['Label'].sum()
                
                insight = f"""
### 📊 INFRAGUARD: AUTOMATED PERFORMANCE REPORT

**1. MODEL PERFORMANCE SUMMARY**
The system achieved a high predictive accuracy of **{best_acc:.2%}** using the **{best_model_name}** algorithm. 
This indicates robust detection capabilities for system anomalies.

**2. RISK ASSESSMENT**
A total of **{total_anomalies} anomalies** were flagged in the dataset. 
Analysis suggests that CPU usage spikes or high Error Rates are primary indicators of instability. 
Immediate attention to resource allocation during peak hours is recommended.

**3. RECOMMENDATIONS**
- Implement real-time monitoring for CPU thresholds > 80%.
- Investigate the root cause of the specific {total_anomalies} incidents.
- Continue retraining the model with new log data to maintain accuracy.
                """
                
                st.info(insight)
                
                # --- 5. Computer Vision (Image Anomaly Detection) ---
                st.markdown('<div class="sub-header">5. Computer Vision (Image Anomaly Detection)</div>', unsafe_allow_html=True)
                st.write("Upload a system snapshot or related image to perform Canny Edge Detection (useful for visual anomaly identification).")
                
                cv_source = st.radio("Choose Image Source:", ["Upload an Image", "Use Sample Image (from data/images)"])
                
                img_to_process = None
                
                if cv_source == "Upload an Image":
                    uploaded_img = st.file_uploader("Upload an Image", type=['png', 'jpg', 'jpeg'])
                    if uploaded_img is not None:
                        # Convert uploaded file to OpenCV format
                        file_bytes = np.asarray(bytearray(uploaded_img.read()), dtype=np.uint8)
                        img_to_process = cv2.imdecode(file_bytes, 1)
                else:
                    sample_dir = "data/images"
                    if os.path.exists(sample_dir) and os.listdir(sample_dir):
                        sample_files = [f for f in os.listdir(sample_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
                        if sample_files:
                            selected_sample = st.selectbox("Select a sample image:", sample_files)
                            img_path = os.path.join(sample_dir, selected_sample)
                            img_to_process = cv2.imread(img_path)
                        else:
                            st.warning("No valid images found in data/images.")
                    else:
                        st.warning("Sample directory (data/images) not found or is empty.")
                        
                if img_to_process is not None:
                    # 1. Resize for consistent display
                    resized = cv2.resize(img_to_process, (256, 256))
                    
                    # 2. Convert to Grayscale
                    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
                    
                    # 3. Canny Edge Detection
                    edges = cv2.Canny(gray, 100, 200)
                    
                    st.write("### Computer Vision Processing Pipeline")
                    cv_col1, cv_col2, cv_col3 = st.columns(3)
                    
                    with cv_col1:
                        st.image(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB), caption="Original (Resized)", use_container_width=True)
                    with cv_col2:
                        st.image(gray, caption="Grayscale", use_container_width=True)
                    with cv_col3:
                        st.image(edges, caption="Canny Edges", use_container_width=True)
                        
                    st.success("Image processed successfully!")
else:
    st.write("### Welcome to InfraGuard Dashboard!")
    st.write("Please upload a `structured_log.csv` file from the sidebar to begin the analysis.")
    st.info("You can use the data from the `data/` folder of this project.")
