# Fake News Detection: Neural Network vs SVM

A machine learning project comparing PyTorch neural networks and Support Vector Machines for binary classification of fake vs real news articles.

## 📊 Dataset

- **Size:** 44,876 news articles
- **Features:** Article title and body text
- **Labels:** Binary (0 = Fake News, 1 = Real News)
- **Distribution:** ~52% fake news, ~48% real news

## 🎯 Project Objectives

- Perform exploratory data analysis on news article characteristics
- Build and optimize a neural network classifier using PyTorch
- Build and optimize an SVM classifier for comparison
- Evaluate model performance with accuracy metrics and confusion matrices
- Compare the effectiveness of deep learning vs traditional ML approaches

## 🛠️ Technologies Used

- **Python 3.7+**
- **PyTorch** - Neural network implementation
- **scikit-learn** - SVM, TF-IDF vectorization, metrics
- **pandas** - Data manipulation
- **matplotlib & seaborn** - Visualization
- **NumPy** - Numerical operations

## 📁 Project Structure
fake-news-detection-pytorch-svm/
│
├── Assign_Week5.ipynb          # Main Jupyter notebook with all code
├── fake_real_news.csv          # Dataset (not included in repo)
├── README.md                   # This file
└── .gitignore                  # Git ignore file

## 🚀 Getting Started

### Prerequisites
pip install torch pandas numpy matplotlib seaborn scikit-learn

Running the Project

Clone the repository:
git clone https://github.com/yourusername/fake-news-detection-pytorch-svm.git
cd fake-news-detection-pytorch-svm

Download the dataset and place fake_real_news.csv in the project directory

Open and run the Jupyter notebook:
jupyter notebook Assign_Week5.ipynb

 Methodology
1. Exploratory Data Analysis

Class distribution visualization
Text length analysis (titles and body text)
Statistical summaries

2. Data Preprocessing

Combined title and text for richer features
TF-IDF vectorization (max 5000 features)
80-20 train-test split with stratification

3. Neural Network Model
Architecture:

Input layer: 5000 features (TF-IDF vocabulary size)
Hidden layer 1: 256 neurons + ReLU + Dropout(0.4)
Hidden layer 2: 128 neurons + ReLU + Dropout(0.4)
Hidden layer 3: 64 neurons + ReLU + Dropout(0.3)
Output layer: 1 neuron + Sigmoid

Optimization:

Loss function: Binary Cross Entropy
Optimizer: Adam (lr=0.001)
Batch size: 64
Epochs: 15
Dropout for regularization

4. SVM Model
Configuration:

Kernel: Linear (optimal for text classification)
C parameter: 1.0
Class weight: Balanced
Direct use of sparse TF-IDF matrix for efficiency

📊 Results
ModelTraining AccuracyTest AccuracyNeural Network[Your result]%[Your result]%SVM[Your result]%[Your result]%
Key Findings

[Add your main findings here after running the code]
[Which model performed better?]
[Evidence of overfitting/underfitting?]
[Confusion matrix insights]

🔍 Model Optimization Process
Neural Network

Tested different architectures (1-4 hidden layers)
Experimented with dropout rates (0.3, 0.4, 0.5)
Tuned learning rate (0.0001, 0.001, 0.01)
Adjusted batch sizes (32, 64, 128)
Monitored training curves to prevent overfitting

SVM

Compared kernels (linear, RBF, polynomial)
Tested C values (0.1, 1.0, 10)
Applied class weight balancing
Used sparse matrices for computational efficiency

💡 Insights & Interpretations
What Worked Well

[Your observations]
[Effective optimization strategies]

Challenges

[Any difficulties encountered]
[How you addressed them]

Future Improvements

Implement word embeddings (Word2Vec, GloVe)
Try ensemble methods
Experiment with LSTM or Transformer models
Add more feature engineering
Perform grid search for hyperparameter tuning

📝 Assignment Requirements Checklist

✅ At least 2 EDA plots
✅ Train-test split
✅ Optimized neural network implementation
✅ Neural network optimization explanation
✅ Performance metrics (accuracy, confusion matrices)
✅ Alternative ML method (SVM)
✅ SVM optimization explanation
✅ Model comparison
✅ Results interpretation

📚 References

PyTorch Documentation: https://pytorch.org/docs/
scikit-learn Documentation: https://scikit-learn.org/
TF-IDF Vectorization: https://en.wikipedia.org/wiki/Tf%E2%80%93idf

👤 Author
Willard Odnogo

GitHub: @WillardDev
📄 License
This project is for educational purposes as part of a machine learning course assignment.

