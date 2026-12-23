# 📧 Email Spam Detection Using Deep Learning

[![Live Demo](https://img.shields.io/badge/🚀%20Live%20Demo-View%20App-success?style=for-the-badge)](https://fresh-fruits-classification-8vnwfrcvqwiep32ngrcbm9.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Built%20with-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)


## 🚀 Project Overview

This project focuses on building an **Email Spam Detection System using Deep Learning and Natural Language Processing (NLP)**.

The main objective is to classify emails into two categories:

- **Spam:** Unwanted, promotional, or potentially malicious emails.
- **Ham:** Genuine and legitimate emails.

In this project, I implemented and compared three different Recurrent Neural Network (RNN) architectures using TensorFlow and Keras:

1. Simple RNN
2. Long Short-Term Memory (LSTM)
3. Gated Recurrent Unit (GRU)

All three models were trained and evaluated on the same dataset to understand their performance and determine which architecture provides the best classification accuracy.

## 🎯 Project Objectives

- Understand and implement Sequential Models in Deep Learning.
- Perform text preprocessing using NLP techniques.
- Convert textual data into numerical sequences using Tokenization.
- Apply Word Embeddings to represent textual information.
- Build SimpleRNN, LSTM, and GRU architectures.
- Compare the performance of different deep learning models.
- Evaluate models using Accuracy, Precision, Recall, F1-Score, and Confusion Matrix.
- Identify the best-performing architecture based on experimental results.

## 🛠️ Technologies & Libraries Used

| Technology | Purpose |
|---|---|
| Python | Programming Language |
| TensorFlow | Deep Learning Framework |
| Keras | Building Sequential Models |
| NumPy | Numerical Operations |
| Pandas | Data Manipulation |
| Matplotlib | Data Visualization |
| Seaborn | Statistical Visualization |
| NLTK | Natural Language Processing |
| Scikit-learn | Model Evaluation and Dataset Splitting |
| Pickle | Saving Tokenizer and Configuration |

## 📂 Dataset Information

The project uses an email spam classification dataset containing **83,448 email records**.

The dataset consists of two columns:

| Column | Description |
|---|---|
| `label` | Target variable (0 = Ham, 1 = Spam) |
| `text` | Email message content |

### Dataset Distribution

- Total Records: 83,448
- Missing Values: 0
- Duplicate Records: 0
- Number of Classes: 2

### Target Labels

- `0` → Ham (Legitimate Email)
- `1` → Spam (Unwanted Email)

The dataset was divided into training and testing sets using an 80:20 ratio.

- Training Samples: 66,758
- Testing Samples: 16,690

## 🔄 Project Workflow

The complete project follows these steps:

1. Data Collection and Loading
2. Exploratory Data Analysis (EDA)
3. Text Preprocessing
4. Tokenization
5. Sequence Padding
6. Word Embedding
7. Model Building
8. Model Training
9. Model Evaluation
10. Model Comparison
11. Saving the Best Model

## 🧹 Data Preprocessing

Before feeding the email text into the neural networks, several NLP preprocessing techniques were applied.

**1. Lowercasing**

Converted all email text into lowercase to maintain consistency.

**2. Removing Special Characters**

Removed punctuation and special characters from the email messages.

**3. Stopword Removal**

Removed commonly occurring English words using the NLTK stopwords corpus.

**4. Tokenization**

Converted email messages into individual words using NLTK's `word_tokenize()`.

**5. Removing Hyperlinks**

Removed URLs from email messages using Regular Expressions.

**6. Tokenizer**

Used Keras Tokenizer to convert words into numerical sequences.

- Maximum Vocabulary Size: 5,000

**7. Sequence Padding**

Applied padding to make all input sequences equal in length.

- Maximum Sequence Length: 500
- Padding Type: Post Padding

## 🧠 Deep Learning Model Architectures

Three different Sequential Models were implemented using TensorFlow/Keras.

### 1. Simple RNN

Simple Recurrent Neural Network processes sequential information by maintaining a hidden state that carries information from previous time steps.

**Architecture:**

- Embedding Layer
- SimpleRNN (64 Units)
- Dense Layer (Sigmoid Activation)

### 2. LSTM (Long Short-Term Memory)

LSTM is an advanced RNN architecture designed to capture long-term dependencies in sequential data using memory cells and gating mechanisms.

**Architecture:**

- Embedding Layer
- LSTM (64 Units)
- Dense Layer (Sigmoid Activation)

### 3. GRU (Gated Recurrent Unit)

GRU is a variant of RNN that uses update and reset gates to control information flow. It offers a simpler architecture than LSTM while effectively learning sequential patterns.

**Architecture:**

- Embedding Layer
- GRU (64 Units)
- Dense Layer (Sigmoid Activation)

### Common Training Configuration

| Hyperparameter | Value |
|---|---|
| Vocabulary Size | 5,000 |
| Embedding Dimension | 32 |
| Maximum Sequence Length | 500 |
| Hidden Units | 64 |
| Optimizer | Adam |
| Loss Function | Binary Crossentropy |
| Batch Size | 64 |
| Epochs | 10 |
| Activation Function | Sigmoid |

## 📊 Model Performance Comparison

After training all three models for 10 epochs, their performance was evaluated on the test dataset.

### Accuracy Comparison

| Model | Test Accuracy |
|---|---:|
| Simple RNN | 97.98% |
| LSTM | **98.48%** |
| GRU | 98.48% |

### Classification Performance

All three architectures achieved strong classification performance.

**Simple RNN**
- Accuracy: 97.98%
- Ham F1-Score: 0.98
- Spam F1-Score: 0.98

**LSTM**
- Accuracy: 98.48%
- Ham F1-Score: 0.98
- Spam F1-Score: 0.99

**GRU**
- Accuracy: 98.48%
- Ham F1-Score: 0.98
- Spam F1-Score: 0.99

### 🏆 Final Model Comparison

Based on the experimental results, LSTM achieved the highest test accuracy of approximately **98.484%**, closely followed by GRU at approximately **98.478%**.

The difference between LSTM and GRU is extremely small.

Although LSTM achieved marginally higher accuracy, the GRU model was selected and saved as the deployment model (`GRU_model.keras`).

This comparison demonstrates how different recurrent architectures can achieve similar results while having different internal structures and computational characteristics.

## 📈 Model Evaluation Metrics

The following evaluation metrics were used:

- **Accuracy:** Measures the overall percentage of correctly classified emails.
- **Precision:** Measures how many emails predicted as spam were actually spam.
- **Recall:** Measures how many actual spam emails were correctly detected.
- **F1-Score:** Represents the harmonic mean of precision and recall.
- **Confusion Matrix:** Visualizes correct and incorrect predictions for both classes.

## 💾 Saved Model Files

The trained GRU model and its supporting preprocessing files were saved for future predictions.

| File | Description |
|---|---|
| `GRU_model.keras` | Trained GRU Deep Learning Model |
| `tokenizer.pickle` | Saved Keras Tokenizer |
| `config.pkl` | Model Configuration Parameters |
| `label_mapping.pkl` | Mapping of Numerical Labels to Class Names |

These files allow the trained model to be reused without performing the entire training process again.

## 📁 Project Structure

```text
Email-Spam-Detection/
│
├── Email_Spam_Detection.ipynb
│
├── GRU_model.keras
├── tokenizer.pickle
├── config.pkl
├── label_mapping.pkl
│
├── Dataset/
│   └── combined_data.csv.zip
│
└── README.md
```

## ⚙️ Installation and Setup

**Step 1: Clone the Repository**

```bash
git clone https://github.com/your-username/Email-Spam-Detection.git
```

**Step 2: Navigate to the Project Directory**

```bash
cd Email-Spam-Detection
```

**Step 3: Install Required Libraries**

```bash
pip install numpy pandas matplotlib seaborn nltk scikit-learn tensorflow
```

**Step 4: Open the Jupyter Notebook**

```bash
jupyter notebook
```

Open `Email_Spam_Detection.ipynb` and execute the notebook cells to reproduce the experiments.

**Note:** Update the dataset path in the notebook according to your local environment.

## 🔮 Future Improvements

Some potential improvements for this project include:

- Performing hyperparameter tuning to improve model performance.
- Deploying the trained model using Hugging Face Spaces or other cloud platforms.
- Testing the model on unseen real-world email messages.

## 📚 Key Learnings

Through this project, I gained practical experience in:

- Understanding Sequential Models in Deep Learning.
- Working with Recurrent Neural Networks.
- Understanding the differences between SimpleRNN, LSTM, and GRU.
- Applying NLP preprocessing techniques.
- Implementing Tokenization and Word Embeddings.
- Training and evaluating deep learning models.
- Comparing model performance using multiple evaluation metrics.
- Saving and reusing trained neural network models.
- Deploying the project using streamlit cloud.

## 👨‍💻 Author

**Vishal Bhatti**

B.Tech – Artificial Intelligence and Robotics Engineering




⭐ If you find this project interesting, consider giving this repository a star!

**Built with Python, NLP, and Deep Learning.**
