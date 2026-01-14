# train_models.py
import pandas as pd
import numpy as np
import re
import pickle
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# -----------------------------
# 1. Advanced Model Architecture
# -----------------------------
class AdvancedResumeClassifier(nn.Module):
    """
    Deep Neural Network with:
    - Batch Normalization for stable training
    - Dropout for regularization
    - Multiple hidden layers for complex pattern learning
    """
    def __init__(self, input_dim, output_dim, hidden_dims=[1024, 512, 256, 128], dropout=0.3):
        super(AdvancedResumeClassifier, self).__init__()
        
        layers = []
        prev_dim = input_dim
        
        # Build deep network with batch norm and dropout
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim
        
        # Output layer
        layers.append(nn.Linear(prev_dim, output_dim))
        self.network = nn.Sequential(*layers)
        
        # Initialize weights using Xavier initialization
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        return self.network(x)


# -----------------------------
# 2. Advanced Text Preprocessing
# -----------------------------
def advanced_clean_text(text):
    """Enhanced text cleaning with better preprocessing"""
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    text = re.sub(r'\S+@\S+', '', text)
    text = re.sub(r'[^a-zA-Z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def extract_features_advanced(text):
    """Extract additional features from resume text"""
    features = {}
    features['word_count'] = len(text.split())
    features['char_count'] = len(text)
    features['avg_word_length'] = features['char_count'] / max(features['word_count'], 1)
    skill_keywords = ['python', 'java', 'javascript', 'machine learning', 'deep learning',
                     'sql', 'data', 'analysis', 'project', 'management', 'leadership',
                     'communication', 'teamwork', 'agile', 'scrum', 'aws', 'cloud',
                     'docker', 'kubernetes', 'react', 'angular', 'node', 'api']
    features['skill_count'] = sum(1 for skill in skill_keywords if skill in text.lower())
    return features


# -----------------------------
# 3. Training Pipeline
# -----------------------------
def train_jobfit_model():
    print("=" * 70)
    print("🚀 JOBFITAI 2.0 - ADVANCED TRAINING PIPELINE")
    print("=" * 70)

    # Load datasets
    try:
        jobs_df = pd.read_csv("jobs.csv")
        resumes_df = pd.read_csv("resumes.csv")
        print(f"✓ Loaded {len(resumes_df)} resumes across {resumes_df['Category'].nunique()} categories")
        print(f"✓ Loaded {len(jobs_df)} job descriptions")
    except FileNotFoundError as e:
        print(f"❌ Error: {e}")
        return

    # Clean text
    resumes_df['Resume_clean'] = resumes_df['Resume'].apply(advanced_clean_text)
    jobs_df['Job_Description_clean'] = jobs_df['Job Description'].apply(advanced_clean_text)

    # TF-IDF features
    vectorizer = TfidfVectorizer(max_features=8000, stop_words='english', ngram_range=(1,2), min_df=2, max_df=0.8)
    X_tfidf = vectorizer.fit_transform(resumes_df['Resume_clean']).toarray()

    # Additional features
    additional_features = []
    for text in resumes_df['Resume_clean']:
        feat = extract_features_advanced(text)
        additional_features.append([feat['word_count'], feat['char_count'], feat['avg_word_length'], feat['skill_count']])
    additional_features = np.array(additional_features)

    scaler = StandardScaler()
    additional_features_scaled = scaler.fit_transform(additional_features)

    # Combine features
    X = np.hstack([X_tfidf, additional_features_scaled])

    # Labels
    le = LabelEncoder()
    y = le.fit_transform(resumes_df['Category'])

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, stratify=y, random_state=42)

    # Convert to tensors
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.long)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)
    y_test_t = torch.tensor(y_test, dtype=torch.long)

    train_dataset = TensorDataset(X_train_t, y_train_t)
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)

    # Model
    input_dim = X_train_t.shape[1]
    output_dim = len(le.classes_)
    hidden_dims = [1024, 512, 256, 128]

    model = AdvancedResumeClassifier(input_dim=input_dim, output_dim=output_dim, hidden_dims=hidden_dims, dropout=0.3)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    
    # Fixed scheduler (removed verbose)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    # Training loop
    epochs = 100
    best_accuracy = 0
    patience_counter = 0
    patience = 15
    train_losses = []
    test_accuracies = []

    for epoch in range(epochs):
        model.train()
        epoch_loss = 0
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_loss += loss.item()
        avg_loss = epoch_loss / len(train_loader)
        train_losses.append(avg_loss)

        # Validation
        model.eval()
        with torch.no_grad():
            test_outputs = model(X_test_t)
            _, predicted = torch.max(test_outputs, 1)
            accuracy = accuracy_score(y_test, predicted.numpy())
            test_accuracies.append(accuracy)
        scheduler.step(avg_loss)
        print(f"Epoch [{epoch+1}/{epochs}] | Loss: {avg_loss:.4f} | Test Accuracy: {accuracy*100:.2f}% | LR: {optimizer.param_groups[0]['lr']:.6f}")

        if accuracy > best_accuracy:
            best_accuracy = accuracy
            patience_counter = 0
            torch.save(model.state_dict(), "best_resume_model.pth")
        else:
            patience_counter += 1
        if patience_counter >= patience:
            print(f"⚠ Early stopping at epoch {epoch+1}")
            break

    # Final evaluation
    model.load_state_dict(torch.load("best_resume_model.pth"))
    model.eval()
    with torch.no_grad():
        test_outputs = model(X_test_t)
        _, predicted = torch.max(test_outputs, 1)
        final_accuracy = accuracy_score(y_test, predicted.numpy())
        print(f"Best Test Accuracy: {best_accuracy*100:.2f}%")
        print(f"Final Test Accuracy: {final_accuracy*100:.2f}%")
        print(classification_report(y_test, predicted.numpy(), target_names=le.classes_, digits=4))

    # Save artifacts
    torch.save(model.state_dict(), "resume_model.pth")
    with open("vectorizer.pkl", "wb") as f: pickle.dump(vectorizer, f)
    with open("scaler.pkl", "wb") as f: pickle.dump(scaler, f)
    with open("label_encoder.pkl", "wb") as f: pickle.dump(le, f)
    config = {'input_dim': input_dim, 'hidden_dims': hidden_dims, 'output_dim': output_dim, 'dropout':0.3}
    with open("model_config.pkl", "wb") as f: pickle.dump(config, f)
    history = {'train_losses': train_losses, 'test_accuracies': test_accuracies, 'best_accuracy': best_accuracy, 'final_accuracy': final_accuracy}
    with open("training_history.pkl", "wb") as f: pickle.dump(history, f)

    print("✅ Training complete. All artifacts saved.")


if __name__ == "__main__":
    torch.manual_seed(42)
    np.random.seed(42)
    train_jobfit_model()



