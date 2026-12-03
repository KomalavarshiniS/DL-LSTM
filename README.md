# DL- Developing a Deep Learning Model for NER using LSTM

## AIM
To develop an LSTM-based model for recognizing the named entities in the text.

## Problem Statement and Dataset
Problem Statement:

Named Entity Recognition (NER) is a Natural Language Processing (NLP) task used to identify and classify named entities in text. The objective is to develop a Bidirectional Long Short-Term Memory (BiLSTM) model that analyzes sentences and predicts the correct entity tag for each word.

Dataset:
- Dataset name: NER Dataset (ner_dataset.csv)
- Format: CSV file
- Important columns: Sentence #, Word, POS, Tag
- The dataset contains sentences with words and their corresponding entity tags.
- Entity tags include B-PER, I-PER, B-ORG, I-ORG, B-LOC, I-LOC and O.

## DESIGN STEPS
### STEP 1: 

Import the required Python libraries such as Pandas, NumPy, PyTorch, Matplotlib and Scikit-learn.
### STEP 2: 

Load the NER dataset and preprocess the data by handling missing values and extracting unique words and tags.

### STEP 3: 


Group words into sentences and convert words and tags into numerical indices using word-to-index and tag-to-index dictionaries.
### STEP 4: 

Apply padding to make all sentences have a fixed length and split the dataset into training and testing sets.

### STEP 5: 
Build a Bidirectional LSTM model using an embedding layer, dropout layer, BiLSTM layer and fully connected layer. Train the model using the Adam optimizer and Cross Entropy Loss.


### STEP 6: 

Evaluate the model using a classification report, plot training and validation loss against epochs, and predict named entity tags for sample sentences.



## PROGRAM

### Name: KOMALAVARSHINI.S

### Register Number: 212224230133

```
class BiLSTMTagger(nn.Module):
    def __init__(self, vocab_size, tagset_size,
                 embedding_dim=50, hidden_dim=100):
        super(BiLSTMTagger, self).__init__()

        self.embedding = nn.Embedding(
            vocab_size, embedding_dim
        )

        self.dropout = nn.Dropout(0.1)

        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            batch_first=True,
            bidirectional=True
        )

        self.fc = nn.Linear(
            hidden_dim * 2,
            tagset_size
        )

    def forward(self, input_ids):
        x = self.embedding(input_ids)
        x = self.dropout(x)
        x, _ = self.lstm(x)
        return self.fc(x)


model = BiLSTMTagger(
    len(word2idx) + 1,
    len(tag2idx)
).to(device)

loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)
```

### OUTPUT

## Loss Vs Epoch Plot

<img width="680" height="490" alt="image" src="https://github.com/user-attachments/assets/e161b15a-3d22-4b12-bf41-04e313502fff" />

<img width="605" height="111" alt="image" src="https://github.com/user-attachments/assets/dc7783cf-cfe1-4812-b0bc-3c186829dfe9" />


### Sample Text Prediction
<img width="697" height="493" alt="image" src="https://github.com/user-attachments/assets/7ae4ff9b-9c4a-4c48-ac1d-80e0c0faaf34" />


<img width="512" height="412" alt="image" src="https://github.com/user-attachments/assets/781b7423-7e8b-4d5e-a7df-d8323e34edb1" />

## RESULT
Thus, a Bidirectional LSTM-based Named Entity Recognition model was successfully developed and trained using the NER dataset. The model was used to identify and classify named entities in sentences. Its performance was evaluated using training and validation loss graphs and a classification report.
