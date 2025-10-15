import pandas as pd 
import spacy
import emoji
from sklearn.feature_extraction.text import TfidfVectorizer
from torch.utils.data import DataLoader , Dataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder 
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report , confusion_matrix
import torch.nn as nn 
import gc
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np 
import seaborn as sns 
import matplotlib.pyplot as plt 
import joblib


def preprocessing(text):
    doc = nlp(text)
    generated_text = [] 
    for token in doc : 
        if token.is_stop or token.is_punct or emoji.is_emoji(token.text) : 
            continue
        else :
            generated_text.append(token.lemma_)
    return " ".join(generated_text)   


def Testing(email_content):
    email_processed = preprocessing(email_content)
    email_vector = TF_IDF.transform([email_processed])
    email_tensor = torch.tensor(email_vector.toarray(), dtype = torch.float).to(device)
    value = model(email_tensor)
    if torch.argmax(value).item() == 0 : 
        print("This mail is ham")
    else : 
        print("This email is spam")    



data = pd.read_csv('spam.csv', encoding='latin1')

data.drop(columns=['Unnamed: 2','Unnamed: 3','Unnamed: 4'] , inplace = True)
data.rename(columns={'v1' : 'status' , 'v2':'topic'} , inplace=True)

minority_class_of_duplicates = data[data.duplicated()][data[data.duplicated()]['status'] == 'spam']
data.drop_duplicates(inplace=True)
data = pd.concat([data,minority_class_of_duplicates ] , axis = 0)
nlp = spacy.load('en_core_web_lg')


data['topic'] = data['topic'].apply(func=preprocessing)
TF_IDF = TfidfVectorizer(ngram_range=(1,1))
TF_IDF.fit(raw_documents=data['topic'])
x_train , x_test , y_train , y_test = train_test_split(data['topic'] 
                                                       , data['status'] , 
                                                       test_size = 0.2 , 
                                                       random_state = 42 
                                                       ,shuffle = True , 
                                                       stratify = data['status'] )

label_encoder = LabelEncoder()
label_encoder.fit(y_train)
y_train = label_encoder.fit_transform(y_train)
y_test = label_encoder.transform(y_test)


x_train = TF_IDF.fit_transform(x_train)
x_test = TF_IDF.transform(x_test)


class Dataset_custom(Dataset):
    def __init__(self , x , y):
        self.x = x 
        self.y = y

    def __len__(self):
        return self.x.shape[0]

    def __getitem__(self, index):
        input = self.x[index]
        output = self.y[index]
        return input , output.item()
    
dataset_training = Dataset_custom(torch.tensor(x_train.toarray() , dtype=torch.float) , torch.tensor(y_train) )
dataset_testing = Dataset_custom(torch.tensor(x_test.toarray() , dtype=torch.float) , torch.tensor(y_test))

Number_of_features = dataset_testing[3][0].shape
Number_of_features = Number_of_features.numel()



class simple_network(nn.Module):
    def __init__(self , Number_of_features):
        super(simple_network , self).__init__()
        self.Number_of_features = Number_of_features
        self.layer1 = nn.Linear(in_features=Number_of_features, out_features=1024)
        self.layer2 = nn.Linear(1024, 256)
        self.layer3 = nn.Linear(256, 128)
        self.layer4 = nn.Linear(128, 64)
        self.layer5 = nn.Linear(64, 2)
        self.batch_norm1 = nn.BatchNorm1d(1024)
        self.batch_norm2 = nn.BatchNorm1d(256)
        self.batch_norm3 = nn.BatchNorm1d(128)
        self.batch_norm4 = nn.BatchNorm1d(64)
        self.dropout = nn.Dropout(p = 0.2)
        self.activation = nn.LeakyReLU(negative_slope = 0.01)

    def forward(self, x):
        x = self.layer1(x) 
        x = self.batch_norm1(x) 
        x = self.activation(x)
        x = self.dropout(x)


        x = self.layer2(x) 
        x = self.batch_norm2(x)
        x = self.activation(x) 
        x = self.dropout(x)


        x = self.layer3(x) 
        x = self.batch_norm3(x) 
        x = self.activation(x)
        x = self.dropout(x)


        x = self.layer4(x) 
        x = self.batch_norm4(x)
        x = self.activation(x) 
        x = self.dropout(x)

        x = self.layer5(x) 
        
        return x


weight_ham = ((y_train == 1).sum() / y_train.shape[0]).item()
weight_spam = ((y_train == 0).sum() / y_train.shape[0]).item()

device = 'cuda' if torch.cuda.is_available() else 'cpu'

gc.collect()
torch.cuda.empty_cache()

loaders = {
    'train': DataLoader(dataset=dataset_training, batch_size = 32, shuffle = True),
    'test': DataLoader(dataset=dataset_testing, batch_size = 32, shuffle = True)
}


weights = torch.tensor([0.142, 0.858], dtype=torch.float).to(device)
criterion = nn.CrossEntropyLoss(weight=weights)


model = simple_network(Number_of_features = x_train.shape[1]).to(device=device)

optimizer = optim.AdamW(model.parameters(), lr = 0.001)

num_epochs = 15


last_val_acc = np.inf
counter = 0 
for epoch in range(num_epochs):
    model.train()
    correct = 0
    loss_sum = 0
    total = 0

    for input, output in loaders['train']:
        input, output = input.to(device), output.to(device)
        optimizer.zero_grad()

        pred = model(input)
        loss = criterion(pred, output)

        loss.backward()
        optimizer.step()

        loss_sum += loss.item() * input.size(0)
        values, indices = torch.max(pred, dim=1)
        correct += (indices == output).sum().item()
        total += len(output)

    avg_loss = loss_sum / total
    accuracy = correct / total * 100
    print(f"Epoch [{epoch+1}] || Train Loss: {avg_loss:.4f} || Train Acc: {accuracy:.2f}%")

    model.eval()
    correct_val = 0
    loss_sum_val = 0
    total_val = 0

    with torch.no_grad():
        for input, output in loaders['test']:
            input, output = input.to(device), output.to(device)
            pred = model(input)
            loss = criterion(pred, output)

            loss_sum_val += loss.item() * input.size(0)
            values, indices = torch.max(pred, dim=1)
            correct_val += (indices == output).sum().item()
            total_val += len(output)

    avg_loss_val = loss_sum_val / total_val
    accuracy_val = correct_val / total_val * 100
    print(f"Epoch [{epoch+1}] || Val Loss: {avg_loss_val:.4f} || Val Acc: {accuracy_val:.2f}%")
    print("&" * 60)
    if epoch == 1 : 
        last_val_acc = accuracy_val
        
    if last_val_acc > accuracy_val : 
        counter = counter + 1 
        if counter == 2 : 
            break 
    else : 
        torch.save(model.state_dict() , 'model.pth')   




with torch.no_grad():
    for input, output in loaders['test']:
        input, output = input.to(device), output.to(device)
        pred = model(input)
        loss = criterion(pred, output)

        loss_sum_val += loss.item() * input.size(0)
        values, indices = torch.max(pred, dim=1)
        correct_val += (indices == output).sum().item()
        total_val += len(output)

    avg_loss_val = loss_sum_val / total_val
    accuracy_val = correct_val / total_val * 100
    print(f"Val Loss: {avg_loss_val:.4f} || Val Acc: {accuracy_val:.2f}%")





email_content1 = 'Go until jurong point, crazy.. Available only in bugis n great world la e buffet... Cine there got amore wat...' # is ham 
email_content2 = "Free entry in 2 a wkly comp to win FA Cup final tkts 21st May 2005. Text FA to 87121 to receive entry question(std txt rate)T&C's apply 08452810075over18's" # is spam
email_content3 = 'This is the 2nd time we have tried 2 contact u. U have won the å£750 Pound prize. 2 claim is easy, call 087187272008 NOW1! Only 10p per minute. BT-national-rate.' # is spam


Testing(email_content1)
Testing(email_content2)
Testing(email_content3)



joblib.dump(TF_IDF , 'tfidf_vectorizer.pkl')
joblib.dump(label_encoder, 'label_encoder.pkl')

