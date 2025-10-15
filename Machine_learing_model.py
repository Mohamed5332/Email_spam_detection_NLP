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


def preprocessing(text):
    doc = nlp(text)
    generated_text = [] 
    for token in doc : 
        if token.is_stop or token.is_punct or emoji.is_emoji(token.text) : 
            continue
        else :
            generated_text.append(token.lemma_)
    return " ".join(generated_text)    


def Test_Machine_Model(email_content , model_ML):
    test_data = TF_IDF.transform([preprocessing(email_content)])
    class_number = model_ML.predict(test_data.toarray()).item()
    if class_number == 0 : 
        print("This Mail is Ham")
    else : 
        print("This email is Spam")    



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


model = MultinomialNB()
model.fit(x_train.toarray() , y_train)

y_pred = model.predict(x_test.toarray())


print(classification_report(y_test , y_pred))


cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot = True, fmt = "d", cmap = "Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

