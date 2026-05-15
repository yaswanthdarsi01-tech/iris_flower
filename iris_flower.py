import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix


df = pd.read_csv("E:\\data science\\Iris.csv")



print("First 5 Rows:\n")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nMissing Values:")
print(df.isnull().sum())



encoder = LabelEncoder()

df['Species'] = encoder.fit_transform(df['Species'])


X = df[['SepalLengthCm',
        'SepalWidthCm',
        'PetalLengthCm',
        'PetalWidthCm']]

y = df['Species']

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)



model = SVC()

model.fit(X_train, y_train)



y_pred = model.predict(X_test)


print("\nAccuracy Score:")
print(accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))



sample = pd.DataFrame(
    [[5.1, 3.5, 1.4, 0.2]],
   columns=['SepalLengthCm',
             'SepalWidthCm',
             'PetalLengthCm',
             'PetalWidthCm']
)
'''sample = pd.DataFrame(
    [[5.7, 2.8, 4.1, 1.3]],
    columns=['SepalLengthCm',
             'SepalWidthCm',
             'PetalLengthCm',
             'PetalWidthCm']
)'''
prediction = model.predict(sample)

# Convert predicted label back to flower name
flower_name = encoder.inverse_transform(prediction)

print("\nPredicted Flower Species:")
print(flower_name[0])
